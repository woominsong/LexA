"""LexA BF16 site whose LoRA-shared operations run exactly as PEFT LoRA runs them (``adapter_lora_ops: peft``).

Used for the training-efficiency comparison. A LexA site is a LoRA site with a routed lexical
coordinate step between its two projections:

    PEFT LoRA (peft 0.18.1 ``lora.Linear.forward``, trainer bf16 autocast):
        result = base(x)
        x = x.to(lora_A.weight.dtype)                 # _cast_input_dtype: fp32 adapter weights
        result = result + lora_B(lora_A(dropout(x))) * scaling
        result = result.to(previous dtype)
    LexA here:
        result = base(x)
        x = x.to(A.dtype)                             # same input promotion (A is fp32)
        z = F.linear(dropout(x), A)                   # same autocast BF16 GEMM as lora_A
        t = coordinates(z)                            # LexA only: routed core, SiLU, shared core
        result = result + F.linear(t, B) * scale      # same autocast BF16 GEMM, mul and add as PEFT
        result = result.to(previous dtype)

The LoRA-shared operations use the same casts, unfused ``mul`` and ``add``, and autograd backward
as PEFT. The site stops using the fused site's persistent BF16 weight copies, input-cast bypass,
fused scale+residual kernel, and hand-written whole-site backward, all of which are optimizations
a LoRA site could take too.

Only ``coordinates`` is LexA-specific. It is one autograd node that runs the fused site's own Triton
kernels (``fused_site._coords_bf16`` and ``_coords_bf16_backward``) unchanged. Rounding points
match ``fused_site._site_forward`` (bf16 GEMM outputs, fp32 coordinate math, bf16 delta), so values
are expected to equal the fused site's.

``install(module)`` binds ``peft_matched_bfloat16_site`` as the site's ``_fused_bfloat16_site``, the
call ``AdapterLinear.forward`` makes for BF16 sites when not on its no-grad eval branch.
"""

import types

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from . import fused_site


class _LexicalCoordinates(torch.autograd.Function):
    """BF16-in, BF16-out LexA coordinates: ``fused_site``'s coordinate kernels as one node."""

    @staticmethod
    def forward(ctx, zb, core, shared, routes, active, silu):
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("Lexical coordinates use atomic gradients")
        if zb.dtype != torch.bfloat16 or core.dtype != torch.float32 or shared.dtype != torch.float32:
            raise ValueError("PEFT-matched coordinates take a BF16 projection and FP32 cores")
        rank = zb.shape[-1]
        tokens = zb.numel() // rank
        z2 = zb.reshape(tokens, rank).contiguous()
        routes2 = routes.reshape(tokens, -1).contiguous()
        active2 = active.reshape(tokens).contiguous()
        shared_c = shared.contiguous()
        tb = torch.empty_like(z2)
        raw = torch.empty((tokens, rank), dtype=torch.float32, device=z2.device)
        block = fused_site.triton.next_power_of_2(rank)
        fused_site._coords_bf16[(tokens,)](z2, core, shared_c, routes2, active2, tb, raw,
                                           rank, core.shape[0], routes2.shape[1], core.stride(0),
                                           core.stride(1), silu, block, num_warps=1,
                                           enable_fp_fusion=False)
        ctx.save_for_backward(z2, raw, routes2, active2, shared_c)
        ctx.meta = (zb.shape, tuple(core.shape), silu, block)
        return tb.reshape(zb.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        z2, raw, routes2, active2, shared_c = ctx.saved_tensors
        shape, core_shape, silu, block = ctx.meta
        tokens, rank = z2.shape
        gtb = gradient.reshape(tokens, rank)
        if gtb.dtype != torch.bfloat16:
            gtb = gtb.to(torch.bfloat16)
        gtb = gtb.contiguous()
        need_core, need_shared = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        dzb = torch.empty_like(z2)
        dc = torch.zeros(core_shape, dtype=torch.float32, device=z2.device) if need_core else None
        ds = torch.empty((tokens, rank), dtype=torch.float32, device=z2.device) if need_shared else None
        fused_site._coords_bf16_backward[(tokens,)](z2, shared_c, routes2, active2, raw, gtb, dzb,
                                                    dc, ds, rank, core_shape[0], routes2.shape[1], silu,
                                                    need_core, need_shared, block,
                                                    num_warps=1, enable_fp_fusion=False)
        return (dzb.reshape(shape), dc, None if ds is None else ds.sum(0), None, None, None)


def peft_matched_bfloat16_site(self, y, x, routes):
    """Drop-in for ``AdapterLinear._fused_bfloat16_site`` with PEFT's LoRA-shared operations."""
    if routes is None or self.route_active is None or tuple(routes.shape[:2]) != tuple(x.shape[:2]):
        raise RuntimeError("Missing/full-context routing mismatch")
    previous_dtype = y.dtype
    # PEFT: x = self._cast_input_dtype(x, lora_A.weight.dtype); dropout; lora_A; lora_B; * scaling; +.
    adapter_input = self.lexa_dropout(x.to(self.A.dtype))
    z = F.linear(adapter_input, self.A)
    if z.dtype != torch.bfloat16:
        # Outside BF16 autocast PEFT would run this projection in FP32; the LexA BF16 site has no
        # such mode, so refuse rather than silently compare different precisions.
        raise RuntimeError("adapter_lora_ops=peft is defined under the trainer's BF16 autocast")
    coordinates = self.__dict__.get("_peft_coordinates", _LexicalCoordinates)
    t = coordinates.apply(z, self.core_table(), self.shared_core, routes, self.route_active,
                          self.inner_activation == "silu")
    result = y + F.linear(t, self.B) * self.scale
    return result.to(previous_dtype)


def install(module, coords_kernel="token"):
    """Make ``module`` (an AdapterLinear) use the PEFT-matched site on its non-fast-path BF16 calls.

    ``coords_kernel``: "token" (``fused_site``'s per-token kernels) or "tiled" (``lexa.coords_tiled``).
    """
    module._fused_bfloat16_site = types.MethodType(peft_matched_bfloat16_site, module)
    module.adapter_lora_ops = "peft"
    if coords_kernel == "tiled":
        from .coords_tiled import TiledLexicalCoordinates
        module.__dict__["_peft_coordinates"] = TiledLexicalCoordinates
    elif coords_kernel != "token":
        raise ValueError("coords_kernel must be token or tiled")
