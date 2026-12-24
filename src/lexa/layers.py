"""The LexA adapter site: a frozen projection plus a routed low-rank residual.

For a token with input ``x`` and lexical rows ``k_1..k_n`` (its causal 1..3-grams found
in the bank),

    y = W x + scale * B (phi(A x) * (s + sum_j v_{k_j}))

with ``A`` (rank x in) Kaiming-uniform initialized, ``B`` (out x rank) zero, the shared
diagonal core ``s`` initialized to ones, the lexical diagonal cores ``v`` (bank rows)
initialized to zero, ``phi`` = SiLU or identity, and ``scale`` = 2. The initial residual
is exactly zero. ``lexa_dropout`` acts on the adapter input only.

On CUDA the residual runs through Triton kernels: BF16 GEMMs with FP32 coordinates
(``fused_site``) or FP32 GEMMs with FP32 coordinates (``diagonal_kernel``). On CPU the
plain PyTorch reference below computes the same function in FP32.
"""
import math

import torch
from torch import nn

SCALE = 2.0

_FUSED_BF16_SITE = []
_SITE_INFERENCE = {}
# Decode-step FP32 sites (see fused_site, "Decode-step FP32 sites"): the step record set once per step
# by batched_generation._Sites.install and cleared on exit, and the ranks of sites holding an entry
# (empty until fused_site builds one, so a model without FP32 sites never imports it).
FP32_STEP = [None]
FP32_RANKS = set()
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _site_inference_function(kind):
    """``fused_site.site_inference`` (bf16) or ``run_fp32_site`` (fp32), imported on first use."""
    function = _SITE_INFERENCE.get(kind)
    if function is None:
        from .fused_site import site_inference, run_fp32_site
        _SITE_INFERENCE.update(bf16=site_inference, fp32=run_fp32_site)
        function = _SITE_INFERENCE[kind]
    return function


def _fused_bf16_site_function():
    """``fused_site.fused_bf16_site``, imported on first use (it needs Triton) and then reused."""
    if not _FUSED_BF16_SITE:
        from .fused_site import fused_bf16_site
        _FUSED_BF16_SITE.append(fused_bf16_site)
    return _FUSED_BF16_SITE[0]


class AdapterLinear(nn.Module):
    def __init__(self, base, rank, capacity, seed, *, dropout, train_core, inner_activation,
                 compute_dtype, core_device=None):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank < 1 or rank > min(base.weight.shape):
            raise ValueError("Unsupported linear/rank")
        self.base = base
        base.requires_grad_(False)
        generator = torch.Generator().manual_seed(seed)
        a = torch.empty(rank, base.in_features)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        b = torch.zeros(base.out_features, rank)
        device = base.weight.device
        self.A = nn.Parameter(a.contiguous().to(device).clone())
        self.B = nn.Parameter(b.contiguous().to(device).clone())
        self.core = nn.Parameter(torch.zeros(capacity + 1, rank, device=core_device or device),
                                 requires_grad=train_core)
        self.shared_core = nn.Parameter(torch.ones(rank, device=device))
        self.inner_activation = inner_activation
        self.adapter_compute_dtype = compute_dtype
        self.scale = SCALE
        self.offload_packet = None
        self.offload_site = None
        self.routes = None
        self.route_active = None
        self.lexa_dropout = nn.Dropout(dropout)

    def core_table(self):
        """The lexical rows this forward indexes: the CPU bank's working set, or the core itself."""
        if self.offload_packet is not None:
            return self.offload_packet.table(self.offload_site)
        return self.core

    def _check_routes(self, x, routes):
        if routes is None or self.route_active is None or tuple(routes.shape[:2]) != tuple(x.shape[:2]):
            raise RuntimeError("Missing/full-context routing mismatch")

    def _fused_bfloat16_site(self, y, x, routes):
        """The BF16 site as one autograd node (``fused_site``)."""
        self._check_routes(x, routes)
        fused_bf16_site = _fused_bf16_site_function()
        silu = self.inner_activation == "silu"
        if not self.training and not torch.is_autocast_enabled(x.device.type):
            # Eval without autocast (e.g. decoding): the disabled-autocast context is a no-op and
            # eval dropout is the identity, so skip both; the arithmetic below is unchanged.
            adapter_input = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
            return fused_bf16_site(y, adapter_input, self.A, self.B, self.core_table(), self.shared_core,
                                   routes, self.route_active, scale=self.scale, silu=silu)
        with torch.autocast(device_type=x.device.type, enabled=False):
            adapter_input = self.lexa_dropout(x.to(torch.bfloat16))
            return fused_bf16_site(y, adapter_input, self.A, self.B, self.core_table(), self.shared_core,
                                   routes, self.route_active, scale=self.scale, silu=silu)

    def _float32_site(self, y, x, routes):
        """FP32 adapter arithmetic with the Triton diagonal coordinates."""
        from .diagonal_kernel import diagonal_coordinates
        self._check_routes(x, routes)
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = self.lexa_dropout(x.float()) @ self.A.T
            fast_z = diagonal_coordinates(z, self.core_table(), self.shared_core, routes, self.route_active,
                                          silu=self.inner_activation == "silu")
            delta = (fast_z @ self.B.T) * self.scale
            return y + delta.to(y.dtype)

    def _reference_site(self, y, x, routes):
        """CPU reference of the same function in FP32 (PyTorch ops only)."""
        self._check_routes(x, routes)
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = self.lexa_dropout(x.float()) @ self.A.T
            if self.inner_activation == "silu":
                z = torch.nn.functional.silu(z)
            table = self.core_table()
            selected = table[routes.clamp_max(table.shape[0] - 1)]
            lexical = (selected * routes.ne(0)[..., None]).sum(dim=2)
            coordinates = z * lexical + (z * self.shared_core) * self.route_active[..., None]
            delta = (coordinates @ self.B.T) * self.scale
        return y + delta.to(y.dtype)

    def _inference_plan(self):
        """``(kind, silu)`` for the no-grad eval fast path: ``bf16`` (fused site) or ``fp32``."""
        kind = "bf16" if self.adapter_compute_dtype == "bfloat16" else "fp32"
        return kind, self.inner_activation == "silu"

    def forward(self, x):
        state = self.__dict__
        fast = state.get("_fp32_fast")
        if fast is not None:
            # Decode step inside batched generation (FP32 plan, no-grad eval): this site's entry and the
            # step record replace run_fp32_site's per-call lookups and checks. Taken only while the
            # step's routes/packet are the ones installed on this site; else the paths below run.
            step = FP32_STEP[0]
            if (step is not None and step[0] is state["routes"] and step[1] is state["offload_packet"]
                    and fast[6] == step[3] and not self.training and not torch.is_grad_enabled()
                    and x.is_cuda and not torch.is_autocast_enabled("cuda")):
                buffers = step[2].get(fast[0])
                head = None
                if buffers is not None:
                    packet = step[1]
                    if packet is None:
                        head, tail = fast[7], fast[8]
                    elif fast[9] is not None:
                        core, constants = packet.tables[fast[9]], fast[10]
                        if (core.dtype is torch.float32 and core.is_cuda and core.shape[1] == fast[0]
                                and core.stride(0) == constants[3] and core.stride(1) == constants[4]):
                            head = (core, constants[0])
                            tail = (fast[0], core.shape[0], fast[6], constants[3], constants[4],
                                    constants[1], constants[2])
                if head is not None:
                    y = self.base(x)
                    z = x.float() @ fast[1]                      # LoRA-shared: FP32 input cast and A projection
                    if z.shape != buffers[0]:
                        raise RuntimeError("Missing/full-context routing mismatch")
                    kernel = fast[5]
                    kernel.run(buffers[2], 1, 1, _raw_stream(fast[4]), kernel.function, kernel.packed_metadata,
                               None, None, None, z, *head, *buffers[3], *tail)
                    delta = (buffers[1] @ fast[2]) * fast[3]     # LoRA-shared: B projection and scale
                    return y + delta.to(y.dtype)                 # LoRA-shared: residual
        routes = (self.offload_packet.routes if self.offload_packet is not None
                  else self.routes)
        y = self.base(x)
        if not x.is_cuda:
            return self._reference_site(y, x, routes)
        if not self.training and not torch.is_grad_enabled() and not torch.is_autocast_enabled(x.device.type):
            # No-grad eval call: straight to the fused site's inference path (same arithmetic).
            plan = state.get("_inference_plan_cached")
            if plan is None:
                plan = state["_inference_plan_cached"] = self._inference_plan()
            if plan[0] == "fp32":
                return _site_inference_function("fp32")(self, x, y, routes, plan)
            parameters = self._parameters
            active = state["route_active"]
            if routes is None or active is None or routes.shape[:2] != x.shape[:2]:
                raise RuntimeError("Missing/full-context routing mismatch")
            packet = state["offload_packet"]
            if packet is not None:
                tables = packet.tables
                # Already waited (wait_now) packets are a plain tuple read; otherwise table() waits.
                core = (tables[state["offload_site"]] if packet.event is None and tables is not None
                        else packet.table(state["offload_site"]))
            else:
                core = parameters["core"]
            return _site_inference_function("bf16")(y, x, parameters["A"], parameters["B"], core,
                                                    parameters["shared_core"], routes, active,
                                                    state["scale"], plan[1], state)
        if self.adapter_compute_dtype == "bfloat16":
            return self._fused_bfloat16_site(y, x, routes)
        return self._float32_site(y, x, routes)
