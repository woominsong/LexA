"""Triton FP32 coordinates of the diagonal lexical + shared LexA core.

Per token: ``e = sum_k core[route_k]`` (row 0 is the no-lookup sentinel),
``a = phi(z)`` and ``out = a * e + (a * shared) * active``. Repeated-key gradients use
FP32 atomic sums, so the floating-point reduction order of the core gradient is not
deterministic.
"""
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS"], do_not_specialize_on_alignment=["ROWS"])
def _coordinates(Z, CORE, SHARED, ROUTES, ACTIVE, OUT, RAW,
                 R: tl.constexpr, ROWS, WIDTH: tl.constexpr, CORE_STRIDE: tl.constexpr,
                 CORE_COL: tl.constexpr, SILU: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    rank = tl.arange(0, BLOCK)
    mask = rank < R
    z = tl.load(Z + token * R + rank, mask, other=0)
    e = tl.full((BLOCK,), 0., tl.float32)
    for slot in range(WIDTH):
        row = tl.load(ROUTES + token * WIDTH + slot)
        e += tl.load(CORE + row * CORE_STRIDE + rank * CORE_COL,
                     mask & (row > 0) & (row < ROWS), other=0)
    activated = z
    if SILU:
        activated = z * tl.sigmoid(z)
    shared = tl.load(SHARED + rank, mask, other=0)
    active = tl.load(ACTIVE + token)
    result = activated * e + (activated * shared) * active
    tl.store(OUT + token * R + rank, result, mask)
    tl.store(RAW + token * R + rank, e, mask)


@triton.jit(do_not_specialize=["ROWS"], do_not_specialize_on_alignment=["ROWS"])
def _coordinate_backward(Z, SHARED, ROUTES, ACTIVE, RAW, DY, DZ, DC, DS,
                         R: tl.constexpr, ROWS, WIDTH: tl.constexpr, SILU: tl.constexpr,
                         CORE_GRAD: tl.constexpr, SHARED_GRAD: tl.constexpr,
                         BLOCK: tl.constexpr):
    token = tl.program_id(0)
    rank = tl.arange(0, BLOCK)
    mask = rank < R
    z = tl.load(Z + token * R + rank, mask, other=0)
    e = tl.load(RAW + token * R + rank, mask, other=0)
    dy = tl.load(DY + token * R + rank, mask, other=0)
    active = tl.load(ACTIVE + token)
    shared = tl.load(SHARED + rank, mask, other=0)
    activated = z
    if SILU:
        sigmoid = tl.sigmoid(z)
        activated = z * sigmoid
    da = dy * e + (dy * active) * shared
    if SILU:
        da *= sigmoid * (1. + z * (1. - sigmoid))
    tl.store(DZ + token * R + rank, da, mask)
    if SHARED_GRAD:
        tl.store(DS + token * R + rank, (dy * active) * activated, mask)
    if CORE_GRAD:
        de = dy * activated
        for slot in range(WIDTH):
            row = tl.load(ROUTES + token * WIDTH + slot)
            tl.atomic_add(DC + row * R + rank, de,
                          mask & (row > 0) & (row < ROWS), sem="relaxed")


class _DiagonalCoordinates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, core, shared, routes, active, silu):
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("Triton diagonal reduction uses atomic gradients")
        if z.dtype != torch.float32 or core.dtype != torch.float32 or shared.dtype != torch.float32:
            raise ValueError("Fused diagonal coordinates require FP32 tensors")
        if not z.is_cuda or core.device != z.device or shared.device != z.device:
            raise ValueError("Fused diagonal coordinates require one CUDA device")
        if z.shape[-1] != core.shape[1] or shared.shape != (z.shape[-1],):
            raise ValueError("Fused diagonal coordinate shape mismatch")
        if routes.device != z.device or active.device != z.device or routes.dtype != torch.long or active.dtype != torch.bool:
            raise ValueError("Fused diagonal routes/activity require int64/bool on the same device")
        z, shared = z.contiguous(), shared.contiguous()
        routes, active = routes.contiguous(), active.contiguous()
        tokens, rank = z.numel() // z.shape[-1], z.shape[-1]
        if routes.numel() != tokens * routes.shape[-1] or active.numel() != tokens:
            raise ValueError("Fused diagonal routing shape mismatch")
        out, raw = torch.empty_like(z), torch.empty_like(z)
        _coordinates[(tokens,)](z, core, shared, routes, active, out, raw,
            rank, core.shape[0], routes.shape[-1], core.stride(0), core.stride(1), silu,
            triton.next_power_of_2(rank), num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(z, shared, routes, active, raw)
        ctx.core_shape, ctx.silu = core.shape, silu
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        z, shared, routes, active, raw = ctx.saved_tensors
        grad = gradient.contiguous()
        dz = torch.empty_like(z)
        dc = z.new_zeros(ctx.core_shape) if ctx.needs_input_grad[1] else None
        ds = torch.empty_like(z) if ctx.needs_input_grad[2] else None
        rank, tokens = z.shape[-1], z.numel() // z.shape[-1]
        _coordinate_backward[(tokens,)](z, shared, routes, active, raw, grad, dz,
            dc, ds, rank, ctx.core_shape[0], routes.shape[-1], ctx.silu, dc is not None, ds is not None,
            triton.next_power_of_2(rank), num_warps=1, enable_fp_fusion=False)
        return dz, dc, None if ds is None else ds.reshape(-1, rank).sum(0), None, None, None


def diagonal_coordinates(z, core, shared, routes, active, *, silu):
    """Callers validate route bounds once per model call; the kernel also masks invalid IDs."""
    return _DiagonalCoordinates.apply(z, core, shared, routes, active, bool(silu))
