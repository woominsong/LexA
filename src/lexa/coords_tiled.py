"""Token-tiled LexA coordinate kernels (``adapter_coords_kernel: tiled``) for the PEFT-matched site.

``fused_site._coords_bf16`` / ``_coords_bf16_backward`` run one program per token: a rank-16 vector,
one warp, 16,384 programs per site call. Here one program handles ``BT`` tokens as a ``[BT, rank]``
tile; every per-token expression is the same, in the same order, with FMA contraction disabled as
there. Differences from the per-token kernels:

  - the shared-core gradient is summed per tile in the kernel and the tile partial sums are added by
    ``sum(0)`` (deterministic), instead of storing every token's ``[rank]`` term and summing all of
    them, so it is rounded differently;
  - lexical-core gradients use the same FP32 atomic adds (non-deterministic in both).
"""

import torch
from torch.autograd.function import once_differentiable

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS", "TOKENS"], do_not_specialize_on_alignment=["ROWS", "TOKENS"])
def _coords_tiled(ZB, CORE, SHARED, ROUTES, ACTIVE, OUTB, RAW, TOKENS,
                  R: tl.constexpr, ROWS, WIDTH: tl.constexpr, CORE_STRIDE: tl.constexpr,
                  CORE_COL: tl.constexpr, SILU: tl.constexpr,
                  BLOCK: tl.constexpr, BT: tl.constexpr):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    tmask = token < TOKENS
    rank = tl.arange(0, BLOCK)
    rmask = rank < R
    mask = tmask[:, None] & rmask[None, :]
    offsets = token[:, None] * R + rank[None, :]
    z = tl.load(ZB + offsets, mask, other=0).to(tl.float32)
    e = tl.full((BT, BLOCK), 0., tl.float32)
    for slot in range(WIDTH):
        row = tl.load(ROUTES + token * WIDTH + slot, tmask, other=0)
        e += tl.load(CORE + row[:, None] * CORE_STRIDE + rank[None, :] * CORE_COL,
                     mask & (row[:, None] > 0) & (row[:, None] < ROWS), other=0)
    activated = z
    if SILU:
        activated = z * tl.sigmoid(z)
    shared = tl.load(SHARED + rank, rmask, other=0)
    active = tl.load(ACTIVE + token, tmask, other=0)
    result = activated * e + (activated * shared[None, :]) * active[:, None]
    tl.store(OUTB + offsets, result.to(tl.bfloat16), mask)
    tl.store(RAW + offsets, e, mask)


@triton.jit(do_not_specialize=["ROWS", "TOKENS"], do_not_specialize_on_alignment=["ROWS", "TOKENS"])
def _coords_tiled_backward(ZB, SHARED, ROUTES, ACTIVE, RAW, GTB, DZB, DC, DSP, TOKENS,
                           R: tl.constexpr, ROWS, WIDTH: tl.constexpr, SILU: tl.constexpr,
                           CORE_GRAD: tl.constexpr, SHARED_GRAD: tl.constexpr,
                           BLOCK: tl.constexpr, BT: tl.constexpr):
    tile = tl.program_id(0)
    token = tile * BT + tl.arange(0, BT)
    tmask = token < TOKENS
    rank = tl.arange(0, BLOCK)
    rmask = rank < R
    mask = tmask[:, None] & rmask[None, :]
    offsets = token[:, None] * R + rank[None, :]
    z = tl.load(ZB + offsets, mask, other=0).to(tl.float32)
    e = tl.load(RAW + offsets, mask, other=0)
    dy = tl.load(GTB + offsets, mask, other=0).to(tl.float32)
    active = tl.load(ACTIVE + token, tmask, other=0)
    shared = tl.load(SHARED + rank, rmask, other=0)
    activated = z
    if SILU:
        sigmoid = tl.sigmoid(z)
        activated = z * sigmoid
    da = dy * e + (dy * active[:, None]) * shared[None, :]
    if SILU:
        da *= sigmoid * (1. + z * (1. - sigmoid))
    tl.store(DZB + offsets, da.to(tl.bfloat16), mask)
    if SHARED_GRAD:
        part = tl.sum(tl.where(mask, (dy * active[:, None]) * activated, 0.), 0)
        tl.store(DSP + tile * R + rank, part, rmask)
    if CORE_GRAD:
        de = dy * activated
        for slot in range(WIDTH):
            row = tl.load(ROUTES + token * WIDTH + slot, tmask, other=0)
            tl.atomic_add(DC + row[:, None] * R + rank[None, :], de,
                          mask & (row[:, None] > 0) & (row[:, None] < ROWS), sem="relaxed")


TILE_TOKENS = 64
TILE_WARPS = 4


class TiledLexicalCoordinates(torch.autograd.Function):
    """Same interface and values (up to the rounding noted above) as ``peft_matched_site._LexicalCoordinates``."""

    @staticmethod
    def forward(ctx, zb, core, shared, routes, active, silu):
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("Lexical coordinates use atomic gradients")
        if zb.dtype != torch.bfloat16 or core.dtype != torch.float32 or shared.dtype != torch.float32:
            raise ValueError("Tiled coordinates take a BF16 projection and FP32 cores")
        rank = zb.shape[-1]
        tokens = zb.numel() // rank
        z2 = zb.reshape(tokens, rank).contiguous()
        routes2 = routes.reshape(tokens, -1).contiguous()
        active2 = active.reshape(tokens).contiguous()
        shared_c = shared.contiguous()
        tb = torch.empty_like(z2)
        raw = torch.empty((tokens, rank), dtype=torch.float32, device=z2.device)
        block = triton.next_power_of_2(rank)
        grid = (triton.cdiv(tokens, TILE_TOKENS),)
        _coords_tiled[grid](z2, core, shared_c, routes2, active2, tb, raw, tokens,
                            rank, core.shape[0], routes2.shape[1], core.stride(0), core.stride(1),
                            silu, block, TILE_TOKENS, num_warps=TILE_WARPS,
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
        tiles = triton.cdiv(tokens, TILE_TOKENS)
        dzb = torch.empty_like(z2)
        dc = torch.zeros(core_shape, dtype=torch.float32, device=z2.device) if need_core else None
        dsp = torch.empty((tiles, rank), dtype=torch.float32, device=z2.device) if need_shared else None
        _coords_tiled_backward[(tiles,)](z2, shared_c, routes2, active2, raw, gtb, dzb, dc, dsp,
                                         tokens, rank, core_shape[0], routes2.shape[1], silu,
                                         need_core, need_shared, block, TILE_TOKENS,
                                         num_warps=TILE_WARPS, enable_fp_fusion=False)
        return (dzb.reshape(shape), dc, None if dsp is None else dsp.sum(0), None, None, None)
