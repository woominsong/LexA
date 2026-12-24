"""Fused BF16 LexA site: the adapter of one projection as one autograd node.

Per adapted projection the BF16 adapter computes

    zb = bf16(x) @ bf16(A)^T              # bf16 GEMM
    t  = coords(float(zb), core, shared)   # Triton, fp32
    db = bf16(t) @ bf16(B)^T              # bf16 GEMM
    out = y + (db * scale)                # two bf16 elementwise ops

This module computes that function as one autograd node with few launches:
the input and output casts around the coordinate kernel are folded into it (a
bf16-to-fp32 cast is exact and the output uses the same round-to-nearest-even),
the scale and residual add are one elementwise kernel, and bf16 copies of ``A``
and ``B`` are made once per parameter version instead of at every call. Backward
issues exactly the GEMMs PyTorch's autograd issues for this layout
(``mm_mat1_backward``/``mm_mat2_backward`` on a row-major input and a transposed
weight view), with the same casts in the same order, so the output and the
gradients of ``y``, ``x``, ``A``, ``B`` and the shared core are bitwise equal to
the unfused autograd graph. Lexical core gradients use FP32 atomic sums, which are
not deterministic. CUDA only.
"""

import torch
from torch.autograd.function import once_differentiable
from torch.optim.optimizer import register_optimizer_step_post_hook

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS"], do_not_specialize_on_alignment=["ROWS"])
def _coords_bf16(ZB, CORE, SHARED, ROUTES, ACTIVE, OUTB, RAW,
                 R: tl.constexpr, ROWS, WIDTH: tl.constexpr, CORE_STRIDE: tl.constexpr,
                 CORE_COL: tl.constexpr, SILU: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    rank = tl.arange(0, BLOCK)
    mask = rank < R
    z = tl.load(ZB + token * R + rank, mask, other=0).to(tl.float32)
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
    tl.store(OUTB + token * R + rank, result.to(tl.bfloat16), mask)
    tl.store(RAW + token * R + rank, e, mask)


@triton.jit(do_not_specialize=["ROWS"], do_not_specialize_on_alignment=["ROWS"])
def _coords_bf16_backward(ZB, SHARED, ROUTES, ACTIVE, RAW, GTB, DZB, DC, DS,
                          R: tl.constexpr, ROWS, WIDTH: tl.constexpr, SILU: tl.constexpr,
                          CORE_GRAD: tl.constexpr, SHARED_GRAD: tl.constexpr,
                          BLOCK: tl.constexpr):
    token = tl.program_id(0)
    rank = tl.arange(0, BLOCK)
    mask = rank < R
    z = tl.load(ZB + token * R + rank, mask, other=0).to(tl.float32)
    e = tl.load(RAW + token * R + rank, mask, other=0)
    dy = tl.load(GTB + token * R + rank, mask, other=0).to(tl.float32)
    active = tl.load(ACTIVE + token)
    shared = tl.load(SHARED + rank, mask, other=0)
    activated = z
    if SILU:
        sigmoid = tl.sigmoid(z)
        activated = z * sigmoid
    da = dy * e + (dy * active) * shared
    if SILU:
        da *= sigmoid * (1. + z * (1. - sigmoid))
    tl.store(DZB + token * R + rank, da.to(tl.bfloat16), mask)
    if SHARED_GRAD:
        tl.store(DS + token * R + rank, (dy * active) * activated, mask)
    if CORE_GRAD:
        de = dy * activated
        for slot in range(WIDTH):
            row = tl.load(ROUTES + token * WIDTH + slot)
            tl.atomic_add(DC + row * R + rank, de,
                          mask & (row > 0) & (row < ROWS), sem="relaxed")


@triton.jit
def _scale_add(Y, D, OUT, N, scale, BLOCK: tl.constexpr):
    """``y + bf16(float(d) * scale)`` in ``y``'s dtype, computed through FP32 like PyTorch."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    y = tl.load(Y + offsets, mask, other=0)
    d = tl.load(D + offsets, mask, other=0).to(tl.float32)
    delta = (d * scale).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + offsets, (y.to(tl.float32) + delta).to(y.dtype), mask)


_CAST_CACHE = {}
# Every optimizer step invalidates the cache, independently of version counters:
# a fused or foreach optimizer kernel is not guaranteed to bump ``_version`` on
# the parameters it updates in place, and a stale copy would silently train on
# the previous step's weights.
_GENERATION = [0]


def _bump_generation(*_args, **_kwargs):
    _GENERATION[0] += 1


register_optimizer_step_post_hook(_bump_generation)


def _bf16_copy(weight):
    """bf16 copy of an FP32 parameter, rebuilt whenever the parameter may have changed."""
    key = id(weight)
    cached = _CAST_CACHE.get(key)
    stamp = (weight.data_ptr(), weight._version, tuple(weight.shape), _GENERATION[0])
    if cached is None or cached[0] != stamp:
        cached = (stamp, weight.detach().to(torch.bfloat16))
        _CAST_CACHE[key] = cached
    return cached[1]


def _site_forward(y, x, A, B, core, shared, routes, active, scale, silu):
    """The fused site forward; returns the output and what backward needs.

    Shared by the autograd node and the no-grad inference path, so both run exactly the same
    casts, GEMMs and kernels in the same order.
    """
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Fused site uses atomic gradients")
    if not (y.is_cuda and x.is_cuda and core.is_cuda):
        raise ValueError("The fused BF16 site requires CUDA tensors")
    if A.dtype != torch.float32 or B.dtype != torch.float32 or core.dtype != torch.float32 \
            or shared.dtype != torch.float32:
        raise ValueError("The fused BF16 site keeps FP32 parameters")
    hidden, rank, out_width = A.shape[1], A.shape[0], B.shape[0]
    lead = x.shape[:-1]
    xb = (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)).reshape(-1, hidden)
    Ab, Bb = _bf16_copy(A), _bf16_copy(B)
    zb = xb.mm(Ab.t())
    tokens = zb.shape[0]
    routes2 = routes.reshape(tokens, -1).contiguous()
    active2 = active.reshape(tokens).contiguous()
    tb = torch.empty_like(zb)
    raw = torch.empty((tokens, rank), dtype=torch.float32, device=zb.device)
    shared_c = shared.contiguous()
    block = triton.next_power_of_2(rank)
    _coords_bf16[(tokens,)](zb, core, shared_c, routes2, active2, tb, raw,
                            rank, core.shape[0], routes2.shape[1], core.stride(0), core.stride(1),
                            silu, block, num_warps=1, enable_fp_fusion=False)
    db = tb.mm(Bb.t())
    y2 = y.reshape(tokens, out_width).contiguous()
    out = torch.empty_like(y2)
    n = out.numel()
    _scale_add[(triton.cdiv(n, 1024),)](y2, db, out, n, float(scale), BLOCK=1024)
    saved = (xb, zb, Ab, Bb, tb, raw, routes2, active2, shared_c)
    meta = (lead, x.dtype, float(scale), silu, tuple(core.shape), block, y.shape)
    return out.reshape(y.shape), saved, meta


# --- No-grad inference path ---------------------------------------------------------------------
# Same casts, GEMMs, coordinate kernel and rounding as ``_site_forward``, so the output bits are the
# same. The LoRA-shared work stays plain PyTorch, as in PEFT LoRA:
# ``zb = xb @ Ab^T``, ``db = tb @ Bb^T``, ``y + bf16(float(db) * scale)`` as bf16 ``mul_`` + ``add``
# (FP32 opmath, round-to-nearest-even, which is the arithmetic ``_scale_add`` reproduces).
# The LexA-specific lexical work, i.e. the coordinate kernel (route gather and sum, SiLU, diagonal
# and shared cores), is what gets optimized here:
# * it is launched through its compiled launcher directly. It is the same kernel function,
#   compiled without pointer-alignment specialization, so one compiled kernel serves every call
#   with the same dtypes and constexprs. Alignment specialization changes memory instructions,
#   not arithmetic;
# * its backward-only output (``raw``) and its ``tb`` reuse one buffer per shape;
# * parameter checks run once per parameter set, and contiguous tensors are viewed, not copied.
_CHECKED = {}
_INFER_BUFFERS = {}
_LAST_BUFFERS = [None]  # (tokens, rank, device, tb, raw) of the latest call: decode reuses it
_BLOCKS = {}
_COORD_POINTERS = ["ZB", "CORE", "SHARED", "ROUTES", "ACTIVE", "OUTB", "RAW"]
_coords_bf16_inference = triton.jit(_coords_bf16.fn, do_not_specialize=["ROWS"],
                                    do_not_specialize_on_alignment=_COORD_POINTERS + ["ROWS"])
_COORD_KERNELS = {}
_raw_stream = torch._C._cuda_getCurrentRawStream


def _hook_active(hook):
    # Triton keeps an (empty) HookChain installed by default; only registered calls count.
    if hook is None:
        return False
    calls = getattr(hook, "calls", None)
    return True if calls is None else bool(calls)


from triton import knobs as _knobs  # noqa: E402  (after the kernels; module-level, not per call)

_RUNTIME = _knobs.runtime


def _hooks_active():
    return _hook_active(_RUNTIME.launch_enter_hook) or _hook_active(_RUNTIME.launch_exit_hook)


def _launch_coords(tokens, args, key, device_index):
    """``_coords_bf16_inference[(tokens,)](*args)``, through the compiled launcher once compiled."""
    kernel = _COORD_KERNELS.get(key)
    if kernel is None or _hooks_active():
        _COORD_KERNELS[key] = _coords_bf16_inference[(tokens,)](*args, num_warps=1, enable_fp_fusion=False)
        return
    kernel.run(tokens, 1, 1, _raw_stream(device_index), kernel.function, kernel.packed_metadata, None,
               None, None, *args)


# --- No-grad inference path, FP32 adapter compute ----------------------------------------------
# ``AdapterLinear.forward``'s FP32 branch with the diagonal Triton coordinates, for no-grad eval:
#   z = x.float() @ A.T;  fast_z = coordinates(z, core, shared, routes, active);
#   delta = (fast_z @ B.T) * scale;  return y + delta.to(y.dtype)
# The LoRA-shared ops (input cast to FP32, A/B GEMMs, scale, residual) are the same PyTorch calls as that
# branch, i.e. the same structure as a default (FP32-adapter) PEFT LoRA. Only LexA-specific host work is
# cut: the coordinate kernel (``diagonal_kernel._coordinates``, recompiled without pointer-alignment
# specialization) is launched directly instead of through the autograd Function and its per-call checks,
# copies and allocations; its outputs reuse one buffer set; checks run once per site.
_FP32_POINTERS = ["Z", "CORE", "SHARED", "ROUTES", "ACTIVE", "OUT", "RAW"]
_FP32_JIT = []
_FP32_KERNELS = {}
_FP32_BUFFERS = {}  # rank -> (tokens, device, out, raw): one output set per rank, reused by every site


def _fp32_buffers(tokens, rank, device):
    last = _FP32_BUFFERS.get(rank)
    if last is not None and last[0] == tokens and last[1] == device:
        return last[2], last[3]
    out = torch.empty((tokens, rank), dtype=torch.float32, device=device)
    raw = torch.empty((tokens, rank), dtype=torch.float32, device=device)
    _FP32_BUFFERS[rank] = (tokens, device, out, raw)
    return out, raw


def _fp32_coordinates_jit():
    if not _FP32_JIT:
        from . import diagonal_kernel
        _FP32_JIT.append(triton.jit(diagonal_kernel._coordinates.fn, do_not_specialize=["ROWS"],
                                    do_not_specialize_on_alignment=_FP32_POINTERS + ["ROWS"]))
    return _FP32_JIT[0]


def run_fp32_site(layer, x, y, routes, plan):
    """The FP32 branch of ``AdapterLinear.forward`` (diagonal Triton coordinates) for a no-grad eval call.

    Called straight from ``forward`` with the module, so the whole LexA-side host work is this one function.
    It keeps one per-site entry: the A/B/shared parameter objects and their storages (rebuilt if any
    changes), the ``A.T``/``B.T`` views (the same views every call, so the same GEMMs), rank, block,
    and the compiled coordinate kernel with its launch constants. A CPU-bank packet's row view of its
    routes is the once-per-step view ``_Sites.install`` leaves, when it views these exact routes. After a
    call it leaves the site's decode-step entry (``_store_fp32_entry``), which ``AdapterLinear.forward``
    uses instead of this function inside batched generation.
    """
    state, params = layer.__dict__, layer._parameters
    A, B = params["A"], params["B"]
    shared_param = params["shared_core"]
    fp = state.get("_fp32_site")
    if (fp is None or fp[0] is not A or fp[1] is not B or fp[2] is not shared_param
            or fp[3] != A.data_ptr() or fp[4] != B.data_ptr()):
        shared = shared_param
        if A.dtype is not torch.float32 or B.dtype is not torch.float32 or shared.dtype is not torch.float32:
            raise ValueError("Fused diagonal coordinates require FP32 tensors")
        if not (A.is_cuda and B.is_cuda and shared.is_cuda):
            raise ValueError("Fused diagonal coordinates require one CUDA device")
        rank = A.shape[0]
        if shared.shape != (rank,) or not shared.is_contiguous():
            raise ValueError("Fused diagonal coordinate shape mismatch")
        block = _BLOCKS.get(rank)
        if block is None:
            block = _BLOCKS[rank] = triton.next_power_of_2(rank)
        fp = [A, B, shared_param, A.data_ptr(), B.data_ptr(), A.T, B.T, rank, block, shared, None]
        state["_fp32_site"] = fp
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Triton diagonal reduction uses atomic gradients")
    active = state["route_active"]
    if routes is None or active is None or routes.shape[:2] != x.shape[:2]:
        raise RuntimeError("Missing/full-context routing mismatch")
    packet = state["offload_packet"]
    routes2 = None
    if packet is not None:
        tables = packet.tables
        core = (tables[state["offload_site"]] if packet.event is None and tables is not None
                else packet.table(state["offload_site"]))
        packed = packet.__dict__.get("routes_flat")
        if packed is not None and packed[0] is routes:
            routes2 = packed[1]
    else:
        core = params["core"]
    if core.dtype is not torch.float32 or not core.is_cuda or core.shape[1] != fp[7]:
        raise ValueError("Fused diagonal coordinates require FP32 tensors")
    z = x.float() @ fp[5]                                  # LoRA-shared: FP32 input cast and A projection
    rank, block, shared = fp[7], fp[8], fp[9]
    tokens = z.numel() // rank
    width = routes.shape[-1]
    if routes2 is None:
        routes2 = routes.view(tokens, width) if routes.is_contiguous() else routes.reshape(tokens, width).contiguous()
    active2 = active.view(tokens) if active.is_contiguous() else active.reshape(tokens).contiguous()
    if routes2.dtype is not torch.long or active2.dtype is not torch.bool:
        raise ValueError("Fused diagonal routes/activity require int64/bool on the same device")
    silu = plan[1]
    device = z.device
    out, raw = _fp32_buffers(tokens, rank, device)
    stride0, stride1 = core.stride(0), core.stride(1)
    args = (z, core, shared, routes2, active2, out, raw,
            rank, core.shape[0], width, stride0, stride1, silu, block)
    launch = fp[10]
    if (launch is not None and launch[0] == width and launch[1] == stride0 and launch[2] == stride1
            and not _hooks_active()):
        kernel = launch[3]
        kernel.run(tokens, 1, 1, _raw_stream(device.index), kernel.function, kernel.packed_metadata, None,
                   None, None, *args)
    else:
        key = (rank, width, stride0, stride1, silu, block)
        kernel = _FP32_KERNELS.get(key)
        if kernel is None or _hooks_active():
            kernel = _FP32_KERNELS[key] = _fp32_coordinates_jit()[(tokens,)](*args, num_warps=1,
                                                                            enable_fp_fusion=False)
        else:
            kernel.run(tokens, 1, 1, _raw_stream(device.index), kernel.function, kernel.packed_metadata, None,
                       None, None, *args)
        fp[10] = (width, stride0, stride1, kernel)
    entry = state.get("_fp32_fast")
    if entry is None or entry[5] is not kernel:
        _store_fp32_entry(layer, fp, kernel, core, width, stride0, stride1, plan, packet)
    fast_z = out.view(z.shape)
    delta = (fast_z @ fp[6]) * state["scale"]              # LoRA-shared: B projection and scale
    return y + delta.to(y.dtype)                           # LoRA-shared: residual


# --- Decode-step FP32 sites ---------------------------------------------------------------------
# Inside batched generation every site of one step reads the same routes, activity and output
# buffers, and its own A/B/core/kernel never change during a generation. So the work run_fp32_site
# repeats per call is split: a per-site entry (``_fp32_fast``, built here after a site's first call and
# checked once per generation by ``check_fp32_entries``) and a per-step record (``fp32_step``, built
# once per step by ``_Sites.install`` into ``lexa.layers.FP32_STEP``). ``AdapterLinear.forward`` then
# launches the coordinate kernel from those two directly. The LoRA-shared ops are unchanged:
# ``x.float() @ A.T``, ``(fast_z @ B.T) * scale``, ``y + delta.to(y.dtype)``.
#
# entry: (rank, A.T, B.T, scale, device index, kernel, route width, head, tail, offload site,
#         packet constants, checked objects)
#   device-resident core: head = (core, shared), tail = the launch constants after the buffers
#   CPU-bank packet core: head = tail = None; the core is this step's packet table of ``offload site``,
#                         and packet constants = (shared, silu, block, stride0, stride1)
# step:  (routes, packet, {rank: (z shape, fast_z view, tokens, (routes2, active2, out, raw))},
#         route width)

def _store_fp32_entry(layer, fp, kernel, core, width, stride0, stride1, plan, packet):
    from .layers import FP32_RANKS
    state = layer.__dict__
    rank, block, shared = fp[7], fp[8], fp[9]
    silu = plan[1]
    core_param = None
    if packet is not None:
        head = tail = None
        site, constants = state["offload_site"], (shared, silu, block, stride0, stride1)
    else:
        core_param = core
        head = (core, shared)
        tail = (rank, core.shape[0], width, stride0, stride1, silu, block)
        site = constants = None
    checked = (fp[0], fp[1], fp[2], fp[3], fp[4], core_param,
               None if core_param is None else core_param.data_ptr(), state["scale"])
    state["_fp32_fast"] = (rank, fp[5], fp[6], state["scale"], fp[0].device.index, kernel, width,
                           head, tail, site, constants, checked)
    FP32_RANKS.add(rank)


def check_fp32_entries(layers):
    """Drop entries whose parameters were replaced since they were built (once per generation)."""
    for layer in layers:
        state = layer.__dict__
        entry = state.get("_fp32_fast")
        if entry is None:
            continue
        params = layer._parameters
        A, B, shared, a_ptr, b_ptr, core, core_ptr, scale = entry[11]
        if (A is not params.get("A") or B is not params.get("B") or shared is not params.get("shared_core")
                or a_ptr != A.data_ptr() or b_ptr != B.data_ptr() or scale is not state["scale"]
                or (core is not None and (core is not params.get("core") or core_ptr != core.data_ptr()))):
            del state["_fp32_fast"]


def fp32_step(routes, active, packet):
    """This step's shared site inputs, or None where a site must take run_fp32_site."""
    from .layers import FP32_RANKS
    if (not routes.is_cuda or active is None or torch.are_deterministic_algorithms_enabled()
            or _hooks_active()):
        return None
    if packet is not None:
        packed = packet.__dict__.get("routes_flat")
        if (packet.event is not None or packet.tables is None or packed is None
                or packed[0] is not packet.routes):
            return None
        source, routes2 = packet.routes, packed[1]
    else:
        if not routes.is_contiguous():
            return None
        source, routes2 = routes, routes.view(-1, routes.shape[-1])
    lead = tuple(source.shape[:2])
    if (source.dim() != 3 or tuple(active.shape) != lead or not active.is_contiguous()
            or routes2.dtype is not torch.long or active.dtype is not torch.bool):
        return None
    active2 = active.view(-1)
    tokens = routes2.shape[0]
    buffers = {}
    for rank in FP32_RANKS:
        out, raw = _fp32_buffers(tokens, rank, routes.device)
        buffers[rank] = (torch.Size(lead + (rank,)), out.view(lead + (rank,)), tokens,
                         (routes2, active2, out, raw))
    return (routes, packet, buffers, source.shape[-1])


def _check_once(y, x, A, B, core, shared):
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Fused site uses atomic gradients")
    key = (id(A), id(B), id(shared))
    seen = _CHECKED.get(key)
    if seen is None or seen[0] is not A or seen[1] is not B or seen[2] is not shared:
        if not (y.is_cuda and x.is_cuda and A.is_cuda):
            raise ValueError("The fused BF16 site requires CUDA tensors")
        if A.dtype != torch.float32 or B.dtype != torch.float32 or shared.dtype != torch.float32:
            raise ValueError("The fused BF16 site keeps FP32 parameters")
        _CHECKED[key] = (A, B, shared)
    # The core can be a fresh per-step offload packet view; its two properties are re-read.
    if not core.is_cuda or core.dtype != torch.float32:
        raise ValueError("The fused BF16 site keeps FP32 parameters")


def _infer_buffers(device, tokens, rank):
    """Row slices of one grow-only buffer set per (device, rank); stream order serializes reuse."""
    key = (device, rank)
    buffers = _INFER_BUFFERS.get(key)
    if buffers is None or buffers[0].shape[0] < tokens:
        buffers = (torch.empty((tokens, rank), dtype=torch.bfloat16, device=device),
                   torch.empty((tokens, rank), dtype=torch.float32, device=device))
        _INFER_BUFFERS[key] = buffers
    tb, raw = buffers
    return tb[:tokens], raw[:tokens]


def _as_rows(t, rows):
    return t.view(rows, -1) if t.is_contiguous() else t.reshape(rows, -1).contiguous()


def _inference(y, x, Ab, Bb, core, shared, routes, active, scale, silu):
    """Shared body: LoRA-shared ops in PyTorch, the LexA coordinate kernel launched directly."""
    hidden, rank = Ab.shape[1], Ab.shape[0]
    if x.dtype is not torch.bfloat16:
        x = x.to(torch.bfloat16)
    xb = _as_rows(x, x.numel() // hidden)
    zb = xb.mm(Ab.t())                                     # LoRA-shared: A projection (PyTorch GEMM)
    tokens = zb.shape[0]
    routes2 = _as_rows(routes, tokens)
    active2 = active.view(tokens) if active.is_contiguous() else active.reshape(tokens).contiguous()
    device = zb.device
    tb, raw = _infer_buffers(device, tokens, rank)
    if not shared.is_contiguous():
        shared = shared.contiguous()
    block = _BLOCKS.get(rank)
    if block is None:
        block = _BLOCKS[rank] = triton.next_power_of_2(rank)
    width, stride0, stride1 = routes2.shape[1], core.stride(0), core.stride(1)
    _launch_coords(tokens, (zb, core, shared, routes2, active2, tb, raw,
                            rank, core.shape[0], width, stride0, stride1, silu, block),
                   (zb.dtype, core.dtype, routes2.dtype, active2.dtype, rank, width, stride0, stride1,
                    silu, block), device.index)
    db = tb.mm(Bb.t())                                     # LoRA-shared: B projection (PyTorch GEMM)
    out = _as_rows(y, tokens) + db.mul_(scale)             # LoRA-shared: scale and residual (PyTorch)
    return out.view(y.shape)


def _site_forward_inference(y, x, A, B, core, shared, routes, active, scale, silu):
    """``_site_forward(...)[0]`` for no-grad callers (``fused_bf16_site``), with less host work."""
    _check_once(y, x, A, B, core, shared)
    return _inference(y, x, _bf16_copy(A), _bf16_copy(B), core, shared, routes, active, scale, silu)


def site_inference(y, x, A, B, core, shared, routes, active, scale, silu, cache):
    """``_site_forward_inference`` for ``AdapterLinear.forward``'s no-grad eval branch.

    ``cache`` is the calling module's ``__dict__``. Its bf16 A/B copies and the one-time parameter
    check live there, under ``_bf16_copy``'s validity rule (same tensors, ``_version``, storage,
    optimizer generation), instead of a global dict lookup per weight.
    """
    entry = cache.get("_inference_bf16")
    generation = _GENERATION[0]
    if (entry is None or entry[0] is not A or entry[1] != A._version or entry[2] is not B
            or entry[3] != B._version or entry[4] != generation
            or entry[5] != A.data_ptr() or entry[6] != B.data_ptr()):
        _check_once(y, x, A, B, core, shared)
        Ab, Bb = A.detach().to(torch.bfloat16), B.detach().to(torch.bfloat16)
        rank = A.shape[0]
        block = _BLOCKS.get(rank)
        if block is None:
            block = _BLOCKS[rank] = triton.next_power_of_2(rank)
        # Per-site plan: bf16 copies of the FP32 A/B masters, shapes and
        # the coordinate kernel's launch constants; the compiled kernel slot is filled on first launch.
        entry = [A, A._version, B, B._version, generation, A.data_ptr(), B.data_ptr(),
                 Ab, Bb, A.shape[1], rank, block, None]
        cache["_inference_bf16"] = entry
    elif torch.are_deterministic_algorithms_enabled() or not core.is_cuda or core.dtype is not torch.float32:
        _check_once(y, x, A, B, core, shared)
    Ab, Bb, hidden, rank, block = entry[7], entry[8], entry[9], entry[10], entry[11]
    if x.dtype is not torch.bfloat16:
        x = x.to(torch.bfloat16)
    tokens = x.numel() // hidden
    xb = x.view(tokens, hidden) if x.is_contiguous() else x.reshape(tokens, hidden).contiguous()
    zb = xb.mm(Ab.t())                                     # LoRA-shared: A projection (PyTorch GEMM)
    width = routes.shape[-1]
    routes2 = routes.view(tokens, width) if routes.is_contiguous() else routes.reshape(tokens, width).contiguous()
    active2 = active.view(tokens) if active.is_contiguous() else active.reshape(tokens).contiguous()
    if not shared.is_contiguous():
        shared = shared.contiguous()
    device = zb.device
    last = _LAST_BUFFERS[0]
    if last is not None and last[0] == tokens and last[1] == rank and last[2] == device:
        tb, raw = last[3], last[4]
    else:
        tb, raw = _infer_buffers(device, tokens, rank)
        _LAST_BUFFERS[0] = (tokens, rank, device, tb, raw)
    stride0, stride1 = core.stride(0), core.stride(1)
    args = (zb, core, shared, routes2, active2, tb, raw,
            rank, core.shape[0], width, stride0, stride1, silu, block)
    plan = entry[12]
    if (plan is not None and plan[0] == width and plan[1] == stride0 and plan[2] == stride1
            and plan[3] is zb.dtype and plan[5] is routes2.dtype and plan[6] is active2.dtype
            and not _hooks_active()):
        kernel = plan[4]
        kernel.run(tokens, 1, 1, _raw_stream(device.index), kernel.function, kernel.packed_metadata, None,
                   None, None, *args)
    else:
        key = (zb.dtype, core.dtype, routes2.dtype, active2.dtype, rank, width, stride0, stride1,
               silu, block)
        _launch_coords(tokens, args, key, device.index)
        kernel = _COORD_KERNELS.get(key)
        entry[12] = (None if kernel is None or core.dtype is not torch.float32 else
                     (width, stride0, stride1, zb.dtype, kernel, routes2.dtype, active2.dtype))
    db = tb.mm(Bb.t())                                     # LoRA-shared: B projection (PyTorch GEMM)
    y2 = y.view(tokens, -1) if y.is_contiguous() else y.reshape(tokens, -1).contiguous()
    out = y2 + db.mul_(scale)                              # LoRA-shared: scale and residual (PyTorch)
    return out.view(y.shape)


class _FusedBf16Site(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, x, A, B, core, shared, routes, active, scale, silu):
        out, saved, meta = _site_forward(y, x, A, B, core, shared, routes, active, scale, silu)
        ctx.save_for_backward(*saved)
        ctx.meta = meta
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        xb, zb, Ab, Bb, tb, raw, routes, active, shared = ctx.saved_tensors
        lead, x_dtype, scale, silu, core_shape, block, y_shape = ctx.meta
        tokens, rank = zb.shape
        g = gradient.reshape(tokens, -1)
        grad_y = gradient if ctx.needs_input_grad[0] else None
        # y + delta.to(y.dtype) -> ToCopy backward, then (db * scale) -> Mul backward.
        gdb = (g if g.dtype == torch.bfloat16 else g.to(torch.bfloat16)) * scale
        # db = tb @ Bb^T with Bb^T a column-major view: autograd's mm formulas.
        gtb = gdb.mm(Bb)
        grad_B = gdb.t().mm(tb).to(torch.float32) if ctx.needs_input_grad[3] else None
        gzb = torch.empty_like(zb)
        need_core, need_shared = ctx.needs_input_grad[4], ctx.needs_input_grad[5]
        dc = torch.zeros(core_shape, dtype=torch.float32, device=zb.device) if need_core else None
        ds = torch.empty((tokens, rank), dtype=torch.float32, device=zb.device) if need_shared else None
        _coords_bf16_backward[(tokens,)](zb, shared, routes, active, raw, gtb.contiguous(), gzb,
                                         dc, ds, rank, core_shape[0], routes.shape[1], silu,
                                         need_core, need_shared, block, num_warps=1,
                                         enable_fp_fusion=False)
        grad_x = gzb.mm(Ab) if ctx.needs_input_grad[1] else None
        if grad_x is not None:
            grad_x = grad_x.reshape(*lead, Ab.shape[1])
            if x_dtype != torch.bfloat16:
                grad_x = grad_x.to(x_dtype)
        grad_A = gzb.t().mm(xb).to(torch.float32) if ctx.needs_input_grad[2] else None
        grad_shared = ds.sum(0) if ds is not None else None
        return (grad_y, grad_x, grad_A, grad_B, dc, grad_shared, None, None, None, None)


def fused_bf16_site(y, x, A, B, core, shared, routes, active, *, scale, silu):
    """``y + (bf16(coords(bf16(x) A^T)) B^T) * scale`` as one autograd node."""
    silu = bool(silu)
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (y, x, A, B, core, shared)):
        # Inference (e.g. KV-cached decoding): the same forward without the autograd node and its
        # saved tensors, which are pure host overhead at decode shapes. Bitwise identical output.
        return _site_forward_inference(y, x, A, B, core, shared, routes, active, float(scale), silu)
    return _FusedBf16Site.apply(y, x, A, B, core, shared, routes, active, float(scale), silu)
