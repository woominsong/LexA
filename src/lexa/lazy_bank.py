"""Exact deferred dense AdamW for CPU-offloaded lexical banks.

The CPU master keeps row-major weight, first and second moments plus the
optimizer clock through which each row is materialized.  A training step
gathers only the rows its microbatches route to, replays every zero-gradient
AdamW update those rows missed (epsilon, bias correction, per-step LR and
decoupled decay included), and then applies the current dense AdamW update on
GPU.  Rows that no computation reads stay physically stale; any reader of the
canonical tensors (checkpoint, export, evaluation) first materializes them.

This is the ordinary dense AdamW recurrence evaluated late, not SparseAdam,
not momentum truncation and not a closed-form approximation.  Floating-point
rounding may differ from a CPU dense update; the algorithm does not.
Scope: one process, fixed betas/epsilon, no AMSGrad/maximize/closures.

The lexical-bank CPU storage binding (``bind_cpu_bank``, ``prepare_cpu_bank``) lives here too:
``lexical_storage: cpu`` keeps every site's core on the host behind one ``LazyCpuBank``.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import time
import weakref

import torch
from torch.autograd.function import once_differentiable

try:  # Triton is optional; the torch replay is the reference implementation.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only environments
    triton = None



_SPLIT_PLANS = {}


def _split_plan(layout):
    """Column widths when every site is a 1-D row slice laid out back to back from column 0, else None.

    Then ``packed.split(widths, dim=1)`` returns exactly the views the per-site slicing loop builds
    (same storage, offsets, strides and shapes) in one call instead of one Python slice per site.
    """
    cached = _SPLIT_PLANS.get(id(layout))
    if cached is not None and cached[0] is layout:
        return cached[1]
    widths, offset = [], 0
    for start, stop, shape in layout:
        if start != offset or len(shape) != 1 or shape[0] != stop - start:
            widths = None
            break
        widths.append(stop - start)
        offset = stop
    _SPLIT_PLANS[id(layout)] = (layout, widths)
    return widths


def split_sites(packed, layout):
    """Per-site column views of a packed no-grad working set."""
    widths = _split_plan(layout)
    if widths is not None and packed.dim() == 2 and packed.shape[1] == sum(widths):
        return packed.split(widths, dim=1)
    return tuple(packed[:, start:stop].reshape(packed.shape[0], *shape)
                 for start, stop, shape in layout)


class _WorkingSiteRows(torch.autograd.Function):
    """One site's columns of the step working set, as a view.

    The forward output aliases the bank's step-wide weight buffer, so no
    microbatch builds a concatenated copy of the working set.  Backward adds
    this site's gradient straight into its columns of the step-wide gradient
    buffer and returns nothing.  The incoming gradient is therefore released
    as soon as it has been added, and no ``.grad`` can be a view that pins a
    larger microbatch buffer (as ``cat`` backward plus AccumulateGrad would).
    """
    @staticmethod
    def forward(ctx, anchor, bank, generation, rows, site):
        ctx.bank, ctx.generation, ctx.rows, ctx.site = bank, generation, rows, site
        start, stop, shape = bank.layout[site]
        return bank._work[:rows, start:stop].view(rows, *shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        ctx.bank._accumulate(ctx.generation, ctx.rows, ctx.site, gradient)
        return None, None, None, None, None


class LazyPacket:
    """One graph's working-set table and compact routes."""
    def __init__(self, tables, routes, values, event=None):
        self.tables = tables
        self.routes = routes
        self.values = values
        self.event = event
        self.waited_streams = None

    def release(self):
        """Drop tensor references once the step that built this packet is applied.

        Modules keep their last ``offload_packet`` until the next forward; without
        this the finished step's working-set views would stay alive with it.
        """
        self.tables = self.routes = self.values = self.event = None

    def wait_now(self):
        """Make the current stream wait for the packet's transfer once, for single-stream consumers.

        ``table`` would otherwise do this at the first site lookup (and check the stream at every
        one). The values read are the same; only where the stream wait is enqueued moves.
        """
        if self.event is not None and self.tables is not None:
            stream = torch.cuda.current_stream(self.values.device)
            stream.wait_event(self.event)
            self.values.record_stream(stream)
            self.routes.record_stream(stream)
            self.event = None

    def table(self, site):
        if self.tables is None:
            raise RuntimeError("Lazy bank packet was released by its optimizer step")
        if self.event is not None:
            stream = torch.cuda.current_stream(self.values.device)
            if self.waited_streams is None:
                self.waited_streams = set()
            if stream.cuda_stream not in self.waited_streams:
                stream.wait_event(self.event)
                self.values.record_stream(stream)
                self.routes.record_stream(stream)
                self.waited_streams.add(stream.cuda_stream)
        return self.tables[site]


# ---------------------------------------------------------------------------
# Replay of absent zero-gradient AdamW updates.

def _scalar_tables(history, first, last, betas, device):
    """Per-update scalars for updates first+1 .. last (clock indices)."""
    beta1, beta2 = betas
    lrs, decays = history.window(first, last)
    step_size, bc2_sqrt, decay = [], [], []
    for offset, (lr, wd) in enumerate(zip(lrs, decays)):
        step = first + offset + 1
        step_size.append(lr / (1 - beta1 ** step))
        bc2_sqrt.append((1 - beta2 ** step) ** .5)
        decay.append(1 - lr * wd)
    make = lambda values: torch.tensor(values, dtype=torch.float32, device=device)
    return make(step_size), make(bc2_sqrt), make(decay), any(wd != 0 for wd in decays)


def replay_reference_(w, m, v, clocks, target, history, betas, eps):
    """Torch replay, identical operation order to single-tensor AdamW.

    Rows are sorted by clock so the rows still behind at update ``s`` form a
    prefix; every active row takes exactly the dense zero-gradient update.
    """
    if not len(clocks):
        return
    first = int(clocks.min())
    if first >= target:
        return
    order = torch.argsort(clocks.to(w.device), stable=True)
    sorted_clocks = clocks.to(w.device)[order]
    ws, ms, vs = w[order], m[order], v[order]
    beta1, beta2 = betas
    lrs, decays = history.window(first, target)
    for offset, (lr, wd) in enumerate(zip(lrs, decays)):
        step = first + offset + 1
        count = int(torch.searchsorted(sorted_clocks, torch.tensor(step, device=w.device)))
        if count == 0:
            continue
        pw, pm, pv = ws[:count], ms[:count], vs[:count]
        if wd:
            pw.mul_(1 - lr * wd)
        pm.lerp_(torch.zeros_like(pm), 1 - beta1)
        pv.mul_(beta2)
        bias_correction1 = 1 - beta1 ** step
        bias_correction2_sqrt = (1 - beta2 ** step) ** .5
        denom = (pv.sqrt() / bias_correction2_sqrt).add_(eps)
        pw.addcdiv_(pm, denom, value=-(lr / bias_correction1))
    w[order], m[order], v[order] = ws, ms, vs


if triton is not None:
    @triton.jit
    def _replay_kernel(W, M, V, CLOCK, STEP_SIZE, BC2_SQRT, DECAY, width, stride,
                       first, target, one_minus_beta1, beta2, eps,
                       HAS_DECAY: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = columns < width
        offsets = row.to(tl.int64) * stride + columns
        start = tl.load(CLOCK + row).to(tl.int32)
        w = tl.load(W + offsets, mask=mask, other=0.)
        m = tl.load(M + offsets, mask=mask, other=0.)
        v = tl.load(V + offsets, mask=mask, other=0.)
        for step in range(start, target):
            index = step - first
            if HAS_DECAY:
                w = w * tl.load(DECAY + index)
            m = m - one_minus_beta1 * m
            v = v * beta2
            denom = tl.sqrt(v) / tl.load(BC2_SQRT + index) + eps
            w = w - tl.load(STEP_SIZE + index) * m / denom
        tl.store(W + offsets, w, mask=mask)
        tl.store(M + offsets, m, mask=mask)
        tl.store(V + offsets, v, mask=mask)


def replay_(w, m, v, clocks, target, history, betas, eps, backend="auto"):
    """Bring rows from their clocks to ``target`` in place; returns replayed updates."""
    if not len(clocks):
        return 0
    first = int(clocks.min())
    if first >= target:
        return 0
    work = int((target - clocks.clamp(max=target)).sum())
    use_triton = (backend in ("auto", "triton") and triton is not None
                  and w.device.type == "cuda" and w.stride(1) == 1
                  and m.stride() == w.stride() and v.stride() == w.stride())
    if backend == "triton" and not use_triton:
        raise RuntimeError("Triton lazy replay unavailable for these tensors")
    if not use_triton:
        replay_reference_(w, m, v, clocks, target, history, betas, eps)
        return work
    step_size, bc2_sqrt, decay, has_decay = _scalar_tables(history, first, target, betas, w.device)
    rows, width = w.shape
    block = 256
    grid = (rows, triton.cdiv(width, block))
    _replay_kernel[grid](w, m, v, clocks.to(w.device, torch.int64), step_size, bc2_sqrt, decay,
                         width, w.stride(0), first, target, float(1 - betas[0]),
                         float(betas[1]), float(eps), HAS_DECAY=has_decay, BLOCK=block)
    return work


class UpdateHistory:
    """LR and decoupled decay of every bank update after ``origin``."""
    def __init__(self, origin=0):
        self.origin = int(origin)
        self.lr = []
        self.weight_decay = []

    @property
    def clock(self):
        return self.origin + len(self.lr)

    def append(self, lr, weight_decay):
        self.lr.append(float(lr))
        self.weight_decay.append(float(weight_decay))

    def window(self, first, last):
        if first < self.origin or last > self.clock:
            raise RuntimeError(f"Lazy AdamW history lacks updates {first + 1}..{last}")
        return (self.lr[first - self.origin:last - self.origin],
                self.weight_decay[first - self.origin:last - self.origin])

    def reset(self, origin):
        self.origin = int(origin)
        self.lr, self.weight_decay = [], []


# ---------------------------------------------------------------------------
# CPU master bank.

class _PinnedPool:
    """Grow-only pinned staging; reuse waits on the last transfer's event."""
    def __init__(self):
        self.buffers = {}
        self.events = {}

    def get(self, name, rows, width, dtype=torch.float32):
        buffer = self.buffers.get(name)
        if buffer is None or buffer.shape[0] < rows or buffer.shape[1] != width or buffer.dtype != dtype:
            capacity = max(rows, 1 if buffer is None else int(buffer.shape[0] * 1.25))
            buffer = torch.empty((capacity, width), dtype=dtype, pin_memory=torch.cuda.is_available())
            self.buffers[name] = buffer
            self.events.pop(name, None)
        event = self.events.pop(name, None)
        if event is not None:
            event.synchronize()
        return buffer[:rows]

    def record(self, name, stream):
        event = torch.cuda.Event()
        event.record(stream)
        self.events[name] = event


class LazyCpuBank:
    """CPU row-major masters plus per-row clocks; GPU working sets per step.

    The canonical per-site parameters alias columns of the row-major weight
    master, so checkpoint shapes are unchanged.  They are current only after
    ``materialize()``; ``adapter_state`` and the optimizer state dict call it.
    """
    def __init__(self, parameters, *, replay_backend="auto", cache_rows=0):
        self.parameters = tuple(parameters)
        if not self.parameters or any(p.device.type != "cpu" or p.dtype != torch.float32
                                      or p.ndim < 2 or not p.requires_grad for p in self.parameters):
            raise ValueError("Lazy CPU bank requires trainable CPU float32 row tensors")
        self.rows = self.parameters[0].shape[0]
        if any(p.shape[0] != self.rows for p in self.parameters):
            raise ValueError("Packed CPU sites must share row IDs")
        layout, offset = [], 0
        for parameter in self.parameters:
            width = math.prod(parameter.shape[1:])
            layout.append((offset, offset + width, tuple(parameter.shape[1:])))
            offset += width
        self.layout = tuple(layout)
        self.width = offset
        self.weight = torch.cat([p.detach().flatten(1) for p in self.parameters], dim=1)
        self.exp_avg = torch.zeros_like(self.weight)
        self.exp_avg_sq = torch.zeros_like(self.weight)
        self.clock = torch.zeros(self.rows, dtype=torch.int64)
        # Rows whose w, m and v are all exactly zero are fixed points of every
        # zero-gradient AdamW update (decay included); materializing them only
        # needs the clock. Conservative: any written row is marked nonzero.
        self.nonzero = self.weight.ne(0).any(dim=1)
        for parameter, (start, stop, shape) in zip(self.parameters, self.layout):
            parameter.data = self.weight[:, start:stop].view(parameter.shape)
            parameter._lexa_lazy_bank = self
        self.history = UpdateHistory()
        self.betas = None
        self.eps = None
        self.replay_backend = replay_backend
        # Step working set: row ``slot[id]`` of one step-wide buffer holding the
        # current w|m|v of every row this step routes to, appended as new rows
        # appear, plus one step-wide gradient buffer.  Both grow geometrically
        # from the rows actually needed.  Growth happens in prefetch, between a
        # microbatch's backward and the next forward, where memory is lowest;
        # capacity reserved ahead would instead stay resident through the peak.
        self.slot = torch.full((self.rows,), -1, dtype=torch.int64)
        self.step_rows = 0
        self._work = None       # [capacity, 3 * width]
        self._grad = None       # [capacity, width]
        self._work_ids = None   # [capacity] int64 on CPU
        self._appends = 0
        self._generation = 0
        self._packets = []
        # A leaf that gives each working-set view a grad_fn; it never gets a gradient.
        self._anchor = torch.empty(0, requires_grad=True)
        self._streams = {}
        self._pool = _PinnedPool()
        self._pointers = tuple(p.data_ptr() for p in self.parameters)
        self._version = self._versions()
        self.last_stats = {}
        self._step_stats = self._empty_stats()
        # Optional versioned GPU hot-row cache: rows keep their own clocks and
        # are replayed on hit; the CPU master copy of a cached row is stale.
        self.cache_rows = int(cache_rows)
        self.cache_ids = None
        self.cache_clock = None
        self.cache_packed = None
        self.cache_pos = torch.full((self.rows,), -1, dtype=torch.int64)
        # At most one asynchronous CPU write-back of evicted rows in flight.
        self._writer = None
        self._pending = None
        self._pending_mask = torch.zeros(self.rows, dtype=torch.bool)

    # -- bookkeeping --------------------------------------------------------
    @property
    def time(self):
        return self.history.clock

    def configure(self, betas, eps):
        betas = tuple(float(b) for b in betas)
        if self.betas is not None and (betas, float(eps)) != (self.betas, self.eps):
            raise ValueError("Lazy AdamW does not support changing betas/epsilon")
        self.betas, self.eps = betas, float(eps)

    def _empty_stats(self):
        return dict(working_rows=0, new_rows=0, replayed_row_updates=0, max_gap=0,
                    h2d_bytes=0, d2h_bytes=0, gather_seconds=0., writeback_seconds=0.,
                    segments=0, materialized_rows=0, cache_hit_rows=0, evicted_rows=0,
                    drain_seconds=0.)

    def _roll_stats(self):
        """Start a new step's counters, adding the finished step's additive ones to ``cumulative_stats``
        (traffic accounting: background lookahead staging lands in whichever step's dict is current)."""
        total = getattr(self, "cumulative_stats", None) or {}
        for key, value in self._step_stats.items():
            if isinstance(value, (int, float)) and key not in ("max_gap", "segments"):
                total[key] = total.get(key, 0) + value
        total["steps"] = total.get("steps", 0) + 1
        self.cumulative_stats = total
        self._step_stats = self._empty_stats()

    def _drain(self):
        """Finish the in-flight asynchronous write-back before touching masters."""
        if self._pending is not None:
            started = time.perf_counter()
            future, ids = self._pending
            self._pending = None
            future.result()
            self._pending_mask.index_fill_(0, ids, False)
            self._mark_own_write()
            self._step_stats["drain_seconds"] += time.perf_counter() - started

    def flush_cache(self):
        """Write every cached row (with its own clock) back and empty the cache."""
        if self.cache_ids is not None and len(self.cache_ids):
            ids, clocks, packed = self.cache_ids, self.cache_clock, self.cache_packed
            self.cache_pos.index_fill_(0, ids, -1)
            self.cache_ids = self.cache_clock = self.cache_packed = None
            self._write_packed(ids, packed, clocks)
        self._drain()

    def _check_storage(self):
        self._drain()
        if tuple(p.data_ptr() for p in self.parameters) != self._pointers:
            raise RuntimeError("CPU bank storage was moved/replaced; rebuild it before use")
        if self._versions() != self._version:
            # An external in-place edit (for example load_adapter_state) is only
            # meaningful when every row is current; otherwise stale rows would
            # silently mix with new values.
            if bool((self.clock != self.time).any()):
                raise RuntimeError("External edit of a partially materialized lazy bank")
            self.nonzero = (self.weight.ne(0).any(dim=1) | self.exp_avg.ne(0).any(dim=1)
                            | self.exp_avg_sq.ne(0).any(dim=1))
            self._version = self._versions()

    def _versions(self):
        # Parameters rebound through ``.data`` keep their own version counters.
        return (self.weight._version, *(p._version for p in self.parameters))

    def _mark_own_write(self):
        self._version = self._versions()

    def _stream(self, device):
        if device not in self._streams:
            self._streams[device] = torch.cuda.Stream(device=device)
        return self._streams[device]

    # -- gather / replay / write-back --------------------------------------
    def _load_rows(self, ids, device, out=None):
        """Gather w/m/v/clock rows and bring them current on ``device``.

        With ``out`` (an ``[n, 3 * width]`` destination on ``device``), rows are
        written there directly instead of into a new buffer.
        """
        started = time.perf_counter()
        if self._pending is not None and bool(self._pending_mask.index_select(0, ids).any()):
            self._drain()
        n = len(ids)
        clocks = self.clock.index_select(0, ids)
        if device.type == "cuda":
            host = self._pool.get("gather", n, 3 * self.width)
            torch.index_select(self.weight, 0, ids, out=host[:, :self.width])
            torch.index_select(self.exp_avg, 0, ids, out=host[:, self.width:2 * self.width])
            torch.index_select(self.exp_avg_sq, 0, ids, out=host[:, 2 * self.width:])
            stream = self._stream(device)
            with torch.cuda.stream(stream):
                packed = (host.to(device, non_blocking=True) if out is None
                          else out.copy_(host, non_blocking=True))
                self._pool.record("gather", stream)
                w = packed[:, :self.width]
                m = packed[:, self.width:2 * self.width]
                v = packed[:, 2 * self.width:]
                work = replay_(w, m, v, clocks, self.time, self.history, self.betas, self.eps,
                               self.replay_backend)
                event = torch.cuda.Event()
                event.record(stream)
            self._step_stats["h2d_bytes"] += host.numel() * host.element_size()
        elif out is not None:
            packed, event = out, None
            packed[:, :self.width] = self.weight.index_select(0, ids)
            packed[:, self.width:2 * self.width] = self.exp_avg.index_select(0, ids)
            packed[:, 2 * self.width:] = self.exp_avg_sq.index_select(0, ids)
            w = packed[:, :self.width]
            m = packed[:, self.width:2 * self.width]
            v = packed[:, 2 * self.width:]
            work = replay_(w, m, v, clocks, self.time, self.history, self.betas, self.eps,
                           self.replay_backend)
        else:
            w = self.weight.index_select(0, ids)
            m = self.exp_avg.index_select(0, ids)
            v = self.exp_avg_sq.index_select(0, ids)
            packed, event = None, None
            work = replay_(w, m, v, clocks, self.time, self.history, self.betas, self.eps,
                           self.replay_backend)
        stats = self._step_stats
        stats["replayed_row_updates"] += work
        if n:
            stats["max_gap"] = max(stats["max_gap"], int(self.time - clocks.min()))
        stats["gather_seconds"] += time.perf_counter() - started
        return w, m, v, packed, event

    def _load_weight_rows(self, ids, device):
        """``_load_rows`` for rows that are already current: weight columns only, no replay."""
        started = time.perf_counter()
        if self._pending is not None and bool(self._pending_mask.index_select(0, ids).any()):
            self._drain()
        n, event = len(ids), None
        if device.type == "cuda":
            host = self._pool.get("gather_weight", n, self.width)
            torch.index_select(self.weight, 0, ids, out=host)
            # No-grad readers are single-stream and host-bound: copy on the compute stream, in order
            # ahead of the forward that reads it, instead of a side stream plus a cross-stream wait.
            stream = torch.cuda.current_stream(device)
            w = host.to(device, non_blocking=True)
            self._pool.record("gather_weight", stream)
            self._step_stats["h2d_bytes"] += host.numel() * host.element_size()
        else:
            w = self.weight.index_select(0, ids)
        self._step_stats["gather_seconds"] += time.perf_counter() - started
        return w, event

    def _write_rows(self, ids, w, m, v, clock):
        packed = torch.cat((w, m, v), dim=1)
        clocks = torch.full((len(ids),), int(clock), dtype=torch.int64)
        self._write_packed(ids, packed, clocks)

    def _copy_to_masters(self, ids, host, clocks):
        self.nonzero.index_fill_(0, ids, True)
        self.weight.index_copy_(0, ids, host[:, :self.width])
        self.exp_avg.index_copy_(0, ids, host[:, self.width:2 * self.width])
        self.exp_avg_sq.index_copy_(0, ids, host[:, 2 * self.width:])
        self.clock.index_copy_(0, ids, clocks)

    def _write_packed(self, ids, packed, clocks, asynchronous=False):
        """Store [n, 3*width] rows with per-row clocks into the CPU masters."""
        started = time.perf_counter()
        self._drain()
        if packed.device.type == "cuda":
            # Distinct buffers for synchronous and asynchronous writers; the
            # pool waits for the previous user of a buffer before reuse.
            name = "writeback_async" if asynchronous else "writeback"
            host = self._pool.get(name, len(ids), 3 * self.width)
            host.copy_(packed, non_blocking=True)
            stream = torch.cuda.current_stream(packed.device)
            self._step_stats["d2h_bytes"] += host.numel() * host.element_size()
            if asynchronous:
                event = torch.cuda.Event()
                event.record(stream)
                if self._writer is None:
                    self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lexa-lazy-wb")
                def work(event=event, ids=ids, host=host, clocks=clocks):
                    event.synchronize()
                    self._copy_to_masters(ids, host, clocks)
                self._pending_mask.index_fill_(0, ids, True)
                self._pending = (self._writer.submit(work), ids)
                self._step_stats["writeback_seconds"] += time.perf_counter() - started
                return
            stream.synchronize()
        else:
            host = packed
        self._copy_to_masters(ids, host, clocks)
        self._mark_own_write()
        self._step_stats["writeback_seconds"] += time.perf_counter() - started

    # -- forward -------------------------------------------------------------
    def prefetch(self, routes, *, device=None):
        # Before the first optimizer update every row is current, so a forward (for example
        # the trainer's step-0 zero-delta gate, which runs before the optimizer exists) needs
        # no replay and no AdamW hyperparameters. Once updates exist they are required.
        if self.betas is None and self.time > 0:
            raise RuntimeError("Lazy CPU bank has no optimizer attached")
        self._check_storage()
        device = torch.device(routes.device if device is None else device)
        cpu_routes = routes.detach().to(device="cpu", dtype=torch.long)
        if cpu_routes.numel():
            low, high = torch.aminmax(cpu_routes)  # one reduction for both bounds
            if int(low) < 0 or int(high) >= self.rows:
                raise ValueError("Offload routes outside lexical bank")
        ids = torch.unique(torch.cat((torch.zeros(1, dtype=torch.long), cpu_routes.flatten())), sorted=True)
        if not torch.is_grad_enabled():
            return self._read_packet(ids, cpu_routes, device)
        if self._work is not None and (self._work.device.type != device.type or (
                device.index is not None and device.index != self._work.device.index)):
            raise RuntimeError("Lazy bank working set spans two devices in one step")
        missing = ids[self.slot.index_select(0, ids) < 0]
        if len(missing):
            self._append_rows(missing, device)
            self._step_stats["new_rows"] += len(missing)
            self._step_stats["segments"] = self._appends
        event = None
        if device.type == "cuda":
            # Every appended row was written on the side stream; one event after
            # the newest covers all of them. Consumers wait at their first lookup.
            event = torch.cuda.Event()
            event.record(self._stream(device))
        rows = self.step_rows
        compact = self.slot[cpu_routes]
        if device.type == "cuda":
            compact = compact.pin_memory().to(device, non_blocking=True)
        tables = tuple(_WorkingSiteRows.apply(self._anchor, self, self._generation, rows, site)
                       for site in range(len(self.layout)))
        packet = LazyPacket(tables, compact, self._work[:rows, :self.width], event)
        self._packets.append(weakref.ref(packet))
        self._step_stats["working_rows"] = rows
        self._update_last_stats(len(ids))
        return packet

    def _reserve(self, needed, device):
        """Ensure the step buffers hold ``needed`` rows, keeping current contents."""
        if self._work is not None and needed <= self._work.shape[0]:
            return
        old = 0 if self._work is None else self._work.shape[0]
        capacity = min(self.rows, max(needed, (5 * old) // 4))
        rows = self.step_rows
        if device.type == "cuda":
            # w|m|v rows are written by the side stream (H2D, cache copy, replay)
            # and read and updated by the compute stream.  Allocate on the compute
            # stream, which frees the block, so its release is not deferred behind
            # a cross-stream event; the side stream starts writing only after the
            # compute stream's work preceding the allocation.
            current = torch.cuda.current_stream(device)
            stream = self._stream(device)
            work = torch.empty((capacity, 3 * self.width), dtype=torch.float32, device=device)
            stream.wait_stream(current)
            if rows:
                with torch.cuda.stream(stream):
                    work[:rows].copy_(self._work[:rows])
                # The old block is read by that copy on the side stream.
                self._work.record_stream(stream)
        else:
            work = torch.empty((capacity, 3 * self.width), dtype=torch.float32)
            if rows:
                work[:rows].copy_(self._work[:rows])
        # The gradient buffer lives on the compute stream, where backward adds to it.
        grad = torch.zeros((capacity, self.width), dtype=torch.float32, device=device)
        work_ids = torch.empty(capacity, dtype=torch.int64)
        if rows:
            grad[:rows].copy_(self._grad[:rows])
            work_ids[:rows].copy_(self._work_ids[:rows])
        self._work, self._grad, self._work_ids = work, grad, work_ids

    def _append_rows(self, missing, device):
        """Append current rows for ``missing``: cache hits replayed on GPU, misses gathered."""
        start, n = self.step_rows, len(missing)
        self._reserve(start + n, device)
        destination = self._work[start:start + n]
        position = (self.cache_pos.index_select(0, missing) if self.cache_ids is not None
                    else None)
        hit = position >= 0 if position is not None else None
        if hit is None or not bool(hit.any()):
            self._load_rows(missing, device, out=destination)
            ordered = missing
        else:
            hit_ids, miss_ids = missing[hit], missing[~hit]
            hit_positions = position[hit]
            count = len(hit_ids)
            stream = self._stream(device)
            # Cache tensors were last written on the consumer stream.
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                rows = destination[:count]
                torch.index_select(self.cache_packed, 0, hit_positions.to(device, non_blocking=True),
                                   out=rows)
                clocks = self.cache_clock.index_select(0, hit_positions)
                work = replay_(rows[:, :self.width], rows[:, self.width:2 * self.width],
                               rows[:, 2 * self.width:], clocks, self.time, self.history,
                               self.betas, self.eps, self.replay_backend)
            self._step_stats["cache_hit_rows"] += count
            self._step_stats["replayed_row_updates"] += work
            if len(miss_ids):
                self._load_rows(miss_ids, device, out=destination[count:])
            ordered = torch.cat((hit_ids, miss_ids))
        self._work_ids[start:start + n] = ordered
        self.slot.index_copy_(0, ordered, torch.arange(start, start + n, dtype=torch.long))
        self.step_rows += n
        self._appends += 1

    def _accumulate(self, generation, rows, site, gradient):
        """Add one site's working-set gradient into the step gradient buffer."""
        if generation != self._generation or self._grad is None:
            raise RuntimeError("Lazy bank gradient arrived after its step's working set was discarded")
        start, stop, _ = self.layout[site]
        self._grad[:rows, start:stop].add_(gradient.reshape(rows, stop - start))

    def _read_packet(self, ids, cpu_routes, device):
        """No-grad reader: materialize the routed rows, then use them."""
        self.flush_cache()
        # Clocks never exceed ``time``, so with no optimizer update yet (time 0) every row is current.
        if not len(ids) or self.time == 0 or int(self.clock.index_select(0, ids).min()) >= self.time:
            # Every routed row is current, so replay_ would return without touching w (and m/v are
            # never read): gather and transfer the weight columns only, a third of the bytes.
            w, event = self._load_weight_rows(ids, device)
            if device.type == "cuda":
                # Remap straight into pinned staging; copy on the compute stream like the rows.
                staged = self._pool.get("remap", cpu_routes.numel(), 1, dtype=torch.long).view(cpu_routes.shape)
                torch.searchsorted(ids, cpu_routes, out=staged)
                remapped = staged.to(device, non_blocking=True)
                self._pool.record("remap", torch.cuda.current_stream(device))
            else:
                remapped = torch.searchsorted(ids, cpu_routes)
            self._update_last_stats(len(ids))
            return LazyPacket(split_sites(w, self.layout), remapped, w, event)
        w, m, v, packed, event = self._load_rows(ids, device)
        if len(ids) and int(self.clock.index_select(0, ids).min()) < self.time:
            if event is not None:
                torch.cuda.current_stream(device).wait_event(event)
            self._write_rows(ids, w, m, v, self.time)
        remapped = torch.searchsorted(ids, cpu_routes)
        if device.type == "cuda":
            remapped = remapped.pin_memory().to(device, non_blocking=True)
        self._update_last_stats(len(ids))
        return LazyPacket(split_sites(w, self.layout), remapped, w, event)

    def _update_last_stats(self, packet_rows):
        self.last_stats = {
            "bank_rows": self.rows, "working_rows": packet_rows,
            "step_working_rows": self.step_rows,
            "step_buffer_rows": 0 if self._work is None else int(self._work.shape[0]),
            "master_bytes": 3 * self.weight.numel() * self.weight.element_size(),
            "master_layout": "row_major_w_m_v", "sites": len(self.parameters),
            "storage": "cpu", "optimizer": "lazy_exact_dense_adamw",
            "optimizer_clock": self.time, **self._step_stats,
        }

    # -- optimizer side ------------------------------------------------------
    def gradient_tensors(self):
        """The step gradient, as one leaf whose ``.grad`` is the gradient buffer view.

        Global clipping scales ``.grad`` in place, which scales the buffer that
        ``apply_update`` then reads.
        """
        if not self.step_rows:
            return []
        rows = self.step_rows
        holder = self._work[:rows, :self.width].detach().requires_grad_(True)
        holder.grad = self._grad[:rows]
        return [holder]

    def discard_working_set(self):
        if self.step_rows:
            self.slot.index_fill_(0, self._work_ids[:self.step_rows], -1)
        for reference in self._packets:
            packet = reference()
            if packet is not None:
                packet.release()
        self._packets = []
        self._work = self._grad = self._work_ids = None
        self.step_rows = 0
        self._appends = 0
        self._generation += 1

    @torch.no_grad()
    def apply_update(self, lr, weight_decay):
        """The current dense AdamW update for every working row, exactly once."""
        if not self.step_rows:
            # grad=None for the whole bank: no update and no clock advance.
            self._roll_stats()
            return
        from torch.optim._functional import adamw
        rows = self.step_rows
        ids = self._work_ids[:rows].clone()
        device = self._work.device
        if device.type == "cuda":
            torch.cuda.current_stream(device).wait_stream(self._stream(device))
        packed = self._work[:rows]
        g = self._grad[:rows]
        w = packed[:, :self.width]
        m = packed[:, self.width:2 * self.width]
        v = packed[:, 2 * self.width:]
        if not bool(torch.isfinite(g).all()):
            raise FloatingPointError("Non-finite lazy bank gradient")
        step = torch.tensor(float(self.time))
        adamw([w], [g], [m], [v], [], [step], foreach=False, fused=False, capturable=False,
              differentiable=False, amsgrad=False, beta1=self.betas[0], beta2=self.betas[1],
              lr=float(lr), weight_decay=float(weight_decay), eps=self.eps, maximize=False)
        del g
        self._grad = None
        if self.cache_rows > 0 and device.type == "cuda":
            self._update_cache(ids, packed, self.time + 1)
        else:
            self._write_packed(ids, packed, torch.full((len(ids),), self.time + 1, dtype=torch.int64))
        del packed, w, m, v
        self.history.append(lr, weight_decay)
        self.discard_working_set()
        self._update_last_stats(0)
        self._roll_stats()

    def _update_cache(self, ids, packed, clock):
        """New cache = this step's updated rows plus the most recent older rows."""
        keep_ids = keep_clock = keep_rows = None
        if self.cache_ids is not None and len(self.cache_ids):
            old_ids, old_clock = self.cache_ids, self.cache_clock
            outside = self.slot.index_select(0, old_ids) < 0
            candidates = outside.nonzero().flatten()
            budget = max(self.cache_rows - len(ids), 0)
            order = torch.argsort(old_clock[candidates], descending=True, stable=True)
            retain, evict = candidates[order[:budget]], candidates[order[budget:]]
            self.cache_pos.index_fill_(0, old_ids, -1)
            if len(evict):
                gpu_evict = evict.to(packed.device, non_blocking=True)
                self._write_packed(old_ids[evict], self.cache_packed.index_select(0, gpu_evict),
                                   old_clock[evict], asynchronous=True)
                self._step_stats["evicted_rows"] += len(evict)
            if len(retain):
                keep_ids, keep_clock = old_ids[retain], old_clock[retain]
                keep_rows = self.cache_packed.index_select(0, retain.to(packed.device, non_blocking=True))
        clocks = torch.full((len(ids),), int(clock), dtype=torch.int64)
        if keep_ids is None:
            # ``packed`` views the step buffer; keep only its rows when the
            # unused capacity would otherwise stay resident with the cache.
            if packed.untyped_storage().nbytes() > packed.numel() * packed.element_size() * 9 // 8:
                packed = packed.clone()
            self.cache_ids, self.cache_clock, self.cache_packed = ids, clocks, packed
        else:
            self.cache_ids = torch.cat((ids, keep_ids))
            self.cache_clock = torch.cat((clocks, keep_clock))
            self.cache_packed = torch.cat((packed, keep_rows))
        self.cache_pos.index_copy_(0, self.cache_ids, torch.arange(len(self.cache_ids)))

    @torch.no_grad()
    def materialize(self, device=None, chunk_rows=16384):
        """Bring every stale row current; canonical tensors are then exact."""
        self.flush_cache()
        self._check_storage()
        behind = self.clock < self.time
        fixed = behind & ~self.nonzero
        if bool(fixed.any()):
            self.clock.masked_fill_(fixed, self.time)
        stale = (behind & self.nonzero).nonzero().flatten()
        if not len(stale):
            return 0
        if self.betas is None:
            raise RuntimeError("Lazy CPU bank has no optimizer attached")
        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        device = torch.device(device)
        for start in range(0, len(stale), chunk_rows):
            ids = stale[start:start + chunk_rows]
            w, m, v, packed, event = self._load_rows(ids, device)
            if event is not None:
                torch.cuda.current_stream(device).wait_event(event)
            self._write_rows(ids, w, m, v, self.time)
        self._step_stats["materialized_rows"] += len(stale)
        return len(stale)

    # -- canonical state -----------------------------------------------------
    def site_states(self):
        self.materialize()
        # Views of the live moments, like torch AdamW's own state_dict references;
        # no bank-sized copies at checkpoint time.
        return [(self.exp_avg[:, start:stop].view(self.rows, *shape),
                 self.exp_avg_sq[:, start:stop].view(self.rows, *shape))
                for start, stop, shape in self.layout]

    def load_site_states(self, step, states):
        self.discard_working_set()
        self._drain()
        if self.cache_ids is not None:
            self.cache_pos.index_fill_(0, self.cache_ids, -1)
        self.cache_ids = self.cache_clock = self.cache_packed = None
        for (start, stop, shape), (exp_avg, exp_avg_sq) in zip(self.layout, states):
            self.exp_avg[:, start:stop].copy_(exp_avg.reshape(self.rows, stop - start))
            self.exp_avg_sq[:, start:stop].copy_(exp_avg_sq.reshape(self.rows, stop - start))
        self.clock.fill_(int(step))
        self.nonzero = (self.weight.ne(0).any(dim=1) | self.exp_avg.ne(0).any(dim=1)
                        | self.exp_avg_sq.ne(0).any(dim=1))
        self.history.reset(int(step))
        self._mark_own_write()


class LazyBankAdamW(torch.optim.AdamW):
    """Ordinary AdamW for dense groups; the ``bank`` group is a LazyCpuBank.

    Bank parameters never carry ``.grad``; their gradient lives in the step's
    working-set leaves, returned by ``gradient_tensors()`` for global clipping.
    ``state_dict()`` is the canonical dense AdamW format, so dense and lazy
    checkpoints are interchangeable.
    """
    def __init__(self, groups, **kwargs):
        super().__init__(groups, **kwargs)
        banks = [group for group in self.param_groups if group.get("name") == "bank"]
        if len(banks) != 1:
            raise ValueError("lazy_exact requires exactly one bank group")
        group = banks[0]
        owners = {getattr(p, "_lexa_lazy_bank", None) for p in group["params"]}
        if len(owners) != 1 or None in owners:
            raise ValueError("lazy_exact bank group must be the model's lazy CPU bank")
        self.bank = owners.pop()
        if [id(p) for p in group["params"]] != [id(p) for p in self.bank.parameters]:
            raise ValueError("lazy_exact bank group must list the bank sites in order")
        if any(group.get(key, False) for key in ("amsgrad", "maximize", "capturable", "differentiable")):
            raise ValueError("Unsupported lazy_exact AdamW mode")
        if group.get("fused") or group.get("foreach"):
            group["fused"] = False
            group["foreach"] = False
        self.bank.configure(group["betas"], group["eps"])
        self.last_bank_support = {}

    @property
    def bank_group(self):
        # load_state_dict replaces the group dicts; never cache one.
        return next(group for group in self.param_groups if group.get("name") == "bank")

    def gradient_tensors(self):
        return self.bank.gradient_tensors()

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        self.bank.discard_working_set()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("lazy_exact AdamW does not support closures")
        group = self.bank_group
        self.bank.configure(group["betas"], group["eps"])
        if any(p.grad is not None for p in group["params"]):
            raise RuntimeError("Lazy bank parameters received a dense gradient")
        for key in ("lr", "weight_decay"):
            if not math.isfinite(float(group[key])):
                raise ValueError("lazy_exact requires finite AdamW hyperparameters")
        super().step()
        stats = dict(self.bank._step_stats)
        self.bank.apply_update(group["lr"], group["weight_decay"])
        self.last_bank_support = dict(
            implementation="lazy_exact_dense_adamw", bank_optimizer_clock=self.bank.time,
            bank_working_rows=stats["working_rows"], bank_total_rows=self.bank.rows,
            bank_active_fraction=stats["working_rows"] / self.bank.rows,
            bank_replayed_row_updates=stats["replayed_row_updates"],
            bank_max_gap=stats["max_gap"], bank_h2d_bytes=stats["h2d_bytes"],
            bank_d2h_bytes=self.bank.last_stats.get("d2h_bytes", 0),
            bank_cache_hit_rows=stats["cache_hit_rows"],
            bank_cache_rows=0 if self.bank.cache_ids is None else len(self.bank.cache_ids),
            bank_evicted_rows=self.bank.last_stats.get("evicted_rows", 0),
            bank_gather_seconds=stats["gather_seconds"],
            bank_writeback_seconds=self.bank.last_stats.get("writeback_seconds", 0.),
            bank_drain_seconds=self.bank.last_stats.get("drain_seconds", 0.))

    def state_dict(self):
        bank_params = self.bank.parameters
        if self.bank.time > 0:
            for parameter, (exp_avg, exp_avg_sq) in zip(bank_params, self.bank.site_states()):
                self.state[parameter] = {"step": torch.tensor(float(self.bank.time)),
                                         "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq}
        try:
            return super().state_dict()
        finally:
            for parameter in bank_params:
                self.state.pop(parameter, None)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        states = [self.state.pop(p, None) for p in self.bank.parameters]
        if all(state is None for state in states):
            self.bank.load_site_states(0, [(torch.zeros_like(p), torch.zeros_like(p))
                                           for p in self.bank.parameters])
            return
        if any(state is None for state in states):
            raise ValueError("lazy_exact requires optimizer state for every bank site or none")
        steps = {float(state["step"]) for state in states}
        if len(steps) != 1:
            raise ValueError("lazy_exact requires one shared optimizer clock across bank sites")
        self.bank.load_site_states(int(steps.pop()),
                                   [(state["exp_avg"], state["exp_avg_sq"]) for state in states])


# ---------------------------------------------------------------------------
# CPU lexical storage: every site's core behind one lazy bank.

CACHE_ROWS = 32768  # GPU hot-row cache of the lazy bank


def bind_cpu_bank(model, planned=False):
    """Bind once after construction, before optimizer creation."""
    layers = [model.backbone.get_submodule(name) for name in model.sites]
    cores = [layer.core for layer in layers]
    if not all(core.requires_grad for core in cores):
        raise ValueError("lexical_storage=cpu requires trainable lexical cores")
    if planned:
        from .planned_lazy_bank import PlannedLazyCpuBank as bank_type
    else:
        bank_type = LazyCpuBank
    model.cpu_bank = bank_type(cores, replay_backend="auto", cache_rows=CACHE_ROWS)
    for index, layer in enumerate(layers):
        layer.offload_site = index


def _site_layers(model):
    """``model.sites`` resolved to modules, cached on the model and rebuilt if the site list changes."""
    sites = tuple(model.sites)
    cached = model.__dict__.get("_offload_site_layers")
    if cached is None or cached[0] != sites:
        cached = (sites, tuple(model.backbone.get_submodule(name) for name in sites))
        model.__dict__["_offload_site_layers"] = cached
    return cached[1]


def prepare_cpu_bank(model, routes, cpu_routes=None):
    """Prefetch this forward's bank packet and attach it to every site.

    Called once per forward (per decode token in generation): site modules are resolved once and
    cached, and ``offload_packet`` (a plain attribute) is written to each instance dict directly.
    """
    packet = model.cpu_bank.prefetch(routes if cpu_routes is None else cpu_routes, device=routes.device)
    for layer in _site_layers(model):
        layer.__dict__["offload_packet"] = packet
    return packet
