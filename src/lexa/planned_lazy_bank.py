"""Lazy CPU bank whose step working set is planned ahead of the forwards (``lazy_bank_prefetch: planned``).

``LazyCpuBank.prefetch`` runs inside every microbatch's forward: the GPU routes come back to the host
(``route_ids(return_cpu=True)``), then the rows the microbatch adds are gathered from the CPU masters,
copied to the GPU and replayed, all before the forward's first kernel. The GPU waits for that host work
on every microbatch.

Here the training loop calls ``model.plan_microbatches(chunks, upcoming)`` right after ``zero_grad``,
with this step's microbatch records and (optionally) the next step's:

  - routes are computed on the host from the records (``model.route_ids`` on host tensors: the router
    the forward runs on the GPU);
  - the step's working set is laid out at once, microbatch by microbatch exactly as successive
    ``prefetch`` calls would lay it out: the rows each microbatch adds, in the same order (GPU-cache
    hits, then misses) at the same working-set positions;
  - one background thread then fills the working set microbatch by microbatch on the side stream:
    GPU-cache hits and rows already staged on the GPU by the previous step's lookahead are copied and
    replayed (GPU work only), remaining misses are gathered from the CPU masters, copied and replayed,
    so microbatch k+1's rows are prepared while the GPU computes microbatch k;
  - lookahead: then the same thread routes the next step's microbatches and stages, on the GPU, the
    rows that step will need that are neither in this step's working set nor in the GPU cache, read
    from the CPU masters while this step computes. The cache keeps the next step's rows when it evicts.

``prefetch`` for microbatch k then only waits until microbatch k's copies are enqueued and returns its
packet; the forward does not bring routes back to the host. The GPU router still runs and its routes
are compared with the planned ones on the device (``torch._assert_async``, no host sync).

Values are those of ``LazyCpuBank``. A staged row is not in the step's working set nor in the cache,
so neither its master values nor its clock change before the next step reads it; it is replayed from
its own clock by the same per-row kernel. Positions, gradient accumulation and ``apply_update`` are
the base's. Only where rows are copied from, and when, differs (and which non-working rows the cache
retains, which never changes a value).
"""
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import weakref

import torch
from torch.autograd.function import once_differentiable

from .lazy_bank import LazyCpuBank, LazyPacket, replay_


class _WorkingSites(torch.autograd.Function):
    """Every site's columns of the step working set, aliasing the step buffer, from one node.

    The outputs share the buffer's storage but are not autograd views of it: the background gather
    keeps writing later microbatches' rows into the same buffer, and autograd forbids using the
    outputs of a multi-output view function once their base changed in place. Rows a microbatch
    reads are complete before its forward (``prefetch`` waits for them) and unchanged until
    ``apply_update``.
    """
    @staticmethod
    def forward(ctx, anchor, bank, generation, rows):
        ctx.set_materialize_grads(False)
        ctx.bank, ctx.generation, ctx.rows = bank, generation, rows
        work = bank._work
        storage = work.untyped_storage()
        outputs = []
        for start, stop, shape in bank.layout:
            view = work[:rows, start:stop].view(rows, *shape)
            outputs.append(work.new_empty(0).set_(storage, view.storage_offset(), view.size(), view.stride()))
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        for site, gradient in enumerate(gradients):
            if gradient is not None:
                ctx.bank._accumulate(ctx.generation, ctx.rows, site, gradient)
        return None, None, None, None


def _keys(chunks):
    """Identity of a step's microbatch records (the loops pass the same record objects)."""
    return tuple(tuple(id(record) for record in chunk) for chunk in chunks)


class _Plan:
    def __init__(self, cpu_routes, compact, id_counts, device):
        self.cpu_routes = cpu_routes      # per microbatch, int64 CPU
        self.compact = compact            # per microbatch, pinned int64 working-set positions
        self.id_counts = id_counts
        self.device = device
        self.ready = [threading.Event() for _ in cpu_routes]
        self.events = [None] * len(cpu_routes)
        self.error = None
        self.future = None
        self.next = 0


class _Lookahead:
    def __init__(self, keys):
        self.keys = keys
        self.routes = None       # next step's host routes, per microbatch
        self.ids = None          # their sorted unique row ids (sentinel included), per microbatch
        self.needed = None       # sorted unique row ids the next step routes to
        self.staged_ids = None   # rows staged on the GPU (CPU int64)
        self.staging = None      # [n, 3 * width] on the GPU, w|m|v at the rows' own clocks
        self.clocks = None       # [n] CPU int64
        self.event = None        # recorded on the staging stream after the copy
        self.future = None


class PlannedLazyCpuBank(LazyCpuBank):
    """See the module docstring."""
    def __init__(self, parameters, **kwargs):
        super().__init__(parameters, **kwargs)
        self._plan = None
        self._lookahead = None
        self._planner = None
        self._d2h_stream = None
        self._staging_stream = None
        self._staged_pos = torch.full((self.rows,), -1, dtype=torch.int64)

    @property
    def planned(self):
        return self._plan is not None

    # -- planning ------------------------------------------------------------
    def plan(self, chunks, route_fn, device, upcoming=None):
        """Lay out this step's working set for ``chunks`` (microbatch record lists), in order.

        ``route_fn(records)`` returns one microbatch's host routes. ``upcoming``: the next step's
        microbatches, to stage while this step computes (None: no lookahead).
        """
        if self._plan is not None or self.step_rows:
            raise RuntimeError("Planned lazy bank: plan() needs an empty working set (call after zero_grad)")
        if self.betas is None and self.time > 0:
            raise RuntimeError("Lazy CPU bank has no optimizer attached")
        if not torch.is_grad_enabled():
            raise RuntimeError("Planned lazy bank plans training steps only")
        device = torch.device(device)
        if device.type != "cuda":
            raise RuntimeError("Planned lazy bank requires a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        look = self._take_lookahead()
        keys = _keys(chunks)
        if look is not None and look.keys == keys:
            routes, unique_ids = look.routes, look.ids  # routed, checked and deduplicated ahead
        else:
            routes = [route_fn(chunk).detach().to(dtype=torch.long) for chunk in chunks]
            unique_ids = [self._unique_ids(r) for r in routes]
        if any(r.device.type != "cpu" for r in routes):
            raise ValueError("Planned routes must be host tensors")
        if self._pending is None:
            self._check_storage()
        elif tuple(p.data_ptr() for p in self.parameters) != self._pointers:
            raise RuntimeError("CPU bank storage was moved/replaced; rebuild it before use")
        # Otherwise the previous step's evicted rows are still being written back. Planning reads no
        # master; a gather waits only for a row still being written (_load_rows), and apply_update
        # completes the storage check after the gather.
        staged = look is not None and look.staged_ids is not None and len(look.staged_ids) > 0
        if staged:
            self._staged_pos.index_copy_(0, look.staged_ids, torch.arange(len(look.staged_ids)))
        regions, id_counts, total = [], [], 0
        for ids in unique_ids:
            id_counts.append(len(ids))
            missing = ids[self.slot.index_select(0, ids) < 0]
            start = total
            hit_ids, hit_positions, miss_ids = missing[:0], None, missing
            if len(missing):
                if self.cache_ids is not None:
                    position = self.cache_pos.index_select(0, missing)
                    hit = position >= 0
                    if bool(hit.any()):
                        hit_ids, hit_positions, miss_ids = missing[hit], position[hit], missing[~hit]
                ordered = torch.cat((hit_ids, miss_ids))
                # Same slot assignment as successive _append_rows calls.
                self.slot.index_copy_(0, ordered, torch.arange(start, start + len(ordered), dtype=torch.long))
                total += len(ordered)
                self._appends += 1
                self._step_stats["new_rows"] += len(ordered)
                self._step_stats["segments"] = self._appends
            else:
                ordered = missing
            stage_pos = self._staged_pos.index_select(0, miss_ids) if staged else None
            regions.append((start, ordered, hit_ids, hit_positions, miss_ids, stage_pos))
        # The working set is empty here (step_rows == 0), so _reserve allocates without copying.
        self._reserve(total, device)
        self.step_rows = total
        for start, ordered, *_ in regions:
            self._work_ids[start:start + len(ordered)] = ordered
        compact = [self.slot[r].pin_memory() for r in routes]
        plan = self._plan = _Plan(routes, compact, id_counts, device)
        # Per microbatch: (hit rows, staged rows, remaining misses); the copies are the thread's.
        fills = []
        for start, ordered, hit_ids, hit_positions, miss_ids, stage_pos in regions:
            first = start + len(hit_ids)
            hits = (start, hit_positions) if len(hit_ids) else None
            if stage_pos is None or not bool((stage_pos >= 0).any()):
                fills.append((hits, None, (first, miss_ids)))
                continue
            on = stage_pos >= 0
            where, rest = on.nonzero().flatten(), (~on).nonzero().flatten()
            fills.append((hits, (first + where, stage_pos[on], look.staging, look.clocks[stage_pos[on]], look.event),
                          (first + rest, miss_ids[rest])))
        if staged:
            self._staged_pos.index_fill_(0, look.staged_ids, -1)
        del look  # the fills keep the staging buffer until the thread has enqueued its copies
        # Cache tensors were last written on the compute stream (apply_update / _update_cache); every
        # copy the thread enqueues on the side stream comes after this wait.
        self._stream(device).wait_stream(torch.cuda.current_stream(device))
        if self._planner is None:
            self._planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lexa-planned-gather")
        plan.future = self._planner.submit(self._fill_regions, plan, fills)
        if upcoming is not None:
            ahead = self._lookahead = _Lookahead(_keys(upcoming))
            ahead.future = self._planner.submit(self._prepare_lookahead, ahead, upcoming, route_fn, device)

    def _replay_packed(self, rows, clocks):
        return replay_(rows[:, :self.width], rows[:, self.width:2 * self.width], rows[:, 2 * self.width:],
                       clocks, self.time, self.history, self.betas, self.eps, self.replay_backend)

    def _unique_ids(self, routes):
        """A microbatch's sorted routed rows, sentinel row 0 included (as ``prefetch``), bounds checked."""
        if routes.numel():
            low, high = torch.aminmax(routes)
            if int(low) < 0 or int(high) >= self.rows:
                raise ValueError("Offload routes outside lexical bank")
        return torch.unique(torch.cat((torch.zeros(1, dtype=torch.long), routes.flatten())), sorted=True)

    def _fill_regions(self, plan, fills):
        """Background, microbatch by microbatch: copy and replay the GPU-cache hits and the staged rows,
        then gather, copy and replay the remaining misses; then mark the microbatch ready."""
        k = 0
        try:
            torch.cuda.set_device(plan.device)
            stream = self._stream(plan.device)
            device = plan.device
            for k, (hits, staged, (destination, miss_ids)) in enumerate(fills):
                with torch.cuda.stream(stream):
                    if hits is not None:
                        start, positions = hits
                        rows = self._work[start:start + len(positions)]
                        torch.index_select(self.cache_packed, 0, positions.to(device, non_blocking=True), out=rows)
                        self._step_stats["cache_hit_rows"] += len(positions)
                        self._step_stats["replayed_row_updates"] += self._replay_packed(
                            rows, self.cache_clock.index_select(0, positions))
                    if staged is not None:
                        where, positions, staging, clocks, ready = staged
                        stream.wait_event(ready)  # the staging copy ran on the staging stream
                        staging.record_stream(stream)
                        rows = staging.index_select(0, positions.to(device, non_blocking=True))
                        self._step_stats["replayed_row_updates"] += self._replay_packed(rows, clocks)
                        self._work.index_copy_(0, where.to(device, non_blocking=True), rows)
                        self._step_stats["staged_rows"] = self._step_stats.get("staged_rows", 0) + len(where)
                if len(miss_ids):
                    if isinstance(destination, int):
                        self._load_rows(miss_ids, plan.device, out=self._work[destination:destination + len(miss_ids)])
                    else:
                        packed = self._load_rows(miss_ids, plan.device)[3]
                        with torch.cuda.stream(stream):
                            self._work.index_copy_(0, destination.to(plan.device, non_blocking=True), packed)
                event = torch.cuda.Event()
                event.record(stream)
                plan.events[k] = event
                plan.ready[k].set()
        except BaseException as error:  # surfaced to the consumer, never swallowed
            plan.error = error
            for ready in plan.ready[k:]:
                ready.set()
            raise

    def _prepare_lookahead(self, ahead, upcoming, route_fn, device):
        """Background, after this step's gather: route the next step and stage its absent rows on the GPU."""
        torch.cuda.set_device(device)
        ahead.routes = [route_fn(chunk).detach().to(dtype=torch.long) for chunk in upcoming]
        ahead.ids = [self._unique_ids(r) for r in ahead.routes]
        ahead.needed = torch.unique(torch.cat(ahead.ids), sorted=True)
        absent = (self.slot.index_select(0, ahead.needed) < 0) & (self.cache_pos.index_select(0, ahead.needed) < 0)
        ids = ahead.needed[absent]
        if not len(ids):
            return
        if self._pending is not None and bool(self._pending_mask.index_select(0, ids).any()):
            self._drain()
        host = self._pool.get("lookahead", len(ids), 3 * self.width)
        torch.index_select(self.weight, 0, ids, out=host[:, :self.width])
        torch.index_select(self.exp_avg, 0, ids, out=host[:, self.width:2 * self.width])
        torch.index_select(self.exp_avg_sq, 0, ids, out=host[:, 2 * self.width:])
        clocks = self.clock.index_select(0, ids)
        # Its own stream: the compute stream waits for the side stream at apply_update, and must not
        # wait for this copy, which only the next step reads (after ``event``).
        if self._staging_stream is None:
            self._staging_stream = torch.cuda.Stream(device=device)
        stream = self._staging_stream
        with torch.cuda.stream(stream):
            staging = host.to(device, non_blocking=True)
            self._pool.record("lookahead", stream)
        event = torch.cuda.Event()
        event.record(stream)
        self._step_stats["h2d_bytes"] += host.numel() * host.element_size()
        ahead.staged_ids, ahead.staging, ahead.clocks, ahead.event = ids, staging, clocks, event

    def _take_lookahead(self):
        ahead, self._lookahead = self._lookahead, None
        if ahead is not None:
            ahead.future.result()
        return ahead

    def _drop_lookahead(self):
        ahead, self._lookahead = self._lookahead, None
        if ahead is not None:
            try:
                ahead.future.result()
            except BaseException:
                pass  # staging is only a copy; dropping it loses nothing

    def _finish_plan(self):
        plan, self._plan = self._plan, None
        if plan is not None and plan.future is not None:
            plan.future.result()
        return plan

    # -- forward -------------------------------------------------------------
    def prefetch(self, routes, *, device=None):
        plan = self._plan
        if plan is None:
            return super().prefetch(routes, device=device)
        if not torch.is_grad_enabled():
            # A no-grad reader flushes the GPU cache into the masters the background gather reads.
            raise RuntimeError("Planned lazy bank: no-grad forward inside a planned training step")
        k = plan.next
        if k >= len(plan.cpu_routes):
            raise RuntimeError("Planned lazy bank: more training forwards than planned microbatches")
        expected = plan.cpu_routes[k]
        if tuple(routes.shape) != tuple(expected.shape):
            raise RuntimeError("Planned lazy bank: microbatch routes differ in shape from the plan")
        plan.ready[k].wait()
        if plan.error is not None:
            raise RuntimeError("Planned lazy bank: background gather failed") from plan.error
        plan.next = k + 1
        stream = torch.cuda.current_stream(plan.device)
        stream.wait_event(plan.events[k])
        compact = plan.compact[k].to(plan.device, non_blocking=True)
        if routes.device.type == "cpu":
            if not torch.equal(routes.to(torch.long), expected):
                raise RuntimeError("Planned lazy bank: microbatch routes differ from the plan")
        else:
            planned = expected.pin_memory().to(routes.device, non_blocking=True)
            torch._assert_async(routes.eq(planned).all(),
                                "Planned lazy bank: microbatch routes differ from the plan")
        rows = self.step_rows
        tables = _WorkingSites.apply(self._anchor, self, self._generation, rows)
        packet = LazyPacket(tables, compact, self._work[:rows, :self.width], None)
        self._packets.append(weakref.ref(packet))
        self._step_stats["working_rows"] = rows
        self._update_last_stats(plan.id_counts[k])
        return packet

    # -- optimizer side ------------------------------------------------------
    def apply_update(self, lr, weight_decay):
        plan = self._finish_plan()
        if plan is not None and plan.next != len(plan.cpu_routes):
            raise RuntimeError("Planned lazy bank: optimizer step before every planned microbatch ran")
        if self._lookahead is not None:
            # The lookahead reads slot/cache positions; finish it before apply_update changes them.
            self._lookahead.future.result()
        if plan is not None:
            self._check_storage()  # deferred from plan(): drains the write-back, then checks versions
        return super().apply_update(lr, weight_decay)

    def _update_cache(self, ids, packed, clock):
        """The base's cache contents, kept in one fixed slot buffer updated in place.

        Membership is the base's (with the lookahead's protection): this step's rows, then older rows
        the next step routes to (kept even beyond the budget; they would otherwise be written back now
        and gathered again next step), then the most recent older rows up to ``cache_rows``. The base
        rebuilds the cache every step (``index_select`` of the retained rows and a ``cat`` of the whole
        cache); here only evicted slots are read out and only this step's rows are written, into their
        own slots or freed ones. ``cache_ids[slot]`` is the row in a slot, -1 when empty;
        ``cache_pos[row]`` its slot. Which rows stay cached, and where, never changes a value.
        """
        device = packed.device
        n = len(ids)
        if self.cache_ids is None:
            capacity = max(self.cache_rows, n)
            self.cache_packed = torch.empty((capacity, 3 * self.width), dtype=torch.float32, device=device)
            self.cache_ids = torch.full((capacity,), -1, dtype=torch.int64)
            self.cache_clock = torch.zeros(capacity, dtype=torch.int64)
        occupied = (self.cache_ids >= 0).nonzero().flatten()
        candidates = occupied[self.slot.index_select(0, self.cache_ids[occupied]) < 0]  # not this step's
        protected = torch.zeros(len(candidates), dtype=torch.bool)
        ahead = self._lookahead
        if ahead is not None and ahead.needed is not None and len(candidates):
            needed = torch.zeros(self.rows, dtype=torch.bool)
            needed[ahead.needed] = True
            protected = needed.index_select(0, self.cache_ids[candidates])
        position = self.cache_pos.index_select(0, ids)
        new = position < 0
        target = max(self.cache_rows, n + int(protected.sum()))
        excess = max(0, len(occupied) + int(new.sum()) - target)
        if excess:
            # Evict unprotected rows first, oldest clock first: the base retains protected rows, then
            # the most recent ones.
            order = torch.argsort(self.cache_clock[candidates], stable=True)
            order = order[torch.argsort(protected[order].to(torch.int8), stable=True)]
            evict = candidates[order[:excess]]
            evict_ids = self.cache_ids[evict]
            self._write_packed(evict_ids, self.cache_packed.index_select(0, evict.to(device, non_blocking=True)),
                               self.cache_clock[evict], asynchronous=True)
            self.cache_pos.index_fill_(0, evict_ids, -1)
            self.cache_ids.index_fill_(0, evict, -1)
            self._step_stats["evicted_rows"] += len(evict)
        free = (self.cache_ids < 0).nonzero().flatten()
        missing = int(new.sum()) - len(free)
        if missing > 0:
            # Grow the buffer (only while the working set outgrows it), keeping every slot in place.
            old = self.cache_packed.shape[0]
            capacity = max(old + missing, (5 * old) // 4)
            grown = torch.empty((capacity, 3 * self.width), dtype=torch.float32, device=device)
            grown[:old].copy_(self.cache_packed)
            self.cache_packed = grown
            self.cache_ids = torch.cat((self.cache_ids, torch.full((capacity - old,), -1, dtype=torch.int64)))
            self.cache_clock = torch.cat((self.cache_clock, torch.zeros(capacity - old, dtype=torch.int64)))
            free = (self.cache_ids < 0).nonzero().flatten()
        slots = free[:int(new.sum())]
        position[new] = slots
        self.cache_ids.index_copy_(0, slots, ids[new])
        self.cache_pos.index_copy_(0, ids[new], slots)
        self.cache_packed.index_copy_(0, position.to(device, non_blocking=True), packed)
        self.cache_clock.index_fill_(0, position, int(clock))

    def _write_packed(self, ids, packed, clocks, asynchronous=False):
        """``LazyCpuBank._write_packed``, with the asynchronous device-to-host copy on its own stream.

        The base copies evicted cache rows to the host on the compute stream, ahead of the next
        step's forward. Here a dedicated stream waits for the compute stream (the rows were just
        selected there) and copies them while the next step computes; the write-back thread waits
        for that copy as before.
        """
        if not (asynchronous and packed.device.type == "cuda"):
            return super()._write_packed(ids, packed, clocks, asynchronous)
        started = time.perf_counter()
        self._drain()
        host = self._pool.get("writeback_async", len(ids), 3 * self.width)
        if self._d2h_stream is None:
            self._d2h_stream = torch.cuda.Stream(device=packed.device)
        stream = self._d2h_stream
        stream.wait_stream(torch.cuda.current_stream(packed.device))
        with torch.cuda.stream(stream):
            host.copy_(packed, non_blocking=True)
        packed.record_stream(stream)
        event = torch.cuda.Event()
        event.record(stream)
        self._step_stats["d2h_bytes"] += host.numel() * host.element_size()
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lexa-lazy-wb")

        def work(event=event, ids=ids, host=host, clocks=clocks):
            event.synchronize()
            self._copy_to_masters(ids, host, clocks)
        self._pending_mask.index_fill_(0, ids, True)
        self._pending = (self._writer.submit(work), ids)
        self._step_stats["writeback_seconds"] += time.perf_counter() - started

    def discard_working_set(self):
        # The lookahead survives: zero_grad discards the finished step right before the next plan().
        plan, self._plan = self._plan, None
        if plan is not None and plan.future is not None:
            try:
                plan.future.result()
            except BaseException:
                pass  # the step is being discarded; the error was already raised to its consumer
        return super().discard_working_set()

    # -- canonical state -----------------------------------------------------
    def _clear_cache(self):
        """Forget the slot cache (empty slots hold -1, which the base's bookkeeping does not expect)."""
        if self.cache_ids is not None:
            valid = self.cache_ids[self.cache_ids >= 0]
            self.cache_pos.index_fill_(0, valid, -1)
        self.cache_ids = self.cache_clock = self.cache_packed = None

    def flush_cache(self, chunk_rows=16384):
        """Write every cached row (with its own clock) back and empty the cache, in chunks."""
        self._drop_lookahead()  # materialization rewrites stale masters; restage from them next step
        if self.cache_ids is not None:
            slots = (self.cache_ids >= 0).nonzero().flatten()
            ids, clocks, packed = self.cache_ids[slots], self.cache_clock[slots], self.cache_packed
            self._clear_cache()
            for start in range(0, len(slots), chunk_rows):
                part = slots[start:start + chunk_rows]
                self._write_packed(ids[start:start + chunk_rows],
                                   packed.index_select(0, part.to(packed.device, non_blocking=True)),
                                   clocks[start:start + chunk_rows])
        self._drain()

    def load_site_states(self, step, states):
        self._drop_lookahead()
        self._clear_cache()
        return super().load_site_states(step, states)


def record_routes(model, record):
    """One record's host routes, ``[length, width]`` int32, computed once and kept on the model.

    ``model.route_ids`` itself (token canonicalization, then exact or hashed addressing) on the
    record's own unpadded tokens on the CPU. Routes are causal within a sequence and padding never
    routes, so these are exactly the record's rows of any padded batch that contains it. The cache
    holds the record object, so its ``id`` stays unique while the entry exists.
    """
    from .data import record_input_ids
    cache = model.__dict__.setdefault("_planned_record_routes", {})
    entry = cache.get(id(record))
    if entry is not None and entry[0] is record:
        return entry[1]
    tokens = torch.tensor([record_input_ids(record)], dtype=torch.long)
    route_mask = torch.tensor([record["route_mask"]], dtype=torch.bool)
    routes, _ = model.route_ids(tokens, torch.ones_like(tokens), route_mask)
    rows = routes[0].to(torch.int32)
    cache[id(record)] = (record, rows)
    return rows


def planned_routes(model, records):
    """Host routes of one padded microbatch, as ``model.route_ids`` returns them on the GPU."""
    from .data import record_length
    rows = [record_routes(model, record) for record in records]
    routes = torch.zeros((len(records), max(record_length(r) for r in records), rows[0].shape[1]),
                         dtype=torch.long)
    for index, r in enumerate(rows):
        routes[index, :r.shape[0]] = r
    return routes


def prepare_routes(model, records):
    """Compute and keep every record's host routes now (setup), so steps only assemble them."""
    for record in records:
        record_routes(model, record)

