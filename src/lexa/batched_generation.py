"""Batched greedy decoding with the backbone KV cache.

* greedy and unconstrained, natural stop ids, the caller owns the length cap;
* routes see only tokens at or before their own position;
* the backbone KV cache is explicitly enabled, and nothing else is.

Padding is on the **left**, so every row's next position is the last column and
one ``cache_position`` covers the batch. Padding is out of attention, and out of
routing as well: ``route_ids`` marks a masked position with a negative id, which
resets the n-gram history, so no route spans the boundary into a prompt.

A larger batch changes GEMM shapes and therefore the last bits of the logits.
"""
from dataclasses import dataclass

import torch

from .layers import FP32_RANKS, FP32_STEP


@dataclass
class BatchedGeneration:
    """One continuation per prompt, in the order the prompts came in."""
    token_ids: list
    stopped: list
    steps: int


def _per_row(ids, rows, name):
    """One id set per row, from either a single set or one per row."""
    if isinstance(ids, (set, frozenset)):
        return [set(ids)]*rows
    values = [set(item) for item in ids]
    if len(values) != rows:
        raise ValueError(f"{name} must be one set, or one set per prompt")
    return values


def _column(values, dtype, device):
    return torch.tensor(values, dtype=dtype, device=device).unsqueeze(1)


def _positions(attention_mask):
    """RoPE positions that ignore left padding, as a padded batch requires."""
    return (attention_mask.cumsum(-1) - 1).clamp(min=0)


def _validate_model(model):
    if model.training or any(module.training for module in model.modules()):
        raise ValueError("KV inference requires model.eval()")
    if torch.is_grad_enabled():
        raise ValueError("KV inference requires torch.no_grad() or inference_mode()")
    if getattr(model.backbone, "is_gradient_checkpointing", False):
        raise ValueError("KV inference does not support gradient checkpointing")


def _routes_and_host(model, ids, attention, routing):
    """Routes and activity for every column of the window, plus the host copy a CPU lexical bank
    prefetches from (else None)."""
    cpu_routes = None
    if getattr(model, "cpu_bank", None) is not None:
        routes, active, cpu_routes = model.route_ids(ids, attention_mask=attention,
                                                     route_mask=routing, return_cpu=True)
    else:
        routes, active = model.route_ids(ids, attention_mask=attention, route_mask=routing)
    # Ablations (lexical / shared core off) act on what the sites read; the host copy only
    # feeds the CPU bank prefetch.
    routes, active = model.site_inputs(routes, active)
    return routes, active, cpu_routes


def _last_routes_and_host(model, ids, attention, routing):
    """``_routes_and_host`` of the window's last column, ``[:, -1:]`` of each of its results.

    A decode step installs only the new column. Its routes come from ``last_route_ids`` (that column's
    window alone) where the model supports it (exact addressing), else from the whole window.
    """
    column = model.last_route_ids(ids, attention, routing,
                                  return_cpu=getattr(model, "cpu_bank", None) is not None)
    if column is None:
        routes, active, cpu_routes = _routes_and_host(model, ids, attention, routing)
        return routes[:, -1:], active[:, -1:], None if cpu_routes is None else cpu_routes[:, -1:]
    return column[0], column[1], column[2] if len(column) == 3 else None


class _Sites:
    """Install routes on every adapter site, and restore what was there."""

    def __init__(self, model):
        self.layers = [model.backbone.get_submodule(name) for name in model.sites]
        self.router = model
        self.saved = []

    def __enter__(self):
        self.saved = [(layer.routes, layer.route_active, getattr(layer, "offload_packet", None))
                      for layer in self.layers]
        if FP32_RANKS:
            # Decode-step FP32 site entries: parameters cannot change during a generation, so they are
            # checked here once (see fused_site, "Decode-step FP32 sites").
            from .fused_site import check_fp32_entries
            check_fp32_entries(self.layers)
        return self

    def install(self, routes, active, cpu_routes=None):
        # Callers pass column slices of a window; laying them out once here saves every site
        # (fused_site inference path) from re-laying-out the same slice. Values are unchanged.
        routes, active = routes.contiguous(), active.contiguous()
        FP32_STEP[0] = None
        # Plain attributes (not parameters, buffers or modules): writing the instance dict skips
        # nn.Module.__setattr__'s registry checks, which dominate this loop over every site.
        for layer in self.layers:
            state = layer.__dict__
            state["routes"] = routes
            state["route_active"] = active
        packet = None
        # A CPU lexical bank is read through a per-forward packet of the routed rows,
        # as in ``model.forward``; without it a site would index the host-resident table
        # with device routes.
        if getattr(self.router, "cpu_bank", None) is not None:
            from .lazy_bank import prepare_cpu_bank
            packet = prepare_cpu_bank(self.router, routes, cpu_routes)
            # Decoding is single-stream and no-grad: wait for the packet once here, so every site's
            # lookup is a plain tuple read instead of a per-site stream check.
            if packet is not None and hasattr(packet, "wait_now"):
                packet.wait_now()
            # Same once-per-step row view for the packet's compact routes (read instead of ``routes``).
            if packet is not None and packet.routes is not None and packet.routes.is_contiguous():
                packet.routes_flat = (packet.routes, packet.routes.view(-1, packet.routes.shape[-1]))
        if FP32_RANKS:
            # The step record every decode-step FP32 site reads (fused_site.fp32_step).
            from .fused_site import fp32_step
            FP32_STEP[0] = fp32_step(routes, active, packet)

    def __exit__(self, *exception):
        FP32_STEP[0] = None
        for layer, (routes, active, packet) in zip(self.layers, self.saved):
            layer.routes, layer.route_active = routes, active
            if hasattr(layer, "offload_packet"):
                layer.offload_packet = packet
        return False


class _NoSites:
    """Baselines and the unadapted backbone route nothing; there is nothing to install."""

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return False


def batched_greedy_generate(model, prompts, route_masks, pad_id, stop_ids,
                            special_ids, limits, *, token_selector=None, token_observer=None):
    """Decode ``prompts`` together until each stops on its own or hits its cap.

    ``prompts`` and ``route_masks`` are unpadded python lists, one per sequence.
    ``limits`` is each sequence's own remaining budget, which differs per prompt
    because it is what is left of the context after that prompt.  ``stop_ids``
    is that sequence's own stop set -- records carry their own, so it may differ
    down the batch -- given either as one set for every row or as one set per
    row.  ``special_ids`` is the same, and is what a generated token is checked
    against for the route mask.
    """
    _validate_model(model)
    if not prompts or not len(prompts) == len(route_masks) == len(limits):
        raise ValueError("prompts, route masks and limits must line up and be nonempty")
    if any(len(prompt) != len(mask) for prompt, mask in zip(prompts, route_masks)):
        raise ValueError("each route mask must cover its own prompt")
    if any(not prompt for prompt in prompts):
        raise ValueError("every prompt must be nonempty")
    if any(limit < 1 for limit in limits):
        raise ValueError("every prompt must have budget to decode at least one token")

    device = next(model.parameters()).device
    rows, width = len(prompts), max(len(prompt) for prompt in prompts)
    ids = torch.full((rows, width), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros((rows, width), dtype=torch.long, device=device)
    routing = torch.zeros((rows, width), dtype=torch.bool, device=device)
    for row, (prompt, mask) in enumerate(zip(prompts, route_masks)):
        start = width - len(prompt)
        ids[row, start:] = torch.tensor(prompt, dtype=torch.long, device=device)
        attention[row, start:] = 1
        routing[row, start:] = torch.tensor(mask, dtype=torch.bool, device=device)

    lexical = model.config["method"] == "lexa"
    # An n-gram reaches back at most this far, so a window of this width carries
    # a complete history for its last column and never needs to be wider.
    order = model.vocabulary.max_order if lexical else 1
    stop = _per_row(stop_ids, rows, "stop_ids")
    special = _per_row(special_ids, rows, "special_ids")
    finished = [False]*rows
    generated = [[] for _ in prompts]
    stopped = [False]*rows
    if lexical:
        # Host mirror of ids/attention/routing, filled column by column alongside the device copies.
        # Decode-step routes are computed from it: the same ``route_ids`` integers (the exact
        # table lookup is device independent), from a window of ``order`` columns, without
        # launching the device route ops or copying device routes back for a CPU bank.
        # One int64 block [ids, attention, routing], so each step's new column is one host write; route
        # computation reads the routing mask through ``.bool()``, so its int64 storage changes nothing.
        host_block = torch.zeros((3, rows, width + max(limits)), dtype=torch.long)
        host_ids, host_attention, host_routing = host_block[0], host_block[1], host_block[2]
        host_ids.fill_(pad_id)
        for row, (prompt, mask) in enumerate(zip(prompts, route_masks)):
            start = width - len(prompt)
            host_ids[row, start:width] = torch.tensor(prompt, dtype=torch.long)
            host_attention[row, start:width] = 1
            host_routing[row, start:width] = torch.tensor(mask, dtype=torch.bool)
        host_columns = width

    past, steps = None, 0
    with (_Sites(model) if lexical else _NoSites()) as sites:
        for step in range(max(limits)):
            if step == 0:
                suffix = ids
                cache_position = torch.arange(width, device=device)
                position_ids = _positions(attention)
                window = slice(0, width)
            else:
                suffix = ids[:, -1:]
                cache_position = torch.tensor([ids.shape[1] - 1], device=device)
                position_ids = _positions(attention)[:, -1:]
                # A prompt shorter than the n-gram order would otherwise
                # make this start negative, which Python reads as an
                # offset from the end and silently drops the history.
                window = slice(max(0, ids.shape[1] - order), ids.shape[1])
            if lexical and step:
                # Decode: the same window, read from the host mirror (see above); only the new
                # column is needed by the sites, so only it is sent to the device.
                host_window = slice(max(0, host_columns - order), host_columns)
                routes, active, cpu_routes = _last_routes_and_host(
                    model, host_ids[:, host_window], host_attention[:, host_window], host_routing[:, host_window])
                sites.install(routes.to(device, non_blocking=True), active.to(device, non_blocking=True),
                              cpu_routes)
            elif lexical:
                routes, active, cpu_routes = _routes_and_host(
                    model, ids[:, window], attention[:, window], routing[:, window])
                width_now = suffix.shape[1]
                sites.install(routes[:, -width_now:], active[:, -width_now:],
                              None if cpu_routes is None else cpu_routes[:, -width_now:])
            # Only the last position is read, and the head is the vocabulary
            # wide, so asking for the whole prefill is gigabytes of logits that
            # are immediately discarded.
            output = model.backbone(
                input_ids=suffix, attention_mask=attention, position_ids=position_ids,
                cache_position=cache_position, past_key_values=past, use_cache=True,
                logits_to_keep=1)
            if output.past_key_values is None:
                raise RuntimeError("Backbone did not return KV state")
            past = output.past_key_values
            steps = step + 1

            # One host transfer per step; every decision below is then ordinary Python over few rows.
            logits = output.logits[:, -1]
            decoded = (logits.argmax(dim=-1) if token_selector is None else token_selector(logits)).tolist()
            if token_observer is not None:
                token_observer(step, decoded, tuple(finished))
            for row, value in enumerate(decoded):
                if finished[row]:
                    continue
                generated[row].append(value)
                if value in stop[row]:
                    stopped[row] = finished[row] = True
                elif len(generated[row]) >= limits[row]:
                    finished[row] = True
            if all(finished):
                break

            # A finished row keeps its lane but stops contributing: it is held at
            # the padding id, outside attention and outside routing, so what it
            # would have decoded cannot reach any other row or its own cache.
            appended = [pad_id if finished[row] else value
                        for row, value in enumerate(decoded)]
            routed = [not finished[row] and value not in special[row]
                      for row, value in enumerate(appended)]
            alive = [not done for done in finished]
            ids = torch.cat([ids, _column(appended, torch.long, device)], dim=1)
            attention = torch.cat([attention, _column(alive, torch.long, device)], dim=1)
            routing = torch.cat([routing, _column(routed, torch.bool, device)], dim=1)
            if lexical:
                host_block[:, :, host_columns] = torch.tensor((appended, alive, routed), dtype=torch.long)
                host_columns += 1
    return BatchedGeneration(generated, stopped, steps)
