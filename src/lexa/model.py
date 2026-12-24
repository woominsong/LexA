"""The LexA model: a frozen causal LM whose seven projections per layer carry LexA sites.

Every token is routed to the bank rows of its causal 1..3-grams (exact keys, or the
``engram_hash_v1`` hash), read in the canonical token view when a token map is given.
Routing ignores padding (a padded position resets the n-gram history) and otherwise
covers every token of a record.
"""
import hashlib

import torch
from torch import nn

from .layers import AdapterLinear

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class AdapterModel(nn.Module):
    def __init__(self, backbone, vocabulary, config):
        super().__init__()
        if not vocabulary.keys:
            raise ValueError("LexA needs a nonempty vocabulary")
        self.backbone, self.vocabulary, self.config = backbone, vocabulary, dict(config)
        self.lexical_storage = config["lexical_storage"]
        self._bind_token_map(backbone, vocabulary, config)
        from .hash_routing import addressing_config
        self.lexical_addressing = addressing_config(config, vocabulary)
        self.lexical_enabled = True
        self.shared_enabled = True
        backbone.requires_grad_(False)
        self.sites = []
        sites = [(name, module) for name, module in backbone.named_modules()
                 if name.rsplit(".", 1)[-1] in TARGETS and isinstance(module, nn.Linear)]
        for name, module in sites:
            parent_name, _, child = name.rpartition(".")
            parent = backbone.get_submodule(parent_name) if parent_name else backbone
            # One generator per site, seeded from the run seed and the site name.
            site_seed = config["seed"] + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
            adapted = AdapterLinear(module, config["rank"], len(vocabulary.keys), site_seed,
                                    dropout=float(config["lexa_dropout"]),
                                    train_core=config["train_lexical_core"],
                                    inner_activation=config["inner_activation"],
                                    compute_dtype=config["adapter_compute_dtype"],
                                    core_device="cpu" if self.lexical_storage == "cpu" else None)
            if config["adapter_lora_ops"] == "peft":
                from .peft_matched_site import install as install_peft_matched_site
                install_peft_matched_site(adapted, config["adapter_coords_kernel"])
            setattr(parent, child, adapted)
            self.sites.append(name)
        found = {n.rsplit(".", 1)[-1] for n in self.sites}
        if found != set(TARGETS):
            raise ValueError(f"Missing target modules: {set(TARGETS) - found}")
        if self.lexical_storage == "cpu":
            from .lazy_bank import bind_cpu_bank
            bind_cpu_bank(self, planned=config["lazy_bank_prefetch"] == "planned")
        self.implementation = {
            "method": "lexa", "sites": len(self.sites), "rank": config["rank"],
            "bank_rows": len(vocabulary.keys), "inner_activation": config["inner_activation"],
            "lexical_storage": self.lexical_storage, "train_lexical_core": config["train_lexical_core"],
            "adapter_compute_dtype": config["adapter_compute_dtype"]}
        if self.token_spec is not None:
            self.implementation["token_canonicalization"] = {
                "version": self.token_spec["version"], "map_sha256": self.token_map_record["map_sha256"]}
        if self.lexical_addressing is not None:
            self.implementation["lexical_addressing"] = dict(self.lexical_addressing)

    def optimizer_groups(self, config):
        """``bank`` (lexical cores, ``bank_lr``), ``shared_core`` and ``dense`` (A, B) at ``dense_lr``."""
        layers = [self.backbone.get_submodule(name) for name in self.sites]
        cores = [layer.core for layer in layers if layer.core.requires_grad]
        shared_cores = [layer.shared_core for layer in layers]
        bank_ids = {id(p) for p in cores + shared_cores}
        dense = [p for p in self.parameters() if p.requires_grad and id(p) not in bank_ids]
        return [{"params": params, "lr": lr, "base_lr": lr, "name": name, "weight_decay": 0.0}
                for name, params, lr in (
                    ("bank", cores, config["bank_lr"]),
                    ("shared_core", shared_cores, config["dense_lr"]),
                    ("dense", dense, config["dense_lr"])) if params]

    def train(self, mode=True):
        # The frozen backbone (and with it every site module) stays in eval mode;
        # only the adapter dropout follows the training mode.
        super().train(mode)
        self.backbone.eval()
        for name in self.sites:
            self.backbone.get_submodule(name).lexa_dropout.train(mode)
        return self

    def _bind_token_map(self, backbone, vocabulary, config):
        """Canonical-token routing map; None = raw-ID routing.

        The bank's keys must be in the map's canonical space; the config carries the map hash.
        """
        from . import token_canonical
        self.token_spec = token_canonical.spec_of(config)
        self.token_map, self.token_map_record = None, None
        if self.token_spec is None:
            return
        values, self.token_map_record = token_canonical.load_map(
            self.token_spec["map_path"], self.token_spec["map_sha256"], self.token_spec["version"])
        if len(values) < backbone.get_input_embeddings().weight.shape[0]:
            raise ValueError("token map does not cover every embedding row")
        self.token_map = torch.tensor(values, dtype=torch.long)
        # A hashed vocabulary's keys are row placeholders, not routing-space token IDs.
        if not vocabulary.hashed:
            tokens = torch.tensor(sorted({t for key in vocabulary.keys for t in key}), dtype=torch.long)
            if not torch.equal(self.token_map[tokens], tokens):
                raise ValueError("bank keys are not in the canonical routing space of the token map "
                                 "(a raw-ID bank needs no map; a canonical bank needs its own map)")

    def routing_tokens(self, tokens):
        """Routing view of raw token IDs (negatives = masked, kept); identity without a map."""
        if self.token_map is None:
            return tokens
        cache = self.__dict__.setdefault("_token_maps", {})
        key = str(tokens.device)
        if key not in cache:
            cache[key] = self.token_map.to(tokens.device)
        from .token_canonical import apply_map
        return apply_map(tokens, cache[key])

    def set_lexical_enabled(self, enabled):
        """Lexical-off ablation: the sites read zero routes, so only the shared core acts."""
        if not enabled and self.lexical_storage != "device":
            raise ValueError("the lexical-off ablation requires device-resident lexical storage")
        self.lexical_enabled = bool(enabled)

    def set_shared_enabled(self, enabled):
        """Shared-off ablation: no position receives the shared-core term."""
        self.shared_enabled = bool(enabled)

    def site_inputs(self, routes, mask):
        """The routes and shared-core activity the sites read (both unchanged unless ablated)."""
        if not self.lexical_enabled:
            routes = torch.zeros_like(routes)
        if not self.shared_enabled:
            mask = torch.zeros_like(mask)
        return routes, mask

    def _route_table(self, device):
        cache = self.__dict__.setdefault("_route_tables", {})
        key = str(device)
        if key not in cache:
            from .routes import GpuRouteTable
            cache[key] = GpuRouteTable(self.vocabulary, device)
        return cache[key]

    def route_ids(self, input_ids, attention_mask=None, route_mask=None, *, return_cpu=False):
        """Causal bank rows ``[batch, length, 3]`` (0 = no lookup) and the valid-position mask.

        ``route_mask`` is accepted for the batch format and not used: every token routes.
        """
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is not None:
            mask &= attention_mask.bool()
        tokens = torch.where(mask, input_ids.detach().long(), torch.full_like(input_ids, -1, dtype=torch.long))
        if self.vocabulary.hashed:
            from .hash_routing import tensor_hashed_routes
            routes = tensor_hashed_routes(self.vocabulary.hash_addressing(), self.routing_tokens(tokens))
        else:
            from .routes import batch_routes
            routes = batch_routes(self._route_table(input_ids.device), self.routing_tokens(tokens))
        if return_cpu:
            return routes, mask, routes.cpu()
        return routes, mask

    def last_route_ids(self, input_ids, attention_mask, route_mask=None, *, return_cpu=False):
        """``route_ids(...)`` of the last column only, as ``(routes[:, -1:], mask[:, -1:])``
        (plus ``cpu_routes[:, -1:]`` with ``return_cpu``), with ablations applied.

        For a decode step, whose sites read only the new column: the same table lookup on that
        column's window alone. None for hashed addressing; the caller then uses ``route_ids``.
        """
        if self.vocabulary.hashed:
            return None
        mask = attention_mask.bool()
        tokens = self.routing_tokens(torch.where(mask, input_ids.detach().long(),
                                                 torch.full_like(input_ids, -1, dtype=torch.long)))
        table = self._route_table(input_ids.device)
        order, length = table.max_order, tokens.shape[1]
        # padded_batch_windows of the last column: window[:, j] = the token j positions back, or -1.
        if length >= order:
            window = tokens[:, length - order:].flip(-1)
        else:
            window = torch.full((tokens.shape[0], order), -1, dtype=torch.long, device=tokens.device)
            window[:, :length] = tokens.flip(-1)
        available = torch.cumprod(window.ge(0).to(torch.long), dim=-1).bool()
        routes = table.routes_from_windows(window.unsqueeze(1), available.unsqueeze(1))
        routes, mask = self.site_inputs(routes, mask[:, -1:])
        if return_cpu:
            return routes, mask, routes.cpu()
        return routes, mask

    def forward(self, input_ids, attention_mask=None, route_mask=None, **kwargs):
        if kwargs.get("past_key_values") is not None or kwargs.pop("use_cache", False):
            raise ValueError("The training forward is full-context; use batched_generation for KV decoding")
        cpu_routes = None
        # A planned lazy bank already holds this microbatch's host routes: no device-to-host copy.
        if self.lexical_storage == "cpu" and not getattr(self.cpu_bank, "planned", False):
            routes, mask, cpu_routes = self.route_ids(input_ids, attention_mask, route_mask, return_cpu=True)
        else:
            routes, mask = self.route_ids(input_ids, attention_mask, route_mask)
        routes, active = self.site_inputs(routes, mask)
        if self.lexical_storage == "cpu":
            from .lazy_bank import prepare_cpu_bank
            prepare_cpu_bank(self, routes, cpu_routes)
        for name in self.sites:
            layer = self.backbone.get_submodule(name)
            layer.routes = routes
            layer.route_active = active
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs)

    def plan_microbatches(self, chunks, upcoming=None):
        """Training loops call this after ``zero_grad`` with the step's microbatch records, in order,
        and, when known, the next step's (``upcoming``).

        A planned lazy CPU bank lays out the step's working set, gathers it in the background and
        stages the next step's rows while this step computes; every other configuration does nothing.
        """
        bank = getattr(self, "cpu_bank", None)
        if not hasattr(bank, "plan") or not self.training:
            return
        from .planned_lazy_bank import planned_routes
        bank.plan(chunks, lambda records: planned_routes(self, records),
                  self.backbone.get_input_embeddings().weight.device, upcoming)

    def prepare_microbatch_routes(self, records):
        """Setup: a planned lazy CPU bank routes every training record once on the host, so planning
        a step only assembles them. No-op otherwise."""
        if not hasattr(getattr(self, "cpu_bank", None), "plan"):
            return
        from .planned_lazy_bank import prepare_routes
        prepare_routes(self, records)

    def adapter_state(self):
        # A lazy CPU bank stores rows at their own optimizer clocks; canonical
        # readers must see every row brought through the latest update.
        if getattr(self, "cpu_bank", None) is not None:
            self.cpu_bank.materialize()
        state = {}
        for name in self.sites:
            module = self.backbone.get_submodule(name)
            state[name] = {k: getattr(module, k).detach().cpu().clone()
                           for k in ("A", "B", "core", "shared_core")}
        return state

    def load_adapter_state(self, state):
        if not isinstance(state, dict) or set(state) != set(self.sites):
            raise ValueError("Adapter site mismatch")
        for name in self.sites:
            module = self.backbone.get_submodule(name)
            if set(state[name]) != {"A", "B", "core", "shared_core"}:
                raise ValueError("Adapter tensor mismatch")
            for key, value in state[name].items():
                target = getattr(module, key)
                if (not isinstance(value, torch.Tensor) or target.shape != value.shape
                        or not torch.isfinite(value).all()):
                    raise ValueError(f"Invalid tensor {name}.{key}")
        with torch.no_grad():
            for name in self.sites:
                for key, value in state[name].items():
                    getattr(self.backbone.get_submodule(name), key).copy_(value)
