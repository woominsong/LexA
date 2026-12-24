"""Baseline adapters compared against LexA.

Every baseline wraps a frozen backbone and exposes the same small interface as the LexA
model: ``backbone``, ``config``, ``sites``, ``forward``, ``train``, ``optimizer_groups``,
``adapter_state`` and ``load_adapter_state``. Construction is reached through
``lexa.adapters.attach_baseline``; ``torch.manual_seed(seed)`` runs before the backbone is
loaded, so every adapter initialization below is a deterministic function of the seed and of
the order in which parameters are created (kept as in the original implementations).

Adapter parameters are float32. Training runs under the trainer's bf16 autocast, so the
adapter GEMMs run in bf16 there, while CPU (float32, no autocast) runs are exact.
"""
from torch import nn

# The seven projections adapted by every site-based baseline (LoRA, BoRA, SMoRA, LoRA-MoE).
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def target_sites(backbone):
    """``(name, nn.Linear)`` for every target projection, in module traversal order."""
    sites = [(name, module) for name, module in backbone.named_modules()
             if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS]
    if {name.rsplit(".", 1)[-1] for name, _ in sites} != set(TARGETS):
        raise ValueError("Missing target modules")
    return sites


def replace_sites(backbone, sites, make):
    """Replace each target projection by ``make(name, base)``, in the given order."""
    for name, base in sites:
        parent_name, _, child = name.rpartition(".")
        parent = backbone.get_submodule(parent_name) if parent_name else backbone
        setattr(parent, child, make(name, base))


def param_group(name, params, lr):
    return {"params": list(params), "lr": lr, "base_lr": lr, "name": name, "weight_decay": 0.0}


def check_state(state, expected, *, dtype=True):
    """Refuse a checkpoint whose tensor names, shapes (and dtypes) differ, or that is not finite."""
    if set(state) != set(expected):
        raise ValueError("Adapter tensor mismatch")
    for key, value in state.items():
        if value.shape != expected[key].shape or (dtype and value.dtype != expected[key].dtype):
            raise ValueError(f"Invalid tensor {key}")
        if value.is_floating_point() and not value.isfinite().all():
            raise ValueError(f"Nonfinite tensor {key}")


class BaselineModel(nn.Module):
    """Shared lifecycle: the backbone stays frozen and in eval mode (no pretrained dropout)."""

    def forward(self, input_ids, attention_mask=None, route_mask=None, **kwargs):
        # ``route_mask`` belongs to LexA's batch format and is not an input of any baseline.
        kwargs.setdefault("use_cache", False)
        return self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def optimizer_groups(self, config):
        return [param_group("dense", (p for p in self.parameters() if p.requires_grad), config["dense_lr"])]


def _factory(module, name):
    def make(backbone, vocabulary, config):
        from importlib import import_module
        return getattr(import_module(f"{__name__}.{module}"), name)(backbone, config)
    return make


# ``method`` -> ``factory(backbone, vocabulary, config)``; dispatched by ``lexa.adapters.attach_adapter``.
BASELINES = {
    "lora": _factory("lora", "LoRAModel"),
}
