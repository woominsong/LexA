"""The optimizer: AdamW over every group, lazily exact for a CPU-resident lexical bank."""
import torch

BETAS = (0.9, 0.999)
EPS = 1e-8


def build_optimizer(groups, config):
    """AdamW with betas (0.9, 0.999), eps 1e-8 and no weight decay on every group.

    Groups whose parameters are all on CUDA use the fused kernel. With
    ``lexical_storage: cpu`` the ``bank`` group is a ``LazyCpuBank`` and the optimizer is
    ``LazyBankAdamW``: the same dense AdamW recurrence, with rows that no step routes to
    brought current only when read.
    """
    live = [group for group in groups if group["params"]]
    if not live:
        return None
    for group in live:
        group["fused"] = all(p.device.type == "cuda" for p in group["params"])
        group["foreach"] = False
    if config.get("lexical_storage") == "cpu":
        from .lazy_bank import LazyBankAdamW
        return LazyBankAdamW(live, weight_decay=0, betas=BETAS, eps=EPS)
    return torch.optim.AdamW(live, weight_decay=0, betas=BETAS, eps=EPS)
