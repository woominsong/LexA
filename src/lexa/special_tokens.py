"""Train only selected special-token rows without unfreezing vocabulary matrices.

``special_token_ids`` lists the rows (the chat-template tokens, untrained in a base
checkpoint). A tied model keeps one shared FP32 row delta; an untied model keeps
independent FP32 input and output deltas. Deltas start at zero and train at
``special_token_lr`` (default ``dense_lr``).
"""
import torch
from torch import nn


class SpecialTokenEmbedding(nn.Module):
    """The frozen embedding, plus a trainable delta on the selected rows."""

    def __init__(self, base: nn.Embedding, delta: nn.Parameter, rows: torch.Tensor):
        super().__init__()
        self.base = base
        self.delta = delta
        # ``rows`` maps a token id to its delta row, or -1 for every other token.
        self.register_buffer("rows", rows, persistent=False)

    def forward(self, input_ids):
        out = self.base(input_ids)
        index = self.rows[input_ids]
        hit = index >= 0
        # No ``hit.any()`` short cut: that is a device-to-host synchronization in
        # every forward. ``where`` keeps non-special positions as the base rows
        # and still gathers (and accumulates the gradient of) the delta in FP32.
        add = self.delta[index.clamp(min=0)].to(out.dtype)
        return torch.where(hit.unsqueeze(-1), out + add, out)


class SpecialTokenHead(nn.Module):
    """Frozen head plus output-row delta (shared with input only if tied)."""

    def __init__(self, base: nn.Linear, delta: nn.Parameter, ids: torch.Tensor):
        super().__init__()
        self.base = base
        self.delta = delta
        self.register_buffer("ids", ids, persistent=False)

    def forward(self, hidden_states):
        logits = self.base(hidden_states)
        # Explicit fp32 for the adapter branch, as elsewhere in this codebase.
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            extra = torch.nn.functional.linear(hidden_states.float(), self.delta)
        # In place, so the [tokens, vocabulary] logits are not copied to change a
        # few columns. The base projection's backward
        # saves its input and weight, never its output, so editing the output is
        # safe for autograd, and index_add_'s backward is the same as index_add's.
        return logits.index_add_(-1, self.ids, extra.to(logits.dtype))


def _causal_lm(backbone):
    """Reach the module that owns lm_head through any PEFT wrapping."""
    module = backbone
    for _ in range(4):
        if hasattr(module, "lm_head"):
            return module
        for name in ("base_model", "model", "module"):
            child = getattr(module, name, None)
            if child is not None and child is not module:
                module = child
                break
        else:
            break
    raise ValueError("special_token_ids requires a causal LM exposing lm_head")


def attach_special_token_delta(backbone, token_ids):
    """Wrap input/head rows, preserving the backbone's original tying."""
    embedding = backbone.get_input_embeddings()
    if not isinstance(embedding, nn.Embedding):
        raise ValueError("special_token_ids requires a plain input embedding")
    owner = _causal_lm(backbone)
    head = owner.lm_head
    if not isinstance(head, nn.Linear) or head.bias is not None:
        raise ValueError("special_token_ids requires a bias-free linear head")
    vocabulary, width = embedding.weight.shape
    if head.weight.shape != embedding.weight.shape:
        raise ValueError("special_token_ids requires matching input/head shapes")
    if head.weight.device != embedding.weight.device:
        raise ValueError("special_token_ids requires input/head on the same device")
    if (not token_ids or len(set(token_ids)) != len(token_ids)
            or any(type(index) is not int or index < 0 or index >= vocabulary
                   for index in token_ids)):
        raise ValueError("special_token_ids requires unique valid token_ids")
    tied = head.weight is embedding.weight
    device = embedding.weight.device
    delta = nn.Parameter(torch.zeros(len(token_ids), width, dtype=torch.float32,
                                     device=device))
    ids = torch.tensor(list(token_ids), dtype=torch.long, device=device)
    rows = torch.full((vocabulary,), -1, dtype=torch.long, device=device)
    rows[ids] = torch.arange(len(token_ids), dtype=torch.long, device=device)
    backbone.set_input_embeddings(SpecialTokenEmbedding(embedding, delta, rows))
    head_delta = delta if tied else nn.Parameter(torch.zeros_like(delta))
    owner.lm_head = SpecialTokenHead(head, head_delta, ids)
    return SpecialTokenState(delta, tuple(token_ids), None if tied else head_delta)


class SpecialTokenState(nn.Module):
    """Save and optimize rows, rejecting checkpoints with incompatible tying."""

    def __init__(self, delta: nn.Parameter, token_ids: tuple[int, ...],
                 head_delta: nn.Parameter | None = None):
        super().__init__()
        self.delta = delta
        self.head_delta = head_delta
        self.token_ids = token_ids

    @property
    def tied(self):
        return self.head_delta is None

    def state(self):
        result = {"special_token_ids": torch.tensor(self.token_ids, dtype=torch.long)}
        if self.tied:
            result["special_token_delta"] = self.delta.detach().cpu().clone()
        else:
            result["special_token_input_delta"] = self.delta.detach().cpu().clone()
            result["special_token_head_delta"] = self.head_delta.detach().cpu().clone()
        return result

    def load(self, state):
        ids = state.get("special_token_ids")
        expected = (("special_token_delta", self.delta),) if self.tied else (
            ("special_token_input_delta", self.delta),
            ("special_token_head_delta", self.head_delta))
        forbidden = ("special_token_input_delta", "special_token_head_delta") if self.tied else (
            "special_token_delta",)
        if any(key in state for key in forbidden):
            raise ValueError("Checkpoint special-token tying differs from this model")
        if ids is None or any(key not in state for key, _ in expected):
            raise ValueError("Checkpoint has no complete special-token delta to load")
        if ids.dtype != torch.long or tuple(ids.shape) != (len(self.token_ids),):
            raise ValueError("Checkpoint special-token ids must be an int64 vector")
        if tuple(int(i) for i in ids.tolist()) != self.token_ids:
            raise ValueError("Checkpoint special-token ids differ from this model")
        # Validate every field before mutating either row set.
        for key, parameter in expected:
            if tuple(state[key].shape) != tuple(parameter.shape):
                raise ValueError("Checkpoint special-token delta shape differs")
        with torch.no_grad():
            for key, parameter in expected:
                parameter.copy_(state[key].to(parameter.device, parameter.dtype))


SPECIAL_STATE_KEYS = ("special_token_delta", "special_token_ids",
                      "special_token_input_delta", "special_token_head_delta")


def merge_state(model, state: dict) -> dict:
    """Add the delta to an adapter state dict, when the model carries one."""
    holder = getattr(model, "special_tokens", None)
    return state if holder is None else {**state, **holder.state()}


def apply_state(model, state: dict) -> dict:
    """Load the delta out of an adapter state, returning the rest."""
    holder = getattr(model, "special_tokens", None)
    if holder is None:
        return state
    holder.load(state)
    return {key: value for key, value in state.items()
            if key not in SPECIAL_STATE_KEYS}


def with_special_group(groups, model, config):
    """Append the special-token group, and take its parameter out of the rest.

    Adapter models build their dense group by sweeping every trainable parameter
    they do not recognize, so the delta lands there as well as here.
    """
    special = optimizer_group(model, config)
    if not special:
        return list(groups)
    claimed = {id(parameter) for group in special for parameter in group["params"]}
    trimmed = []
    for group in groups:
        params = [p for p in group["params"] if id(p) not in claimed]
        if params:
            trimmed.append({**group, "params": params})
    return trimmed + special


def optimizer_group(model, config):
    """One group, so the rows are counted apart."""
    holder = getattr(model, "special_tokens", None)
    if holder is None:
        return []
    params = [p for p in holder.parameters() if p.requires_grad]
    if not params:
        return []
    lr = config.get("special_token_lr") or config["dense_lr"]
    return [{"params": params, "lr": lr, "base_lr": lr,
             "name": "special_tokens", "weight_decay": 0.0}]
