"""Shared helpers for the evaluators: checkpoint loading and greedy decoding.

Every evaluator loads a trained adapter through `load_checkpoint` and decodes through
`greedy_generate`, so the package is touched in exactly one place.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lexa.data import PAD_ID  # left-padding id for batched decoding (the trainer's pad id)

__all__ = ["PAD_ID", "build_base_model", "check_checkpoint_matches", "final_step", "greedy_generate",
           "load_checkpoint", "load_tokenizer", "read_eval_config", "read_jsonl", "sha256_file", "write_json_atomic"]


def sha256_file(path, chunk: int = 1 << 24) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            value.update(block)
    return value.hexdigest()


def read_jsonl(path) -> list[dict]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json_atomic(path, obj, **dump_kwargs) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, **dump_kwargs))
    tmp.replace(path)


def load_checkpoint(checkpoint, *, attention: str | None = None, device=None):
    """Rebuild the backbone plus trained adapter from a training checkpoint.

    Returns ``(model, config, state)``; ``state`` is the memory-mapped checkpoint (its
    ``step`` and ``vocabulary`` are used by callers). Activation checkpointing is turned
    off for inference; ``attention`` overrides the attention implementation.
    """
    import torch
    from lexa.bank import Vocabulary
    from lexa.runtime import build
    from lexa.special_tokens import apply_state

    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = dict(state["fingerprint"]["config"])
    config["activation_checkpointing"] = False
    if attention:
        config["attention_implementation"] = attention
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(config, Vocabulary.from_dict(state["vocabulary"]), device)
    # The special-token delta is stored beside the adapter sites; it is installed first so
    # the remaining keys are exactly the adapter sites.
    model.load_adapter_state(apply_state(model, dict(state["adapter"])))
    model.eval()
    return model, config, state


def build_base_model(config: dict, device=None):
    """The frozen starting model (no adapter) under the same runtime as the trained arms."""
    import torch
    from lexa.bank import Vocabulary
    from lexa.runtime import build

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(config, Vocabulary((), 1), device)
    model.eval()
    return model


def load_tokenizer(config: dict):
    """The run's tokenizer, from the same ``model`` / ``revision`` the backbone was loaded from."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config["model"], revision=config.get("revision"),
                                         trust_remote_code=False)


def final_step(checkpoint, config: dict) -> int:
    """The run's last training step: ``steps`` from the config, else the trainer's ``manifest.json``.

    A config without ``steps`` trains the whole epoch plan; the trainer records its length in
    the ``manifest.json`` of the run directory (``<output>/latest.pt`` or
    ``<output>/snapshots/step-N.pt``).
    """
    if config.get("steps") is not None:
        return config["steps"]
    for directory in (Path(checkpoint).parent, Path(checkpoint).parent.parent):
        if (directory / "manifest.json").exists():
            return json.loads((directory / "manifest.json").read_text())["steps"]
    raise FileNotFoundError(f"no manifest.json beside {checkpoint}; pass the run's config")


def read_eval_config(path) -> tuple[dict, dict]:
    """A training config and its ``eval`` block (empty when the config has none)."""
    from lexa.config import load_config

    config = load_config(path)
    return config, dict(config["eval"] or {})


def check_checkpoint_matches(config: dict, checkpoint_config: dict, step: int, checkpoint) -> None:
    """The checkpoint was trained from this config and is its final step."""
    keys = (config.keys() | checkpoint_config.keys()) - {"eval", "activation_checkpointing"}
    differing = sorted(k for k in keys if config.get(k) != checkpoint_config.get(k))
    if differing:
        raise ValueError(f"{checkpoint} was not trained from this config (differs in {differing})")
    if step != final_step(checkpoint, config):
        raise ValueError(f"{checkpoint} is step {step}, the config's final step is {final_step(checkpoint, config)}")


def greedy_generate(model, prompts, route_masks, pad_id, stop_ids, special_ids, limits,
                    *, token_observer=None):
    """Batched greedy decoding (left padding, per-row stop sets and length caps)."""
    from lexa.batched_generation import batched_greedy_generate

    return batched_greedy_generate(model, prompts, route_masks, pad_id, stop_ids,
                                   special_ids, limits, token_observer=token_observer)
