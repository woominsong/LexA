"""Run configuration: one flat JSON object per run.

``load_config`` reads a config, fills the defaults below and validates the keys the
trainer and the LexA model read. Baseline-specific keys are validated by the baseline
that reads them. Paths are relative to the working directory.
"""
import json
import numbers
from pathlib import Path

COMMON_DEFAULTS = {
    "revision": None,
    "sampling_seed": None,              # None: the run seed
    "validation_data": None,
    "steps": None,                      # None: every step of the epoch plan
    "schedule": "constant",
    "scheduler_steps": None,            # None: steps (the decay horizon)
    "warmup_steps": 0,
    "max_microbatch_tokens": None,
    "microbatch_length_bucketing": False,
    "activation_checkpointing": False,
    "special_token_ids": None,
    "special_token_lr": None,           # None: dense_lr
    "validation": None,
    "save_steps": 0,                    # 0: save only at the end (and on stop)
    "checkpoint_wall_seconds": 0,
    "eval_snapshot_steps": [],
    "attention_implementation": "flash_attention_2",
    "eval": None,                       # evaluation settings; read by scripts/eval, ignored by the trainer
}
COMMON_REQUIRED = ("method", "model", "seed", "data", "max_length", "global_batch", "micro_batch",
                   "epochs", "dense_lr")

LEXA_DEFAULTS = {
    "inner_activation": "silu",
    "lexical_storage": "device",
    "train_lexical_core": True,
    "lexical_addressing": None,
    "token_canonicalization": None,
    "lexa_dropout": 0.0,
    "adapter_compute_dtype": "bfloat16",
    "adapter_lora_ops": "fused",
    "adapter_coords_kernel": "token",
    "lazy_bank_prefetch": "forward",
}
LEXA_REQUIRED = ("bank", "capacity", "rank", "bank_lr")

VALIDATION_DEFAULTS = {"batch_size": 1, "max_batch_tokens": None, "select_best": False}


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _positive_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and value > 0


def _choice(config, key, values):
    if config[key] not in values:
        raise ValueError(f"{key} must be one of {list(values)}")


EVAL_KEYS = ("data", "shards", "batch_size")


def _validate_eval(value):
    """``eval``: how the reported number was evaluated (the evaluators in scripts/eval read it).

    ``data`` is the evaluation file or panel (a path, or an object of named paths), ``shards`` the
    number of shards, and ``batch_size`` a positive integer, a list with one size per shard, or an
    object of named sizes (one per evaluation domain).
    """
    if not isinstance(value, dict) or set(value) - set(EVAL_KEYS):
        raise ValueError(f"eval must be an object with keys among {list(EVAL_KEYS)}")
    data = value.get("data")
    if data is not None and not (isinstance(data, str) or (
            isinstance(data, dict) and data and all(isinstance(v, str) for v in data.values()))):
        raise ValueError("eval.data must be a path or an object of paths")
    shards = value.get("shards", 1)
    if not _positive_int(shards):
        raise ValueError("eval.shards must be a positive integer")
    size = value.get("batch_size")
    if size is None or _positive_int(size):
        return
    if isinstance(size, list):
        if len(size) != shards or not all(_positive_int(v) for v in size):
            raise ValueError("eval.batch_size as a list needs one positive size per shard")
    elif isinstance(size, dict):
        if not size or not all(_positive_int(v) for v in size.values()):
            raise ValueError("eval.batch_size as an object needs positive sizes")
    else:
        raise ValueError("eval.batch_size must be a positive integer, a list or an object")


def validate(config):
    """Return the config with defaults filled; raise on an invalid or unknown setting."""
    config = dict(config)
    missing = [key for key in COMMON_REQUIRED if key not in config]
    if missing:
        raise ValueError(f"Config is missing {missing}")
    lexa = config["method"] == "lexa"
    defaults = dict(COMMON_DEFAULTS, **(LEXA_DEFAULTS if lexa else {}))
    for key, value in defaults.items():
        config.setdefault(key, value)
    if lexa:
        missing = [key for key in LEXA_REQUIRED if key not in config]
        if missing:
            raise ValueError(f"LexA config is missing {missing}")
        unknown = set(config) - set(COMMON_REQUIRED) - set(LEXA_REQUIRED) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown LexA config keys {sorted(unknown)}")
    for key in ("seed",):
        if not isinstance(config[key], int) or isinstance(config[key], bool):
            raise ValueError(f"{key} must be an integer")
    if config["sampling_seed"] is None:
        config["sampling_seed"] = config["seed"]
    for key in ("max_length", "global_batch", "micro_batch", "epochs"):
        if not _positive_int(config[key]):
            raise ValueError(f"{key} must be a positive integer")
    if config["steps"] is not None and not _positive_int(config["steps"]):
        raise ValueError("steps must be a positive integer or null")
    if not _positive_number(config["dense_lr"]):
        raise ValueError("dense_lr must be positive")
    _choice(config, "schedule", ("constant", "cosine", "linear"))
    if config["scheduler_steps"] is not None and not _positive_int(config["scheduler_steps"]):
        raise ValueError("scheduler_steps must be a positive integer or null")
    if not isinstance(config["warmup_steps"], int) or config["warmup_steps"] < 0:
        raise ValueError("warmup_steps must be a nonnegative integer")
    if config["max_microbatch_tokens"] is None and config["global_batch"] % config["micro_batch"]:
        raise ValueError("Without max_microbatch_tokens, micro_batch must divide global_batch")
    if config["microbatch_length_bucketing"] and config["max_microbatch_tokens"] is None:
        raise ValueError("microbatch_length_bucketing requires max_microbatch_tokens")
    if config["special_token_ids"] is not None:
        ids = config["special_token_ids"]
        if (not isinstance(ids, list) or not ids or len(set(ids)) != len(ids)
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError("special_token_ids must be unique nonnegative token ids")
    if config["special_token_lr"] is not None and not _positive_number(config["special_token_lr"]):
        raise ValueError("special_token_lr must be positive")
    if config["validation"] is not None:
        value = config["validation"]
        allowed = {"interval_steps"} | set(VALIDATION_DEFAULTS)
        if not isinstance(value, dict) or set(value) - allowed or "interval_steps" not in value:
            raise ValueError(f"validation must be an object with interval_steps and optional "
                             f"{sorted(VALIDATION_DEFAULTS)}")
        value = dict(VALIDATION_DEFAULTS, **value)
        if (not _positive_int(value["interval_steps"]) or not _positive_int(value["batch_size"])
                or (value["max_batch_tokens"] is not None and not _positive_int(value["max_batch_tokens"]))
                or not isinstance(value["select_best"], bool)):
            raise ValueError("validation requires positive interval_steps/batch_size/max_batch_tokens")
        if config["validation_data"] is None:
            raise ValueError("validation requires validation_data")
        config["validation"] = value
    if not isinstance(config["save_steps"], int) or config["save_steps"] < 0:
        raise ValueError("save_steps must be a nonnegative integer")
    if (not isinstance(config["eval_snapshot_steps"], list)
            or any(not _positive_int(step) for step in config["eval_snapshot_steps"])):
        raise ValueError("eval_snapshot_steps must be a list of positive steps")
    if config["eval"] is not None:
        _validate_eval(config["eval"])
    if lexa:
        for key in ("capacity", "rank"):
            if not _positive_int(config[key]):
                raise ValueError(f"{key} must be a positive integer")
        if not _positive_number(config["bank_lr"]):
            raise ValueError("bank_lr must be positive")
        _choice(config, "inner_activation", ("silu", "identity"))
        _choice(config, "lexical_storage", ("device", "cpu"))
        _choice(config, "adapter_compute_dtype", ("bfloat16", "float32"))
        _choice(config, "adapter_lora_ops", ("fused", "peft"))
        _choice(config, "adapter_coords_kernel", ("token", "tiled"))
        _choice(config, "lazy_bank_prefetch", ("forward", "planned"))
        if not isinstance(config["train_lexical_core"], bool):
            raise ValueError("train_lexical_core must be boolean")
        dropout = config["lexa_dropout"]
        if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real) or not 0 <= dropout < 1:
            raise ValueError("lexa_dropout must be a number in [0, 1)")
        if config["lexical_storage"] == "cpu" and not config["train_lexical_core"]:
            raise ValueError("lexical_storage=cpu requires train_lexical_core=true")
        if config["lazy_bank_prefetch"] == "planned" and config["lexical_storage"] != "cpu":
            raise ValueError("lazy_bank_prefetch=planned requires lexical_storage=cpu")
        if config["adapter_lora_ops"] == "peft" and config["adapter_compute_dtype"] != "bfloat16":
            raise ValueError("adapter_lora_ops=peft requires adapter_compute_dtype=bfloat16")
        if config["adapter_coords_kernel"] == "tiled" and config["adapter_lora_ops"] != "peft":
            raise ValueError("adapter_coords_kernel=tiled requires adapter_lora_ops=peft")
    return config


def load_config(path):
    return validate(json.loads(Path(path).read_text()))
