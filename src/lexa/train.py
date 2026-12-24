"""Training entry point: ``python -m lexa.train --config CONFIG.json --output DIR``.

One process, one device. The run is a pure function of the config:

* the step plan is :func:`lexa.data.epoch_batch_plan` (each epoch shuffled with
  ``random.Random(sampling_seed + epoch)`` and cut into ``global_batch`` slices); ``steps``,
  when set, takes a prefix of it;
* a step's records are split into microbatches whose losses are weighted by their share of
  the step's supervised tokens, so the objective is the step's token-mean response NLL;
* every microbatch reseeds torch with ``seed + step * global_batch + offset`` (``offset``:
  records of the step before it), so adapter dropout is the same after a resume;
* AdamW (``lexa.bank_optimizer``), global gradient clipping at 1.0, linear warmup and a
  constant, cosine or linear schedule over ``scheduler_steps`` (default ``steps``).

Paths are read from the config; ``--data``, ``--validation-data`` and ``--bank`` override them.
``DIR/latest.pt`` is the resume point; an existing one is resumed automatically when its
fingerprint matches (the config apart from those paths, and the SHA-256 of the data, validation
data and bank files). SIGTERM / SIGUSR1 save and exit with
status 75. Outputs: ``manifest.json``, ``metrics.jsonl`` (one line per step and per
validation), ``progress.jsonl``, ``validation/step-NNNNNN.json``, ``best-dev-nll.pt`` (with
``validation.select_best``) and ``snapshots/step-N.pt`` (``eval_snapshot_steps``, no
optimizer state).
"""
import argparse
import hashlib
import json
import math
import signal
import sys
import time
from pathlib import Path

import torch

from .bank import Vocabulary
from .bank_optimizer import build_optimizer
from .checkpointing import CheckpointWriter, atomic_json_write, atomic_save
from .config import validate
from .data import (batch, digest, epoch_batch_plan, microbatch_chunks, microbatch_loss_weights,
                   read_records, record_length, record_supervised_tokens)
from .progress import Progress
from .runtime import build, forward_response_loss
from .special_tokens import apply_state, merge_state, with_special_group
from .validation import check_lengths, measure, write_artifact

BANK_SCHEMA = "lexa.ngram_bank.v1"
MAX_ORDER = 3
MIN_COUNT = 1
CLIP_NORM = 1.0
STOP_EXIT_CODE = 75


def load_prepared_vocabulary(path, config, data_path=None):
    """Load a bank file written by ``scripts/bank`` and check it against the config.

    A bank is an index over the n-grams of one training stream. With ``data_path`` the
    stream it declares (``source_train_sha256``) must be this file, byte for byte. The bank
    and the config must name the same token-canonicalization map, and a hashed bank must
    match the config's ``lexical_addressing``. Returns ``(Vocabulary, metadata)``.
    """
    bank_path = Path(path)
    bank = json.loads(bank_path.read_text())
    vocabulary = Vocabulary.from_dict(bank.get("vocabulary", {}))
    declared = bank.get("source_train_sha256")
    if data_path is not None and declared != digest(data_path):
        raise ValueError("The bank was mined from a different training stream than --data")
    if (bank.get("schema") != BANK_SCHEMA
            or bank.get("entries") != len(vocabulary.keys)
            or bank.get("capacity_requested") != config["capacity"]
            or len(vocabulary.keys) > config["capacity"]
            or vocabulary.max_order != MAX_ORDER
            or bank.get("min_count") != MIN_COUNT):
        raise ValueError("Bank file differs from the LexA config")
    bank_map = bank.get("token_canonicalization")
    config_map = config.get("token_canonicalization")
    if bank_map is not None or config_map is not None:
        if (not isinstance(bank_map, dict) or not isinstance(config_map, dict)
                or bank_map.get("version") != config_map.get("version")
                or bank_map.get("map_sha256") != config_map.get("map_sha256")):
            raise ValueError("Bank and config name different token canonicalization maps "
                             "(a canonical bank needs its map; a raw-ID bank none)")
    binding = bank.get("hash_addressing_binding")
    if vocabulary.hashed:
        from .hash_routing import KIND, spec_sha256
        spec_digest = spec_sha256(vocabulary.hash_addressing())
        if (not isinstance(binding, dict) or binding.get("spec_sha256") != spec_digest
                or binding.get("data_train_sha256") != declared):
            raise ValueError("Hashed bank lacks a matching hash_addressing_binding")
        if config.get("lexical_addressing") != {"mode": KIND, "spec_sha256": spec_digest}:
            raise ValueError("Hashed bank requires lexical_addressing {mode, spec_sha256} in the config")
    elif binding is not None or config.get("lexical_addressing") is not None:
        raise ValueError("An exact-addressed bank cannot declare hashed addressing")
    mapping = json.dumps(vocabulary.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    metadata = {"sha256": digest(bank_path), "schema": bank["schema"], "entries": bank["entries"],
                "capacity_requested": bank["capacity_requested"], "max_order": vocabulary.max_order,
                "ngram_row_mapping_sha256": hashlib.sha256(mapping).hexdigest(),
                "source_train_sha256": declared,
                "source_train_binding": "unbound" if data_path is None else "verified"}
    if bank_map is not None:
        metadata["token_canonicalization"] = {"version": bank_map["version"],
                                              "map_sha256": bank_map["map_sha256"]}
    return vocabulary, metadata


def load_checkpoint_model(checkpoint_path, config=None, device="cpu"):
    """The trained model of a checkpoint, in eval mode (``config`` defaults to the run's)."""
    device = torch.device(device)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = validate(config if config is not None else saved["fingerprint"]["config"])
    model = build(config, Vocabulary.from_dict(saved["vocabulary"]), device)
    model.load_adapter_state(apply_state(model, dict(saved["adapter"])))
    return model.eval()


def lr_factor(step, *, warmup, horizon, schedule):
    """Multiplier of every group's base learning rate at 0-based ``step``."""
    factor = min(1., (step + 1) / max(1, warmup))
    if step >= warmup and schedule == "cosine":
        # Clamped: past the horizon the rate stays at zero.
        factor = .5 * (1 + math.cos(math.pi * min(1., (step - warmup) / max(1, horizon - warmup))))
    elif step >= warmup and schedule == "linear":
        factor = max(0., (horizon - step) / max(1, horizon - warmup))
    return factor


@torch.no_grad()
def zero_delta_check(model, config, records, device):
    """Step-0 logits must equal those of the unmodified backbone (every adapter starts at zero)."""
    from transformers import AutoModelForCausalLM
    reference = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config.get("revision"), trust_remote_code=False,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation=config["attention_implementation"]).to(device).eval()
    prior = model.training
    model.eval()
    payload = batch(records[:1], device)
    payload.pop("labels")
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else None,
                        enabled=device.type == "cuda"):
        candidate = model(**payload).logits
        expected = reference(input_ids=payload["input_ids"], attention_mask=payload["attention_mask"],
                             use_cache=False).logits
    model.train(prior)
    equal = torch.equal(candidate, expected)
    max_abs = float((candidate.float() - expected.float()).abs().max())
    del reference, candidate, expected
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not equal:
        raise RuntimeError(f"Step-0 zero-delta check failed (max_abs={max_abs})")
    return {"passed": True, "records": 1, "max_abs_logit_delta": max_abs}


PATH_KEYS = ("data", "validation_data", "bank")


def _comparable(fingerprint):
    """A fingerprint without the file paths, whose contents its digests already bind."""
    config = {k: v for k, v in fingerprint["config"].items() if k not in PATH_KEYS}
    return dict(fingerprint, config=None, **{f"config.{k}": v for k, v in config.items()})


def _append_jsonl(path, value):
    with Path(path).open("a") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data", help="Override the config's data path")
    parser.add_argument("--validation-data", help="Override the config's validation_data path")
    parser.add_argument("--bank", help="Override the config's bank path (LexA)")
    parser.add_argument("--stop-after-steps", type=int,
                        help="Save a resumable checkpoint and stop after this completed step "
                             "(the step plan and schedule stay those of the full run)")
    parser.add_argument("--zero-delta-check", action="store_true",
                        help="Before training, require the step-0 logits to equal the backbone's")
    args = parser.parse_args(argv)
    c = json.loads(Path(args.config).read_text())
    for key, value in (("data", args.data), ("validation_data", args.validation_data), ("bank", args.bank)):
        if value is not None:
            c[key] = value
    c = validate(c)
    device = (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available()
              else torch.device("cpu"))

    records = read_records(c["data"])
    if max(record_length(record) for record in records) > c["max_length"]:
        raise ValueError("Overlength training data: truncate in the data preparation, not here")
    validation_records = None
    if c["validation"] is not None:
        validation_records = read_records(c["validation_data"])
        check_lengths(validation_records, c["max_length"])
        if {r["id"] for r in records} & {r["id"] for r in validation_records}:
            raise ValueError("Training and validation record IDs must be disjoint")
    lexa = c["method"] == "lexa"
    if lexa:
        vocab, bank_meta = load_prepared_vocabulary(c["bank"], c, data_path=c["data"])
    else:
        vocab, bank_meta = Vocabulary((), 1), None

    plan = epoch_batch_plan(records, seed=c["sampling_seed"], epochs=c["epochs"],
                            global_batch=c["global_batch"])
    steps = c["steps"] if c["steps"] is not None else len(plan)
    if steps > len(plan):
        raise ValueError(f"steps ({steps}) exceeds the {c['epochs']}-epoch plan ({len(plan)} steps)")
    horizon = c["scheduler_steps"] or steps
    if args.stop_after_steps is not None and not 0 < args.stop_after_steps <= steps:
        raise ValueError("--stop-after-steps must be within the run's steps")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    manifest_path = output / "manifest.json"
    metrics_path = output / "metrics.jsonl"
    # Evaluation settings are not part of the run's identity.
    fingerprint = {"config": {k: v for k, v in c.items() if k != "eval"}, "data_sha256": digest(c["data"]),
                   "validation_data_sha256": (digest(c["validation_data"])
                                              if validation_records is not None else None),
                   "bank_sha256": bank_meta["sha256"] if bank_meta else None}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    if saved is not None and _comparable(saved["fingerprint"]) != _comparable(fingerprint):
        left, right = _comparable(saved["fingerprint"]), _comparable(fingerprint)
        differing = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
        raise ValueError(f"{checkpoint} belongs to a different run (differs in {differing})")
    if saved is not None and vocab.to_dict() != saved["vocabulary"]:
        raise ValueError("Resume checkpoint vocabulary differs from the bank")
    start = saved["step"] if saved is not None else 0

    model = build(c, vocab, device)
    if saved is not None:
        model.load_adapter_state(apply_state(model, dict(saved["adapter"])))
    if hasattr(model, "prepare_microbatch_routes"):
        # A planned lazy CPU bank routes every training record once, outside the step.
        model.prepare_microbatch_routes(records)
    zero_delta = (zero_delta_check(model, c, records, device)
                  if args.zero_delta_check and saved is None else None)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = with_special_group(model.optimizer_groups(c), model, c)
    grouped = [p for group in groups for p in group["params"]]
    if (len({id(p) for p in grouped}) != len(grouped)
            or {id(p) for p in grouped} != {id(p) for p in trainable}):
        raise ValueError("Optimizer groups must cover every trainable parameter exactly once")
    optimizer = build_optimizer(groups, c)
    if optimizer is None:
        raise ValueError("The model has no trainable parameters")
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
    cumulative_tokens = saved["cumulative_assistant_tokens"] if saved is not None else 0

    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(fingerprint=fingerprint, steps=steps, plan_steps=len(plan),
                    scheduler_steps=horizon, bank=bank_meta, device=str(device),
                    torch=torch.__version__, cuda=torch.version.cuda,
                    implementation=getattr(model, "implementation", {"method": c["method"]}),
                    trainable_parameters=sum(p.numel() for p in trainable),
                    optimizer_groups=[{k: v for k, v in g.items() if k != "params"} for g in groups])
    if zero_delta is not None:
        manifest["zero_delta_check"] = zero_delta
    manifest.setdefault("invocations", []).append({"start_step": start, "started": time.time()})
    atomic_json_write(manifest, manifest_path)
    best = manifest.get("checkpoint_selection")

    stopping = [False]

    def request_stop(*_):
        stopping[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)

    writer = CheckpointWriter()
    progress = Progress(output / "progress.jsonl", steps, "training", initial_completed=start)
    settings = c["validation"]
    snapshot_steps = set(c["eval_snapshot_steps"])

    def payload(step, include_optimizer=True):
        return {"fingerprint": fingerprint, "step": step, "vocabulary": vocab.to_dict(),
                "adapter": merge_state(model, model.adapter_state()),
                "optimizer": optimizer.state_dict() if include_optimizer else {},
                "cumulative_assistant_tokens": cumulative_tokens}

    def validate_at(step):
        """Validation line; with ``select_best`` also whether this step is the best so far."""
        nonlocal best
        aggregates = write_artifact(output, step, measure(model, validation_records, settings, device))
        _append_jsonl(metrics_path, {"event": "validation", "step": step,
                                     "tokens.cumulative_assistant": cumulative_tokens,
                                     **{f"validation.{k}": v for k, v in aggregates.items()}})
        value = aggregates["token_mean_response_nll"]
        if settings["select_best"] and (best is None or value < best["value"]):
            best = {"metric": "token_mean_response_nll", "value": value, "step": step,
                    "training_assistant_tokens": cumulative_tokens,
                    "checkpoint": "best-dev-nll.pt"}
            return True
        return False

    def record_best():
        manifest = json.loads(manifest_path.read_text())
        manifest["checkpoint_selection"] = best
        atomic_json_write(manifest, manifest_path)

    if settings is not None and start == 0 and validate_at(0):
        atomic_save(payload(0), output / "best-dev-nll.pt")
        record_best()

    planned_bank = getattr(getattr(model, "cpu_bank", None), "plan", None) is not None

    def step_chunks(step_records):
        return microbatch_chunks(step_records, c["micro_batch"], c["max_microbatch_tokens"],
                                 length_bucketing=c["microbatch_length_bucketing"])

    status = None
    last_save = time.monotonic()
    for step in range(start, steps):
        step_started = time.monotonic()
        factor = lr_factor(step, warmup=c["warmup_steps"], horizon=horizon, schedule=c["schedule"])
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        step_records = plan[step]
        cumulative_tokens += sum(record_supervised_tokens(record) for record in step_records)
        optimizer.zero_grad(set_to_none=True)
        chunks = step_chunks(step_records)
        weights = microbatch_loss_weights(chunks)
        if planned_bank:
            following = plan[step + 1] if step + 1 < steps else []
            model.plan_microbatches(chunks, step_chunks(following)
                                    if len(following) == c["global_batch"] else None)
        total, recomputations, offset = 0.0, 0, 0
        for chunk, weight in zip(chunks, weights):
            torch.manual_seed(c["seed"] + step * c["global_batch"] + offset)
            inputs = batch(chunk, device)
            labels = inputs.pop("labels")
            loss = forward_response_loss(model, inputs, labels) * weight
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; refusing the optimizer update")
            before = model.activation_checkpointing_status["recomputations"]
            loss.backward()
            done = model.activation_checkpointing_status["recomputations"] - before
            if c["activation_checkpointing"] and done < 1:
                raise RuntimeError("Activation checkpointing requested but no recomputation executed")
            recomputations += done
            total += float(loss.detach())
            offset += len(chunk)
        clip = [p for group in optimizer.param_groups for p in group["params"]]
        # A lazy CPU bank keeps the step's bank gradient in GPU working-set leaves.
        clip += list(getattr(optimizer, "gradient_tensors", lambda: [])())
        preclip_norm = torch.nn.utils.clip_grad_norm_(clip, CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        if hasattr(model, "after_optimizer_step"):
            model.after_optimizer_step()
        completed = step + 1
        step_seconds = time.monotonic() - step_started

        line = {"event": "train", "step": completed, "train.response_nll": total,
                "train.preclip_grad_norm": float(preclip_norm), "train.lr_factor": factor,
                "tokens.cumulative_assistant": cumulative_tokens,
                "tokens.input": sum(record_length(record) for record in step_records),
                "tokens.response": sum(record_supervised_tokens(record) for record in step_records),
                "microbatches": len(chunks), "throughput.step_seconds": step_seconds,
                "activation_checkpoint_recomputations": recomputations}
        if getattr(optimizer, "last_bank_support", None):
            line.update(optimizer.last_bank_support)
        if getattr(model, "cpu_bank", None) is not None:
            line["lexical_offload"] = model.cpu_bank.last_stats
        if hasattr(model, "transfer_stats"):
            line["adapter_transfer"] = model.transfer_stats()
        if device.type == "cuda":
            line["memory.peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            line["memory.peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        _append_jsonl(metrics_path, line)

        validation_due = settings is not None and (completed % settings["interval_steps"] == 0
                                                   or completed == steps)
        is_best = validation_due and validate_at(completed)
        intentional_stop = args.stop_after_steps == completed
        wall_due = (c["checkpoint_wall_seconds"] > 0
                    and time.monotonic() - last_save > c["checkpoint_wall_seconds"])
        should_save = (stopping[0] or wall_due or intentional_stop or validation_due
                       or completed == steps
                       or (c["save_steps"] > 0 and completed % c["save_steps"] == 0))
        progress.emit(completed, force=should_save or completed == steps)
        writes = []
        if completed in snapshot_steps:
            writes.append((payload(completed, include_optimizer=False),
                           output / "snapshots" / f"step-{completed}.pt"))
        if should_save:
            state = payload(completed)
            writes.append((state, checkpoint))
            if is_best:
                writes.append((state, output / "best-dev-nll.pt"))
        writer.save(writes)
        if is_best:
            writer.wait()
            record_best()
        if should_save:
            last_save = time.monotonic()
        status = "stopped" if stopping[0] else None
        if stopping[0] or intentional_stop:
            break
    writer.close()
    manifest = json.loads(manifest_path.read_text())
    manifest["invocations"][-1].update(finished=time.time(), status=status or "completed")
    atomic_json_write(manifest, manifest_path)
    if stopping[0]:
        sys.exit(STOP_EXIT_CODE)


if __name__ == "__main__":
    main()
