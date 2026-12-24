#!/usr/bin/env python3
"""Greedy generation on the WikiDYK evaluation file for one trained checkpoint.

Prompts are the builder's standalone tokenization of ``question + "\\nAnswer:"``
(``prompt_ids`` of ``eval/full.jsonl``): no fact or QA in context, no few-shot, no chat
template. Greedy, at most 256 new tokens, stop only on the native EOS (151643). The generated
text excludes the prompt. Score the output directory with ``qra_score.py``.

Items are sorted by id and sharded round-robin (``--shard``/``--shards``). Resumable by item
id: rows already present in any ``predictions.shard-*.jsonl`` of the output directory are
skipped. Inside a shard, the longest prompts are generated first, in batches of a fixed size.
Batched decoding can depend on which prompts share a batch, so the evaluation file, shard count
and batch size come from the ``eval`` block of the run's config (``--data``/``--shards``/
``--batch-size`` override it; without either the defaults are the WikiDYK file, 1 shard, 192).

Usage: wikidyk_evaluate.py --config CONFIG --checkpoint CKPT --output DIR [--shard S]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from common import (PAD_ID, check_checkpoint_matches, greedy_generate, load_checkpoint, load_tokenizer,
                    read_eval_config, read_jsonl, sha256_file, write_json_atomic)

MAX_NEW_TOKENS = 256
EOS_ID = 151643
DEFAULT_DATA = "data/wikidyk/base/eval/full.jsonl"
DEFAULT_BATCH_SIZE = 192


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"wikidyk_evaluate: {message}")


def repair_torn_tail(path: Path) -> None:
    """Drop an incomplete final line left by a killed job (the item is regenerated)."""
    if not (path.exists() and path.stat().st_size):
        return
    with path.open("r+b") as handle:
        raw = handle.read()
        if raw.endswith(b"\n"):
            return
        boundary = raw.rfind(b"\n") + 1
        try:
            json.loads(raw[boundary:])
        except json.JSONDecodeError:
            handle.truncate(boundary)
        else:
            handle.seek(0, 2)
            handle.write(b"\n")


def prediction_row(record: dict, tokens: list, stopped: bool, decode, batch_size: int, seconds: float,
                   label: str) -> dict:
    body = tokens[:-1] if stopped else tokens
    meta = record["metadata"]
    return {"id": record["id"], "task": record["task"], "case_id": meta["case_id"],
            "primary": meta["primary"],
            "overlap_exact": meta["overlap_exact_train_question"],
            "overlap_normalized": meta["overlap_normalized_train_question"],
            "first_answer_token_straddles": meta["first_answer_token_straddles"],
            "references": record["references"],
            "prediction": decode(body),
            "generated_tokens": len(tokens), "stopped_on_eos": bool(stopped),
            "hit_cap": not stopped and len(tokens) >= MAX_NEW_TOKENS,
            "prompt_tokens": len(record["prompt_ids"]), "batch_size": batch_size,
            "batch_seconds": round(seconds, 3), "label": label}


def check_output(output, protocol):
    path = output / "protocol.json"
    if path.exists():
        require(json.loads(path.read_text()) == protocol, "output belongs to a different evaluation")
    else:
        require(not any(output.glob("predictions.shard-*.jsonl")), "unidentified predictions in output")
        write_json_atomic(path, protocol)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="the run's training config (its eval block sets data, shards, batch size)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", help="run name written into every row (default: the config's file name)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--data", help="override: evaluation file")
    parser.add_argument("--shards", type=int, help="override: number of shards")
    parser.add_argument("--batch-size", type=int, help="override: batch size")
    args = parser.parse_args()
    run_config, eval_block = read_eval_config(args.config) if args.config else (None, {})
    args.data = args.data or eval_block.get("data", DEFAULT_DATA)
    args.shards = args.shards or eval_block.get("shards", 1)
    args.batch_size = args.batch_size or eval_block.get("batch_size", DEFAULT_BATCH_SIZE)
    require(isinstance(args.batch_size, int), "eval.batch_size must be one integer for this evaluator")
    args.label = args.label or (Path(args.config).stem if args.config else None)
    require(args.label is not None, "give --label or --config")
    require(0 <= args.shard < args.shards, "shard index out of range")

    import torch

    records = read_jsonl(args.data)
    ids = [r["id"] for r in records]
    require(len(ids) == len(set(ids)), "evaluation ids are not unique")
    records.sort(key=lambda r: r["id"])
    mine = [r for index, r in enumerate(records) if index % args.shards == args.shard]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    shard_path = output / f"predictions.shard-{args.shard}-of-{args.shards}.jsonl"
    check_output(output, dict(checkpoint=sha256_file(args.checkpoint), data=sha256_file(args.data),
                              shards=args.shards, batch_size=args.batch_size, label=args.label,
                              stop=EOS_ID, max_new_tokens=MAX_NEW_TOKENS))
    repair_torn_tail(shard_path)
    done = set()
    for path in output.glob("predictions.shard-*.jsonl"):
        for line in path.open():
            if line.strip():
                try:
                    done.add(json.loads(line)["id"])
                except json.JSONDecodeError:
                    pass  # a torn final line of another shard; the item is redone
    todo = [r for r in mine if r["id"] not in done]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, state = load_checkpoint(args.checkpoint, device=device)
    check_checkpoint_matches(run_config or config, config, int(state["step"]), args.checkpoint)
    identity = {"checkpoint_sha256": sha256_file(args.checkpoint), "step": int(state["step"]),
                "method": config["method"]}
    del state
    tokenizer = load_tokenizer(config)
    require(tokenizer.eos_token_id == EOS_ID, "tokenizer EOS differs from the native EOS 151643")
    special = set(int(i) for i in tokenizer.all_special_ids)

    # Longest prompts first: an out-of-memory batch shows up immediately (no silent halving, which
    # would change the batch composition).
    todo.sort(key=lambda r: (-len(r["prompt_ids"]), r["id"]))
    size = args.batch_size
    index = generated = 0
    started = last = time.monotonic()
    with shard_path.open("a") as handle:
        while index < len(todo):
            chunk = todo[index:index + size]
            prompts = [r["prompt_ids"] for r in chunk]
            for r in chunk:
                require(r.get("generation_stop_ids") == [EOS_ID], f"{r['id']}: stop ids differ")
            batch_started = time.monotonic()
            # LoRA-MoE runs its projections under BF16 autocast in training and generation.
            with torch.no_grad(), torch.autocast(
                    device.type, dtype=torch.bfloat16,
                    enabled=device.type == "cuda" and config["method"] == "lora_moe"):
                decoded = greedy_generate(model, prompts, [[True] * len(p) for p in prompts],
                                          PAD_ID, {EOS_ID}, special, [MAX_NEW_TOKENS] * len(prompts))
            seconds = time.monotonic() - batch_started
            for r, tokens, stopped in zip(chunk, decoded.token_ids, decoded.stopped):
                row = prediction_row(r, tokens, stopped,
                                     lambda body: tokenizer.decode(body, skip_special_tokens=True),
                                     len(chunk), seconds, args.label)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                generated += len(tokens)
            handle.flush()
            index += len(chunk)
            now = time.monotonic()
            if now - last > 60 or index == len(todo):
                last = now
                rate = index / (now - started)
                print(json.dumps({"completed": len(mine) - len(todo) + index, "total": len(mine),
                                  "eta_seconds": round((len(todo) - index) / rate, 1)}), flush=True)

    summary = {"label": args.label, "identity": identity,
               "data": {"sha256": sha256_file(args.data), "records": len(records)},
               "shard": args.shard, "shards": args.shards, "shard_items": len(mine),
               "generated_this_invocation": len(todo),
               "decoding": {"greedy": True, "max_new_tokens": MAX_NEW_TOKENS, "stop_ids": [EOS_ID],
                            "batch_size": size},
               "generated_tokens_this_invocation": generated}
    (output / f"generation.shard-{args.shard}-of-{args.shards}.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
