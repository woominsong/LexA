"""Bio full-QA generation: greedy answers for every panel question of one checkpoint.

Prompts are each record's own token prefix up to its first supervised label (never re-encoded
from text), with its route mask. Decoding is batched greedy in BF16 with FlashAttention-2, at
most 32 new tokens (and at most 512 total), stopping on the record's terminal ids or the
model's EOS. A prediction is correct when its normalized text equals the normalized reference
(`metrics.normalize_answer`). Generations that hit the cap are recorded as ``hit_cap``.

The panel is split into shards by line index (``i % shards``); each shard appends to
``predictions-{shard}.jsonl`` and resumes by record id. Pending records are processed longest
prompt first (ties by id) in batches of a fixed size. Batched decoding can depend on which
prompts share a batch, so the panel, shard count and per-shard batch size come from the
``eval`` block of the run's config (``--panel``/``--shards``/``--batch-size`` override it;
without either the defaults are 2 shards of 512).

Usage: bio_evaluate.py --config CONFIG --checkpoint CKPT --output DIR --shard S   (S = 0 .. shards-1)
"""
import argparse
import json
import time
from pathlib import Path

import torch

from common import (PAD_ID, check_checkpoint_matches, greedy_generate, load_checkpoint, load_tokenizer,
                    read_eval_config, sha256_file, write_json_atomic)
from metrics import normalize_answer

GENERATION_BUDGET = 32
EVALUATION_MAX_LENGTH = 512
DEFAULT_SHARDS = 2
DEFAULT_BATCH_SIZE = 512
POPULATIONS = (8192, 16384, 33332, 100000)


def prompt_prefix(record: dict) -> tuple[list[int], list[bool]]:
    """The exact token prefix before the record's first supervised label, and its route mask."""
    labels, ids = record["labels"], record["input_ids"]
    assert len(labels) == len(ids), record["id"]
    cut = next(index for index, label in enumerate(labels) if label != -100)
    assert cut > 0, record["id"]
    mask = record.get("route_mask") or [True] * len(ids)
    return list(ids[:cut]), [bool(value) for value in mask[:cut]]


def generate(model, tokenizer, records, *, pad_id):
    """Greedy answers for one batch of records."""
    declared = model.backbone.generation_config.eos_token_id
    eos = set(declared if isinstance(declared, list) else [declared]) - {None}
    special = set(tokenizer.all_special_ids)
    rows = []
    for record in records:
        prompt, mask = prompt_prefix(record)
        limit = min(GENERATION_BUDGET, EVALUATION_MAX_LENGTH - len(prompt))
        assert limit >= 1, record["id"]
        rows.append({"record": record, "prompt": prompt, "mask": mask, "limit": limit,
                     "stop": set(record.get("generation_stop_ids") or []) | eos})
    with torch.no_grad():
        decoded = greedy_generate(model, [r["prompt"] for r in rows], [r["mask"] for r in rows],
                                  pad_id, [r["stop"] for r in rows], special, [r["limit"] for r in rows])
    results = []
    for row, tokens, stopped in zip(rows, decoded.token_ids, decoded.stopped):
        record = row["record"]
        results.append({
            "id": record["id"],
            "task": record["metadata"]["stratum"],
            "attribute": record["metadata"].get("attribute"),
            "individual_id": record["metadata"]["individual_id"],
            "references": record["references"],
            "prediction": tokenizer.decode(tokens, skip_special_tokens=True),
            "prediction_ids": tokens,
            "prompt_tokens": len(row["prompt"]),
            "generated_tokens": len(tokens),
            "hit_cap": not stopped,
            "max_new_tokens": row["limit"],
        })
    return results


def resolve_settings(eval_block: dict, a) -> tuple[str, int, list[int]]:
    """(panel, shards, batch size per shard): command line, else the config's eval block."""
    panel = a.panel or eval_block.get("data")
    assert panel, "no panel: give --panel or a config whose eval block names one"
    shards = a.shards or eval_block.get("shards", DEFAULT_SHARDS)
    assert 0 <= a.shard < shards, "shard index out of range"
    sizes = eval_block.get("batch_size", DEFAULT_BATCH_SIZE)
    sizes = list(sizes) if isinstance(sizes, list) else [sizes] * shards
    assert len(sizes) == shards, "eval.batch_size needs one size per shard"
    if a.batch_size:
        sizes = [a.batch_size] * shards
    return panel, shards, sizes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="The run's training config (its eval block sets panel, shards, batch size)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--panel", help="Override: full-QA panel.jsonl")
    p.add_argument("--shards", type=int, help="Override: number of shards")
    p.add_argument("--batch-size", type=int, help="Override: one batch size for every shard (pass it to each shard)")
    p.add_argument("--expected-step", type=int,
                   help="Evaluate an intermediate snapshot at exactly this step (default: the final step)")
    a = p.parse_args()
    run_config, eval_block = read_eval_config(a.config) if a.config else (None, {})
    panel, shards, sizes = resolve_settings(eval_block, a)
    size = sizes[a.shard]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((Path(panel).parent / "complete.json").read_text())
    assert manifest["individuals"] in POPULATIONS and manifest["records"] == manifest["individuals"] * 6
    assert sha256_file(panel) == manifest["panel_sha256"]
    rows = [json.loads(line) for i, line in enumerate(open(panel)) if i % shards == a.shard]
    assert len({r["id"] for r in rows}) == len(rows)

    model, config, state = load_checkpoint(a.checkpoint, attention="flash_attention_2")
    if a.expected_step:
        assert state["step"] == a.expected_step, (state["step"], a.expected_step)
    else:
        check_checkpoint_matches(run_config or config, config, state["step"], a.checkpoint)
    del state
    tokenizer = load_tokenizer(config)
    protocol = dict(checkpoint_sha256=sha256_file(a.checkpoint), panel_sha256=manifest["panel_sha256"],
                    generation="native Bio prefix/route-mask, greedy32, record terminal+native EOS, BF16",
                    scoring="normalize_answer exact match; capped generations reported separately",
                    shards=shards, batch_sizes=sizes)
    if a.expected_step:
        protocol["checkpoint_step"] = a.expected_step
    protocol_path = out / f"protocol-{a.shard}.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "output directory holds another protocol"
    else:
        write_json_atomic(protocol_path, protocol)

    predictions = out / f"predictions-{a.shard}.jsonl"
    done = set()
    if predictions.exists():
        with predictions.open("r+b") as handle:
            raw = handle.read()
            if raw and not raw.endswith(b"\n"):
                handle.truncate(raw.rfind(b"\n") + 1)
        done = {json.loads(line)["id"] for line in predictions.open()}
    expected = {r["id"] for r in rows}
    assert done <= expected
    pending = sorted([r for r in rows if r["id"] not in done], key=lambda r: (-len(prompt_prefix(r)[0]), r["id"]))

    start = time.monotonic()
    with predictions.open("a") as handle:
        for offset in range(0, len(pending), size):
            # LoRA-MoE keeps FP32 masters and runs under the same BF16 autocast as in training.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["method"] == "lora_moe"):
                values = generate(model, tokenizer, pending[offset:offset + size], pad_id=PAD_ID)
            for r in values:
                r["exact_match"] = any(normalize_answer(r["prediction"]) == normalize_answer(x)
                                       for x in r["references"])
                handle.write(json.dumps(r, separators=(",", ":")) + "\n")
                done.add(r["id"])
            handle.flush()
            elapsed = time.monotonic() - start
            fresh = offset + len(values)
            print(json.dumps(dict(completed=len(done), total=len(rows), elapsed_seconds=round(elapsed, 1),
                                  eta_seconds=round((len(rows) - len(done)) * elapsed / max(1, fresh), 1))),
                  flush=True)
    assert done == expected
    write_json_atomic(out / f"complete-{a.shard}.json", dict(completed=len(done), protocol=protocol))


if __name__ == "__main__":
    main()
