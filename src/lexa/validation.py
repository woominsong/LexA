"""Teacher-forced validation NLL over the full validation set.

Records are evaluated in length buckets sorted by (length, id); rows are returned in the
input order. Each record's value is its token-mean response NLL; the selection metric is
``token_mean_response_nll`` (all supervised tokens of the set).
"""
import json
from pathlib import Path

import torch

from .data import batch, microbatch_chunks, record_length, record_stratum, record_supervised_tokens
from .runtime import forward_response_loss_per_example


def check_lengths(records, max_length):
    if any(record_length(record) > max_length for record in records):
        raise ValueError("Overlength validation data")


def aggregate(rows):
    if not rows:
        raise ValueError("Cannot aggregate an empty validation loss set")
    task_values, task_totals = {}, {}
    total_nll, total_tokens = 0.0, 0
    for row in rows:
        nll, tokens = row["response_nll"], row["response_tokens"]
        if not isinstance(nll, (int, float)) or not torch.isfinite(torch.tensor(nll)) or tokens < 1:
            raise ValueError("Invalid validation loss row")
        task_values.setdefault(row["task"], []).append(float(nll))
        task_totals.setdefault(row["task"], [0.0, 0])
        task_totals[row["task"]][0] += float(nll) * tokens
        task_totals[row["task"]][1] += tokens
        total_nll += float(nll) * tokens
        total_tokens += tokens
    task_means = {task: sum(values)/len(values) for task, values in sorted(task_values.items())}
    task_token_means = {task: nll/tokens for task, (nll, tokens) in sorted(task_totals.items())}
    return {"examples": len(rows), "response_tokens": total_tokens,
            "example_mean_response_nll": sum(r["response_nll"] for r in rows)/len(rows),
            "token_mean_response_nll": total_nll/total_tokens,
            "task_macro_response_nll": sum(task_means.values())/len(task_means),
            "task_macro_token_mean_response_nll": (sum(task_token_means.values())
                                                   / len(task_token_means)),
            "per_task_example_mean_response_nll": task_means,
            "per_task_token_mean_response_nll": task_token_means}


def length_buckets(records, batch_size, max_batch_tokens=None):
    ordered = sorted(records, key=lambda record: (record_length(record), record["id"]))
    return microbatch_chunks(ordered, batch_size, max_batch_tokens)


@torch.no_grad()
def measure(model, records, settings, device):
    """Per-record rows ``{id, task, response_nll, response_tokens}`` in input order."""
    ids = [record["id"] for record in records]
    prior = model.training
    model.eval()
    by_id = {}
    try:
        for chunk in length_buckets(records, settings["batch_size"], settings["max_batch_tokens"]):
            payload = batch(chunk, device)
            labels = payload.pop("labels")
            losses = forward_response_loss_per_example(model, payload, labels)
            if losses.ndim != 1 or losses.shape[0] != len(chunk):
                raise RuntimeError("Validation per-example loss shape mismatch")
            for record, loss in zip(chunk, losses.detach().cpu().tolist()):
                by_id[record["id"]] = {"id": record["id"], "task": record_stratum(record),
                                       "response_nll": float(loss),
                                       "response_tokens": record_supervised_tokens(record)}
    finally:
        model.train(prior)
    if set(by_id) != set(ids):
        raise RuntimeError("Validation batching lost or duplicated a record")
    return [by_id[identifier] for identifier in ids]


def write_artifact(output_dir, step, rows):
    """``validation/step-NNNNNN.json`` with the aggregates and every row; returns the aggregates."""
    directory = Path(output_dir) / "validation"
    directory.mkdir(parents=True, exist_ok=True)
    aggregates = aggregate(rows)
    path = directory / f"step-{step:06d}.json"
    path.write_text(json.dumps({"step": step, "aggregates": aggregates, "rows": rows},
                               indent=2, sort_keys=True) + "\n")
    return aggregates
