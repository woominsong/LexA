"""Prepared SFT records, the epoch batch plan, microbatching and the response loss.

A record is one JSON line ``{"id", "group_id", "input_ids", "labels", "route_mask",
"metadata"}`` (``canonical_sft_v1``): ``labels`` equal ``input_ids`` on supervised
(assistant) tokens and are ``-100`` elsewhere.
"""
import hashlib
import json
import random
from pathlib import Path

PAD_ID = 151643  # Qwen "<|endoftext|>"


def _validate_record(record, seen):
    if not isinstance(record.get("id"), str) or not record["id"] or record["id"] in seen:
        raise ValueError("Duplicate/non-string record id")
    seen.add(record["id"])
    required = {"id", "group_id", "input_ids", "labels", "route_mask", "metadata"}
    missing = required - set(record)
    if missing:
        raise ValueError(f"Record is missing fields: {sorted(missing)}")
    if not isinstance(record["group_id"], str) or not record["group_id"]:
        raise ValueError("group_id must be a nonempty string")
    ids, labels, routes = record["input_ids"], record["labels"], record["route_mask"]
    if not isinstance(ids, list) or not ids:
        raise ValueError("input_ids must be a nonempty list")
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("input_ids must be nonnegative integers")
    if (not isinstance(labels, list) or len(labels) != len(ids)
            or any(type(label) is not int or label < -100 or -100 < label < 0 for label in labels)):
        raise ValueError("labels must align with input_ids and contain token IDs or -100")
    if labels[0] != -100 or not any(label != -100 for label in labels[1:]):
        raise ValueError("labels need predictable completion supervision")
    if any(label != -100 and label != token for token, label in zip(ids, labels)):
        raise ValueError("Supervised labels must equal their serialized input token")
    if (not isinstance(routes, list) or len(routes) != len(ids)
            or any(value is not True for value in routes)):
        raise ValueError("route_mask must mark every serialized token true")
    metadata = record["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    supervised = sum(label != -100 for label in labels)
    if (metadata.get("serialized_tokens") != len(ids)
            or metadata.get("assistant_tokens") != supervised):
        raise ValueError("metadata token lengths do not match token arrays")
    for key in ("model", "revision", "chat_template_sha256"):
        if not isinstance(metadata.get(key), str) or not metadata[key]:
            raise ValueError(f"metadata needs {key}")
    if "stratum" in metadata and (not isinstance(metadata["stratum"], str) or not metadata["stratum"]):
        raise ValueError("metadata.stratum must be a nonempty string")
    if "generation_stop_ids" in record:
        stops = record["generation_stop_ids"]
        if (not isinstance(stops, list) or not stops
                or any(type(token) is not int or token < 0 for token in stops)):
            raise ValueError("generation_stop_ids must be nonempty nonnegative token IDs")


def read_records(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError("Empty data")
    seen = set()
    for record in records:
        _validate_record(record, seen)
    return records


def record_input_ids(record):
    return record["input_ids"]


def record_stratum(record):
    return record["metadata"].get("stratum", "sft")


def record_supervised_tokens(record):
    return sum(label != -100 for label in record["labels"])


def record_length(record):
    """Number of non-padding tokens a record occupies."""
    return len(record["input_ids"])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def epoch_batch_plan(records, *, seed, epochs, global_batch):
    """The per-step record lists: each epoch is ``records`` shuffled by ``random.Random(seed + epoch)``
    and cut into ``global_batch`` slices on its own, so an epoch that ends on a partial batch is not
    merged with the next one. The plan of k epochs is a prefix of the plan of k + 1 epochs."""
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    plan = []
    for epoch in range(epochs):
        order = list(records)
        random.Random(seed + epoch).shuffle(order)
        plan.extend(order[i:i + global_batch] for i in range(0, len(order), global_batch))
    return plan


def batch(records, device):
    import torch

    length = max(record_length(record) for record in records)
    ids, labels, mask, routes = [], [], [], []
    for record in records:
        seq = record["input_ids"]
        n = length-len(seq)
        ids.append(seq+[PAD_ID]*n)
        labels.append(record["labels"]+[-100]*n)
        mask.append([1]*len(seq)+[0]*n)
        routes.append(record["route_mask"]+[False]*n)
    return {k: torch.tensor(v, device=device) for k, v in
            dict(input_ids=ids, labels=labels, attention_mask=mask, route_mask=routes).items()}


def microbatch_chunks(records, micro_batch, max_microbatch_tokens=None,
                      length_bucketing=False):
    """Split a step's records into padding-bounded microbatches.

    With a token cap, a record starts a new chunk when adding it would make
    ``chunk_size * padded_length`` exceed the cap; a single over-cap record is kept as a
    singleton (records are never truncated or dropped). ``length_bucketing`` first sorts
    the step's records by length (stable). Either way only the partition changes, never
    the records the step consumes, and :func:`microbatch_loss_weights` makes the objective
    independent of the partition.
    """
    if not isinstance(micro_batch, int) or micro_batch < 1:
        raise ValueError("micro_batch must be a positive integer")
    if not isinstance(length_bucketing, bool):
        raise ValueError("length_bucketing must be boolean")
    if max_microbatch_tokens is not None:
        if not isinstance(max_microbatch_tokens, int) or max_microbatch_tokens < 1:
            raise ValueError("max_microbatch_tokens must be a positive integer or null")
    if length_bucketing:
        records = sorted(records, key=record_length)
    chunks, current, padded_length = [], [], 0
    for record in records:
        length = record_length(record)
        candidate_size = len(current) + 1
        candidate_padded_length = max(padded_length, length)
        exceeds_cap = (max_microbatch_tokens is not None
                       and candidate_size * candidate_padded_length > max_microbatch_tokens)
        if current and (candidate_size > micro_batch or exceeds_cap):
            chunks.append(current)
            current, padded_length = [], 0
        current.append(record)
        padded_length = max(padded_length, length)
    if current:
        chunks.append(current)
    return chunks


def microbatch_loss_weights(chunks):
    """Token-mean weights: each microbatch's share of the step's supervised tokens."""
    sizes = [sum(record_supervised_tokens(record) for record in chunk) for chunk in chunks]
    total = sum(sizes)
    if total < 1 or any(not chunk for chunk in chunks):
        raise ValueError("microbatch chunks must be nonempty")
    return [size / total for size in sizes]


def response_losses(logits, labels, *, aligned=False):
    """One mean response NLL per example, without reducing the batch.

    ``aligned``: ``labels`` are already the next-token targets of ``logits``' positions.
    On CUDA the token cross-entropy is the Triton FP32 kernel (``fused_loss``); elsewhere it
    is ``torch.nn.functional.cross_entropy`` in FP32.
    """
    import torch

    if (logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape
            or labels.dtype != torch.long or labels.device != logits.device or not logits.is_floating_point()
            or logits.shape[0] == 0 or logits.shape[2] == 0
            or labels.shape[1] < (1 if aligned else 2)):
        raise ValueError("Malformed response logits/labels shape or dtype")
    shifted_labels = labels if aligned else labels[:, 1:]
    shifted_logits = logits if aligned else logits[:, :-1]
    valid = shifted_labels != -100
    count = valid.sum(1)
    if (count == 0).any():
        raise ValueError("Example has no supervised next token")
    if logits.is_cuda:
        from .fused_loss import token_cross_entropy
        totals = token_cross_entropy(shifted_logits, shifted_labels).sum(1)
    else:
        vocabulary = shifted_logits.shape[-1]
        flat = shifted_logits.float().reshape(-1, vocabulary)
        loss = torch.nn.functional.cross_entropy(
            flat, shifted_labels.reshape(-1), ignore_index=-100, reduction="none")
        totals = loss.view_as(shifted_labels).sum(1)
    return totals / count


def response_loss(logits, labels, *, aligned=False):
    """Token-mean response NLL of a microbatch."""
    losses = response_losses(logits, labels, aligned=aligned)
    shifted_labels = labels if aligned else labels[:, 1:]
    counts = (shifted_labels != -100).sum(1)
    return (losses * counts).sum() / counts.sum()
