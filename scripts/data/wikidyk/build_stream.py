#!/usr/bin/env python3
"""The WikiDYK training stream: facts, teacher rewrites and explained QA (CPU).

Student: Qwen/Qwen2.5-1.5B Base, no chat template, no BOS, one native EOS (151643) per record.

QA rendering (joint tokenization of ``wikidyk_common.Serializer.qa``, one space after the cue)::

    question + "\\nAnswer:" | " " + explanation + "\\n### Final answer: " + answer + EOS

The prompt is masked; every token covering a response character, plus EOS, is supervised.
A training QA whose explanation failed every attempt uses ``" ### Final answer: " + answer``
(``metadata.explanation_fallback``). Training QA the teacher marked unsupported
(``quarantine.jsonl``) are dropped. Per record, ``metadata.spans`` holds the token spans of
response / explanation / marker / final_answer (answer tokens + EOS).

``train.jsonl``: the base stream in its order with the held-out and quarantined QA removed
(fact lines byte-identical, QA re-rendered), then the accepted rewrites in fact order and
rank order (``wdk:rw30b:<case>:<rank>``, full LM like a fact).
``dev.jsonl``: the 512 held-out QA of ``split.json`` in split order, same rendering, labels on
the whole response (the validation loss of the trainer).
``manifest.json``: what ``lexa.data`` and ``scripts/bank/mine.py`` read (model, revision,
template fingerprint, split hashes, ``max_length``).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from wikidyk_common import (BASE_TRAIN_SHA256, FINAL_MARKER, MODEL, REVISION, dumps_line,
                            load_serializer, read_jsonl, require, sha_file, write_lines)

SCHEMA = "lexa.domain_cpt_builder.v1"
MARKER_LINE = "\n### Final answer: "
ANSWER_ONLY_PREFIX = "### Final answer: "
ARM = "explained"
SPLIT_VERSION = "wikidyk-qa-split-v1"
TEACHER = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
TEACHER_REVISION = "5a5a776300a41aaa681dd7ff0106608ef2bc90db"
MAX_LENGTH = 256


def render_qa(ser, tok, question: str, answer: str, explanation):
    """Joint tokenization of one QA; returns ids, labels, spans and the serializer fields."""
    body = (explanation + MARKER_LINE + answer) if explanation is not None else (ANSWER_ONLY_PREFIX + answer)
    ids, labels, extra = ser.qa(question, body)
    prompt = f"{question}\nAnswer:"
    full = prompt + " " + body
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(p) for p in enc["offset_mapping"]]
    assert list(enc["input_ids"]) == ids[:-1], "offset tokenization differs from the serializer's"
    first = extra["prompt_tokens"]
    answer_start = len(full) - len(answer)
    fa0 = next(i for i, (s, e) in enumerate(offsets) if e > answer_start)
    spans = {"response": [first, len(ids)], "final_answer": [fa0, len(ids)]}
    if explanation is not None:
        e0c = len(prompt) + 1
        e1c = e0c + len(explanation)
        covered = [i for i, (s, e) in enumerate(offsets) if s < e1c and e > e0c and i >= first]
        spans["explanation"] = [covered[0], covered[-1] + 1]
        spans["marker"] = [covered[-1] + 1, fa0]
    else:
        spans["marker"] = [first, fa0]
    assert spans["marker"][0] <= spans["marker"][1], spans
    return {"input_ids": ids, "labels": labels, "spans": spans, "extra": extra}


def canonical(record: dict) -> dict:
    """Round-trip through the line convention (fixes key order and float/bool forms)."""
    return json.loads(json.dumps(record, sort_keys=True, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", default="data/wikidyk/inputs", help="prepare_inputs.py output directory")
    parser.add_argument("--selection", default="data/wikidyk/selection", help="validate.py select output")
    parser.add_argument("--base", default="data/wikidyk/base", help="build_base.py output directory")
    parser.add_argument("--split", default="data/wikidyk/split/split.json")
    parser.add_argument("--model-path", required=True, help=f"the {MODEL} snapshot directory at {REVISION}")
    parser.add_argument("--out", default="data/wikidyk/stream")
    args = parser.parse_args()
    inputs, sel, out = Path(args.inputs), Path(args.selection), Path(args.out)
    base_train = Path(args.base) / "train.jsonl"
    require(sha_file(base_train) == BASE_TRAIN_SHA256, f"{base_train} differs from the pinned base stream")
    ser, tok = load_serializer(args.model_path)

    facts = {f["case_id"]: f for f in read_jsonl(inputs / "facts.jsonl")}
    qa = {q["qa_id"]: q for q in read_jsonl(inputs / "qa.jsonl")}
    explanations = {r["qa_id"]: r for r in read_jsonl(sel / "explanations.jsonl")}
    rewrites = defaultdict(list)
    for r in read_jsonl(sel / "rewrites.jsonl"):
        rewrites[r["case_id"]].append(r)
    split = json.loads(Path(args.split).read_text())
    split_rows = {r["qa_id"]: r for r in split["heldout"]}
    heldout_order = split["heldout_ids"]
    require(set(heldout_order) == {q for q, r in qa.items() if r["split"] == "heldout"},
            "split.json and qa.jsonl disagree on the held-out ids")
    require(set(explanations) == set(qa), "the selection does not cover every QA")
    quarantined = {q for q, r in explanations.items() if r["split"] == "train" and r["status"] == "unsupported"}

    base_lines = [(line, json.loads(line)) for line in base_train.open("rb")]
    base_by_id = {r["id"]: r for _, r in base_lines}

    def qa_record(qid: str, task: str, split_name: str) -> dict:
        item, base, ex = qa[qid], base_by_id[qid], explanations[qid]
        use_expl = ex["status"] == "accepted"
        rend = render_qa(ser, tok, item["question"], item["answer"], ex["explanation"] if use_expl else None)
        meta = ser.metadata(rend["input_ids"], rend["labels"], task, {
            "case_id": item["case_id"], "individual_id": base["metadata"]["individual_id"],
            "year": base["metadata"]["year"], "kind": "qa", "generated_qa_index": item["generated_qa_index"],
            **rend["extra"], "spans": rend["spans"], "arm": ARM, "explanation_status": ex["status"],
            "explanation_fallback": ex["status"] != "accepted",
            "explanation_stage": ex["stage"] if use_expl else None,
            "explanation_request_sha256": ex["request_sha256"] if use_expl else None,
            "explanation_prompt_version": ex["prompt_version"] if use_expl else None,
            "generator": TEACHER if use_expl else None,
            "generator_revision": TEACHER_REVISION if use_expl else None,
            "final_marker": FINAL_MARKER, "answer_unchanged": True})
        return canonical({
            "id": qid, "group_id": base["group_id"], "task": task, "split": split_name,
            "source_index": base["source_index"],
            "prompt_format": ("wikidyk_answer_cue_explained_final_marker" if use_expl
                              else "wikidyk_answer_cue_final_marker"),
            "enable_thinking": False, "references": base["references"], "selected_reference": 0,
            "input_ids": rend["input_ids"], "labels": rend["labels"],
            "route_mask": [True] * len(rend["input_ids"]), "metadata": meta})

    rewrite_records = []
    for case, fact in facts.items():
        base = base_by_id[fact["fact_id"]]
        for row in sorted(rewrites.get(case, []), key=lambda r: r["rank"]):
            ids, labels = ser.fact(row["text"])
            meta = ser.metadata(ids, labels, "rewrite:train", {
                "case_id": case, "individual_id": base["metadata"]["individual_id"], "year": base["metadata"]["year"],
                "kind": "rewrite", "rewrite_rank": row["rank"], "rewrite_of": fact["fact_id"],
                "rewrite_stage": row["stage"], "rewrite_request_sha256": row["request_sha256"],
                "rewrite_prompt_version": row["prompt_version"], "rewrite_flags": row["flags"],
                "generator": TEACHER, "generator_revision": TEACHER_REVISION})
            rewrite_records.append(canonical({
                "id": f"wdk:rw30b:{case}:{row['rank']}", "group_id": base["group_id"], "task": "rewrite:train",
                "split": "train", "source_index": base["source_index"], "prompt_format": "wikidyk_fact_eos",
                "enable_thinking": False, "references": [], "input_ids": ids, "labels": labels,
                "route_mask": [True] * len(ids), "metadata": meta}))

    train_lines, kinds = [], defaultdict(Counter)
    for line, base in base_lines:
        kind = base["metadata"]["kind"]
        if kind == "fact":
            train_lines.append(line)
            rec = base
        else:
            if qa[base["id"]]["split"] == "heldout" or base["id"] in quarantined:
                continue
            rec = qa_record(base["id"], "qa:train", "train")
            train_lines.append(dumps_line(rec))
        kinds[kind]["records"] += 1
        kinds[kind]["supervised_tokens"] += rec["metadata"]["assistant_tokens"]
        require(len(rec["input_ids"]) <= MAX_LENGTH, f"{rec['id']} exceeds {MAX_LENGTH} tokens")
    for rec in rewrite_records:
        train_lines.append(dumps_line(rec))
        kinds["rewrite"]["records"] += 1
        kinds["rewrite"]["supervised_tokens"] += rec["metadata"]["assistant_tokens"]
        require(len(rec["input_ids"]) <= MAX_LENGTH, f"{rec['id']} exceeds {MAX_LENGTH} tokens")
    train_sha = write_lines(out / "train.jsonl", train_lines)

    dev = []
    for qid in heldout_order:
        rec = qa_record(qid, "dev_qa", "validation")
        row = split_rows[qid]
        rec["metadata"]["stratum"] = "dev_qa"
        rec["metadata"]["dev_qa"] = {"split_version": SPLIT_VERSION, "question_group": row["question_group"],
                                     "group_size": row["group_size"], "year": row["year"], "month": row["month"]}
        require(len(rec["input_ids"]) <= MAX_LENGTH, f"{qid} exceeds {MAX_LENGTH} tokens")
        dev.append(canonical(rec))
    dev_sha = write_lines(out / "dev.jsonl", (dumps_line(r) for r in dev))

    manifest = {
        "schema": SCHEMA, "record_format": "canonical_sft_v1", "task": "wikidyk", "arm": ARM,
        "model": MODEL, "revision": REVISION, "chat_template_sha256": ser.template_sha,
        "chat_template_used": False, "max_length": MAX_LENGTH,
        "splits": {"train": {"path": "train.jsonl", "records": len(train_lines), "sha256": train_sha,
                             "by_kind": {k: dict(v) for k, v in sorted(kinds.items())}},
                   "dev": {"path": "dev.jsonl", "records": len(dev), "sha256": dev_sha}},
        "excluded": {"heldout_qa": len(heldout_order), "quarantined_train_qa": len(quarantined)},
        "teacher": {"model": TEACHER, "revision": TEACHER_REVISION},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"train": manifest["splits"]["train"], "dev": manifest["splits"]["dev"]}, sort_keys=True),
          flush=True)


if __name__ == "__main__":
    main()
