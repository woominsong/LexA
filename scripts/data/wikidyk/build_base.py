#!/usr/bin/env python3
"""Build the base WikiDYK training stream and the official evaluation file.

Outputs under ``--output``:

* ``train.jsonl``: one record per released fact (``wdk:fact:<case>``) and one per released
  ``generated_qas`` entry (``wdk:qa:<case>:<k>``), in release order, each exactly once
  (serialization: ``wikidyk_common.py``). A list-valued answer trains on its first entry.
* ``eval/full.jsonl``: every usable official ``eval`` entry (``wdk:eval:<category>:<case>``)
  with the standalone generation prompt ``question + "\\nAnswer:"`` (``prompt_ids``), its
  references and stop id, plus overlap flags against the training questions.
* ``manifest.json``: hashes and counts.

``train.jsonl`` is the input of ``split.py`` and ``prepare_inputs.py``; ``eval/full.jsonl``
is the evaluation file of ``scripts/eval/wikidyk_evaluate.py`` and ``qra_score.py``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from wikidyk_common import (EOS_ID, MODEL, PRIMARY, PROMPT_TEMPLATE, REVISION, SOURCE_DATASET,
                            SOURCE_FILENAME, SOURCE_REVISION, SOURCE_SHA256, SUPPLEMENTARY,
                            dumps_line, load_serializer, load_source, normalize,
                            official_fact_text, references, require, write_lines)

SCHEMA = "lexa.wikidyk_base.v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help=f"{SOURCE_FILENAME} from {SOURCE_DATASET}")
    parser.add_argument("--model-path", required=True,
                        help=f"the {MODEL} snapshot directory at {REVISION}")
    parser.add_argument("--output", default="data/wikidyk/base")
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    raw = load_source(args.source)
    serializer, _ = load_serializer(args.model_path)
    case_ids = [str(datum["case_id"]) for datum in raw]
    require(len(set(case_ids)) == len(case_ids), "case_id is not unique in the release")

    train: list[dict] = []
    question_owner: dict[str, list[str]] = defaultdict(list)
    question_norm_owner: dict[str, list[str]] = defaultdict(list)
    for ordinal, datum in enumerate(raw):
        case = case_ids[ordinal]
        group = f"wdk:case:{case}"
        common = {"case_id": case, "individual_id": ordinal, "year": str(datum.get("year", ""))}
        text = official_fact_text(str(datum.get("fact", "")))
        require(bool(text), f"{case}: fact is empty after the transform")
        ids, labels = serializer.fact(text)
        train.append({"id": f"wdk:fact:{case}", "group_id": group, "task": "fact:train",
                      "split": "train", "source_index": ordinal, "prompt_format": "wikidyk_fact_eos",
                      "enable_thinking": False, "references": [],
                      "input_ids": ids, "labels": labels, "route_mask": [True] * len(ids),
                      "metadata": serializer.metadata(ids, labels, "fact:train",
                                                      {**common, "kind": "fact"})})
        generated = datum.get("generated_qas")
        require(isinstance(generated, list) and generated, f"{case}: no generated_qas list")
        for index, qa in enumerate(generated):
            if not (isinstance(qa, dict) and "question" in qa and "answer" in qa):
                continue
            question = str(qa["question"])
            answer = qa["answer"]
            answers = [answer] if isinstance(answer, str) else [str(a) for a in answer]
            require(bool(answers) and bool(answers[0].strip()) and question.strip(),
                    f"{case}: generated QA {index} has an empty question or answer")
            ids, labels, extra = serializer.qa(question, answers[0])
            train.append({"id": f"wdk:qa:{case}:{index}", "group_id": group, "task": "qa:train",
                          "split": "train", "source_index": ordinal,
                          "prompt_format": "wikidyk_answer_cue_eos", "enable_thinking": False,
                          "references": answers, "selected_reference": 0,
                          "input_ids": ids, "labels": labels, "route_mask": [True] * len(ids),
                          "metadata": serializer.metadata(ids, labels, "qa:train",
                                                          {**common, "kind": "qa",
                                                           "generated_qa_index": index, **extra})})
            question_owner[question].append(case)
            question_norm_owner[normalize(question)].append(case)
    ids_seen = [r["id"] for r in train]
    require(len(set(ids_seen)) == len(ids_seen), "training record ids are not unique")
    over = [r["id"] for r in train if len(r["input_ids"]) > args.max_length]
    require(not over, f"{len(over)} records exceed --max-length {args.max_length}: {over[:3]}")

    eval_rows: list[dict] = []
    usable = Counter()
    for ordinal, datum in enumerate(raw):
        case = case_ids[ordinal]
        for category, entry in (datum.get("eval") or {}).items():
            require(category in PRIMARY + SUPPLEMENTARY, f"unknown eval category {category}")
            prompt_text = str(entry.get("prompt", "")).strip() if isinstance(entry, dict) else ""
            refs = references(entry.get("answer")) if isinstance(entry, dict) else []
            if not prompt_text or not refs:
                continue
            usable[category] += 1
            exact = prompt_text in question_owner
            normed = normalize(prompt_text) in question_norm_owner
            same_case = case in question_owner.get(prompt_text, [])
            cue = PROMPT_TEMPLATE.format(input_str=prompt_text)
            prompt_ids = serializer.encode(cue)
            ids, labels, extra = serializer.qa(prompt_text, refs[0])
            eval_rows.append({
                "id": f"wdk:eval:{category}:{case}", "group_id": f"wdk:case:{case}",
                "task": category, "split": "test", "source_index": ordinal,
                "prompt_text": cue, "prompt_ids": prompt_ids, "references": refs,
                "generation_stop_ids": [EOS_ID],
                "input_ids": ids, "labels": labels, "route_mask": [True] * len(ids),
                "metadata": serializer.metadata(ids, labels, f"testdiag:{category}", {
                    "case_id": case, "individual_id": ordinal, "category": category,
                    "primary": category in PRIMARY, "year": str(datum.get("year", "")),
                    "overlap_exact_train_question": exact,
                    "overlap_normalized_train_question": normed,
                    "overlap_exact_same_case": same_case,
                    "nll_reference": "first reference + EOS, joint tokenization", **extra})})
    eval_ids = [r["id"] for r in eval_rows]
    require(len(set(eval_ids)) == len(eval_ids), "evaluation ids are not unique")

    output = Path(args.output)
    train_sha = write_lines(output / "train.jsonl", (dumps_line(r) for r in train))
    full_sha = write_lines(output / "eval" / "full.jsonl", (dumps_line(r) for r in eval_rows))
    kinds = Counter(r["metadata"]["kind"] for r in train)
    manifest = {
        "schema": SCHEMA, "model": MODEL, "revision": REVISION,
        "chat_template_sha256": serializer.template_sha, "max_length": args.max_length,
        "source": {"dataset": SOURCE_DATASET, "revision": SOURCE_REVISION,
                   "filename": SOURCE_FILENAME, "sha256": SOURCE_SHA256, "entries": len(raw)},
        "splits": {"train": {"path": "train.jsonl", "records": len(train), "sha256": train_sha,
                             "by_kind": dict(sorted(kinds.items()))}},
        "evaluation": {"path": "eval/full.jsonl", "records": len(eval_rows), "sha256": full_sha,
                       "usable_by_category": dict(sorted(usable.items()))},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"train": manifest["splits"]["train"], "evaluation": manifest["evaluation"]},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
