#!/usr/bin/env python3
"""Teacher inputs: ``facts.jsonl`` and ``qa.jsonl`` (CPU).

* facts: ``official_fact_text(fact)`` of every released entry (the text ``build_base.py``
  serializes), in release order.
* qa: every well-formed released training ``generated_qas`` entry with its base-stream id
  ``wdk:qa:<case>:<k>``, question, answer string and ``split`` = ``heldout`` for the 512
  ids of ``split.json``, else ``train``. Each id must be a base-stream QA record whose first
  reference equals the answer.

Only the training fields of the release are read (``wikidyk_common.TRAINING_FIELDS``); the
official ``eval`` entries are dropped before anything is extracted, so no evaluation question
or answer can reach the teacher.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from split import SPLIT_VERSION, extract_items
from wikidyk_common import (BASE_TRAIN_SHA256, dumps_line, load_source, official_fact_text,
                            require, sha_file, sha_json, training_view, write_lines)

HELDOUT_IDS_SHA256 = "b8958647ef288146babea2a1bdc041d076516706d8070ffcf7bbee6e42fc4058"
FACTS = 12290
QA = 52103
HELDOUT = 512


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--base", default="data/wikidyk/base", help="build_base.py output directory")
    parser.add_argument("--split", default="data/wikidyk/split/split.json")
    parser.add_argument("--out", default="data/wikidyk/inputs")
    args = parser.parse_args()
    raw = training_view(load_source(args.source))
    train_path = Path(args.base) / "train.jsonl"
    require(sha_file(train_path) == BASE_TRAIN_SHA256, f"{train_path} differs from the pinned base stream")
    split = json.loads(Path(args.split).read_text())
    require(split["version"] == SPLIT_VERSION and sha_json(split["heldout_ids"]) == HELDOUT_IDS_SHA256,
            "split.json is not the pinned held-out split")
    heldout = set(split["heldout_ids"])

    records = {}
    with train_path.open() as handle:
        for line in handle:
            r = json.loads(line)
            records[r["id"]] = r

    facts = []
    for ordinal, datum in enumerate(raw):
        case = str(datum["case_id"])
        fid = f"wdk:fact:{case}"
        rec = records[fid]
        require(rec["source_index"] == ordinal, f"{fid}: release order differs from the base stream")
        facts.append({"fact_id": fid, "case_id": case, "source_index": ordinal,
                      "year": rec["metadata"]["year"], "text": official_fact_text(str(datum["fact"]))})
    items, eval_prompts = extract_items(raw)
    assert not any(eval_prompts.values())
    qa = []
    for item in items:
        rec = records.get(item["qa_id"])
        require(rec is not None and rec["metadata"]["kind"] == "qa", f"{item['qa_id']} is not a base QA record")
        require(rec["references"][0] == item["answer"], f"{item['qa_id']}: answer differs from the base stream")
        qa.append({"qa_id": item["qa_id"], "case_id": item["case_id"], "fact_id": f"wdk:fact:{item['case_id']}",
                   "source_index": item["source_index"], "generated_qa_index": item["generated_qa_index"],
                   "question": item["question"], "answer": item["answer"],
                   "references": rec["references"], "year": item["year"],
                   "split": "heldout" if item["qa_id"] in heldout else "train"})
    require(len(facts) == FACTS and len(qa) == QA, f"counts differ: {len(facts)} facts, {len(qa)} QA")
    require(sum(q["split"] == "heldout" for q in qa) == HELDOUT, "held-out count differs")
    require(sum(1 for r in records.values() if r["metadata"]["kind"] == "qa") == len(qa),
            "base-stream QA count differs")

    out = Path(args.out)
    hashes = {"facts.jsonl": write_lines(out / "facts.jsonl", (dumps_line(f) for f in facts)),
              "qa.jsonl": write_lines(out / "qa.jsonl", (dumps_line(q) for q in qa))}
    print(json.dumps({"facts": len(facts), "qa": len(qa), "sha256": hashes}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
