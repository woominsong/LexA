#!/usr/bin/env python3
"""Held-out QA split of the released WikiDYK training questions (512 rows, seed 42).

The held-out rows become the validation file ``dev.jsonl`` of the training stream
(``build_stream.py``); they are removed from training. Only released training
``generated_qas`` are candidates; the official ``eval`` entries are read solely to keep
test-adjacent questions out of the held-out set.

1. Every well-formed released generated QA is an item ``wdk:qa:<case>:<k>`` (the
   ``build_base.py`` record id); a list-valued answer resolves to its first entry.
2. Question groups are connected components of: normalized-equal questions (any case);
   same-case questions whose content-word Jaccard >= ``--within-case-jaccard`` or whose
   normalized answers are equal; any-case questions with Jaccard >= ``--cross-case-jaccard``.
3. An item is test-adjacent when its normalized question equals an official eval prompt, or
   its Jaccard with a same-case eval prompt >= ``--eval-same-case-jaccard``, or with any eval
   prompt >= ``--eval-any-case-jaccard``.
4. An eligible group lies in one case, has <= ``--max-group-size`` members, has no
   test-adjacent member and no protected QA (the 256 QA records sampled with seed 42 as
   training-loss probes, which stay in training), and leaves >= ``--min-case-train-qa`` QA
   of its case in training.
5. ``--heldout`` rows are split equally over the release years; inside a year, months are
   visited round-robin and cases in ``sha256(version:seed:key)`` rank order, at most one
   whole group per case, taken only if it fits the remaining quota.

Deterministic: no RNG state except the probe sample of step 4, only sha256 ranks.
Writes ``<out>/split.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from wikidyk_common import (BASE_TRAIN_SHA256, SOURCE_SHA256, load_source, normalize, require,
                            sha_file, sha_json, sha_text)

# The version string is part of every rank key; changing it changes the split.
SPLIT_VERSION = "wikidyk-qa-split-v1"
SPLIT_SCHEMA = "lexa.wikidyk_qa_split.v1"
PROBES_PER_KIND = 256
PROBE_SEED = 42

DEFAULTS = {"heldout": 512, "seed": 42, "within_case_jaccard": 0.5, "cross_case_jaccard": 0.8,
            "eval_same_case_jaccard": 0.6, "eval_any_case_jaccard": 0.8, "max_group_size": 3,
            "min_case_train_qa": 2}

STOPWORDS = frozenset("""a an the of in on at to for from by with and or but is are was were be been being
do does did what which who whom whose when where why how that this these those it its as into about
than then there their they he she his her him i you we our your not no s""".split())


def rank(seed: int, key: str) -> str:
    """Deterministic, order-free ranking key."""
    return sha_text(f"{SPLIT_VERSION}:{seed}:{key}")


def content_words(text: str) -> frozenset:
    return frozenset(w for w in normalize(text).split() if w not in STOPWORDS)


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def near_pairs(left: list, right: list, threshold: float, *, self_join: bool = False):
    """All (i, j, J) with Jaccard(left[i], right[j]) >= threshold, exactly (prefix filtering).

    If J >= t then |A & B| >= t |A|, so at most floor((1 - t) |A|) words of A are missing from B
    and any floor((1 - t) |A|) + 1 words of A contain one shared word. ``right`` is indexed on
    every word, so probing that prefix (rarest first, for speed) finds every qualifying pair.
    """
    df = Counter(w for s in right for w in s)
    index = defaultdict(list)
    for j, words in enumerate(right):
        for w in words:
            index[w].append(j)
    found = []
    for i, words in enumerate(left):
        if not words:
            continue
        prefix = sorted(words, key=lambda w: (df.get(w, 0), w))[:int((1 - threshold) * len(words)) + 1]
        candidates = set()
        for w in prefix:
            candidates.update(index.get(w, ()))
        for j in sorted(candidates):
            if self_join and j <= i:
                continue
            value = jaccard(words, right[j])
            if value >= threshold:
                found.append((i, j, value))
    return found


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def extract_items(raw: list) -> tuple[list, dict]:
    """Released training QA items and official eval prompts per case (empty without ``eval``)."""
    items, eval_prompts = [], {}
    for ordinal, datum in enumerate(raw):
        case = str(datum["case_id"])
        prompts = []
        for category, entry in (datum.get("eval") or {}).items():
            text = str(entry.get("prompt", "")).strip() if isinstance(entry, dict) else ""
            if text:
                prompts.append({"category": category, "prompt": text})
        eval_prompts[case] = prompts
        for index, qa in enumerate(datum.get("generated_qas") or []):
            if not (isinstance(qa, dict) and "question" in qa and "answer" in qa):
                continue
            answer = qa["answer"]
            answer = answer if isinstance(answer, str) else str(list(answer)[0])
            items.append({"qa_id": f"wdk:qa:{case}:{index}", "case_id": case, "source_index": ordinal,
                          "generated_qa_index": index, "question": str(qa["question"]),
                          "answer": answer, "year": str(datum.get("year", "")),
                          "month": str(datum.get("month", "")), "date": str(datum.get("date", ""))})
    return items, eval_prompts


def build_groups(items: list, params: dict) -> tuple[list, dict]:
    """Question-group id per item, plus link statistics."""
    n = len(items)
    uf = UnionFind(n)
    links = Counter()
    by_norm = defaultdict(list)
    for i, item in enumerate(items):
        by_norm[normalize(item["question"])].append(i)
    for members in by_norm.values():
        for j in members[1:]:
            uf.union(members[0], j)
            links["normalized_question_equal"] += 1
    words = [content_words(item["question"]) for item in items]
    by_case = defaultdict(list)
    for i, item in enumerate(items):
        by_case[item["case_id"]].append(i)
    for members in by_case.values():
        for x, i in enumerate(members):
            for j in members[x + 1:]:
                ans_i, ans_j = normalize(items[i]["answer"]), normalize(items[j]["answer"])
                if ans_i and ans_i == ans_j:
                    uf.union(i, j)
                    links["same_case_answer_equal"] += 1
                elif jaccard(words[i], words[j]) >= params["within_case_jaccard"]:
                    uf.union(i, j)
                    links["same_case_question_jaccard"] += 1
    for i, j, _ in near_pairs(words, words, params["cross_case_jaccard"], self_join=True):
        if items[i]["case_id"] != items[j]["case_id"]:
            uf.union(i, j)
            links["cross_case_question_jaccard"] += 1
    root_members = defaultdict(list)
    for i in range(n):
        root_members[uf.find(i)].append(i)
    group_of = [None] * n
    for members in root_members.values():
        name = "qg:" + min(items[i]["qa_id"] for i in members)
        for i in members:
            group_of[i] = name
    return group_of, dict(links)


def test_adjacency(items: list, eval_prompts: dict, params: dict) -> list:
    """Per item: the reasons it may never be held out (empty list: not test-adjacent)."""
    flat = [(case, p["category"], p["prompt"]) for case, prompts in eval_prompts.items() for p in prompts]
    eval_norm = {normalize(prompt) for _, _, prompt in flat}
    eval_words = [content_words(prompt) for _, _, prompt in flat]
    words = [content_words(item["question"]) for item in items]
    reasons = [[] for _ in items]
    for i, item in enumerate(items):
        if item["question"].strip() in {p["prompt"] for p in eval_prompts.get(item["case_id"], [])}:
            reasons[i].append("exact_same_case_eval_prompt")
        if normalize(item["question"]) in eval_norm:
            reasons[i].append("normalized_equal_eval_prompt")
        same = [content_words(p["prompt"]) for p in eval_prompts.get(item["case_id"], [])]
        if any(jaccard(words[i], w) >= params["eval_same_case_jaccard"] for w in same):
            reasons[i].append("same_case_eval_jaccard")
    for i, _, _ in near_pairs(words, eval_words, params["eval_any_case_jaccard"]):
        if "any_case_eval_jaccard" not in reasons[i]:
            reasons[i].append("any_case_eval_jaccard")
    return reasons


def select_heldout(items: list, group_of: list, reasons: list, protected: set, params: dict):
    """Whole question groups, year-balanced quota, month round-robin, one group per case."""
    seed = params["seed"]
    members = defaultdict(list)
    for i, group in enumerate(group_of):
        members[group].append(i)
    case_qa = Counter(item["case_id"] for item in items)
    ineligible = Counter()
    eligible_by_case = defaultdict(list)
    for group, idx in members.items():
        cases = {items[i]["case_id"] for i in idx}
        if len(cases) != 1:
            ineligible["spans_cases"] += 1
            continue
        if len(idx) > params["max_group_size"]:
            ineligible["too_large"] += 1
            continue
        if any(reasons[i] for i in idx):
            ineligible["test_adjacent"] += 1
            continue
        if any(items[i]["qa_id"] in protected for i in idx):
            ineligible["holds_train_probe"] += 1
            continue
        case = next(iter(cases))
        if case_qa[case] - len(idx) < params["min_case_train_qa"]:
            ineligible["case_would_keep_too_few_qa"] += 1
            continue
        eligible_by_case[case].append(group)
    years = sorted({item["year"] for item in items})
    base, extra = divmod(params["heldout"], len(years))
    quota = {year: base + (1 if k < extra else 0) for k, year in enumerate(years)}
    case_year, case_month = {}, {}
    for item in items:
        case_year[item["case_id"]] = item["year"]
        case_month[item["case_id"]] = item["month"]
    chosen = []
    shortfall = 0
    for year in years:
        months = defaultdict(list)
        for case in eligible_by_case:
            if case_year[case] == year:
                months[case_month[case]].append(case)
        queues = [sorted(cases, key=lambda c: rank(seed, "case:" + c))
                  for _, cases in sorted(months.items(), key=lambda kv: rank(seed, "month:" + kv[0]))]
        remaining = quota[year]
        position = 0
        while remaining > 0 and any(position < len(q) for q in queues):
            for queue in queues:
                if remaining == 0:
                    break
                if position >= len(queue):
                    continue
                case = queue[position]
                for group in sorted(eligible_by_case[case], key=lambda g: rank(seed, "group:" + g)):
                    size = len(members[group])
                    if size <= remaining:
                        chosen.append(group)
                        remaining -= size
                        break
            position += 1
        shortfall += remaining
    heldout_idx = sorted(i for group in chosen for i in members[group])
    return chosen, heldout_idx, {"quota_by_year": quota, "shortfall": shortfall,
                                 "eligible_groups": sum(len(v) for v in eligible_by_case.values()),
                                 "eligible_cases": len(eligible_by_case),
                                 "ineligible_groups": dict(ineligible)}


def compute_split(raw: list, protected_qa: set, params: dict) -> dict:
    items, eval_prompts = extract_items(raw)
    group_of, links = build_groups(items, params)
    reasons = test_adjacency(items, eval_prompts, params)
    chosen, heldout_idx, selection = select_heldout(items, group_of, reasons, protected_qa, params)
    heldout_set = set(heldout_idx)
    group_sizes = Counter(group_of)
    dev_groups = set(chosen)
    train_idx = [i for i in range(len(items)) if i not in heldout_set]
    # train/held-out overlaps; all zero except the declared source-level ones
    train_groups = {group_of[i] for i in train_idx}
    train_norm = {normalize(items[i]["question"]) for i in train_idx}
    words = [content_words(item["question"]) for item in items]
    dev_list = [items[i] for i in heldout_idx]
    near_dev_train = [(heldout_idx[a], train_idx[b], v) for a, b, v in near_pairs(
        [words[i] for i in heldout_idx], [words[i] for i in train_idx], params["cross_case_jaccard"])]
    flat_eval = [p["prompt"] for prompts in eval_prompts.values() for p in prompts]
    eval_norm = {normalize(p) for p in flat_eval}
    eval_exact = set(flat_eval)
    dev_cases = {item["case_id"] for item in dev_list}
    train_qa_by_case = defaultdict(list)
    for i in train_idx:
        train_qa_by_case[items[i]["case_id"]].append(items[i])
    answer_in_other_train_qa = 0
    for item in dev_list:
        answer = normalize(item["answer"])
        others = train_qa_by_case[item["case_id"]]
        if answer and any(answer in normalize(o["answer"]) or answer in normalize(o["question"])
                          for o in others):
            answer_in_other_train_qa += 1
    max_same_case_eval = []
    for item in dev_list:
        same = [content_words(p["prompt"]) for p in eval_prompts.get(item["case_id"], [])]
        max_same_case_eval.append(max((jaccard(content_words(item["question"]), w) for w in same), default=0.0))
    heldout_rows = []
    for i in heldout_idx:
        item = items[i]
        heldout_rows.append({**{k: item[k] for k in ("qa_id", "case_id", "source_index", "generated_qa_index",
                                                       "year", "month", "date", "question", "answer")},
                             "question_group": group_of[i], "group_size": group_sizes[group_of[i]]})
    ids = [row["qa_id"] for row in heldout_rows]
    overlap = {
        "exact_qa_id_overlap_dev_train": len(set(ids) & {items[i]["qa_id"] for i in train_idx}),
        "question_group_overlap_dev_train": len(dev_groups & train_groups),
        "normalized_question_overlap_dev_train": sum(normalize(r["question"]) in train_norm for r in heldout_rows),
        "near_paraphrase_pairs_dev_train": len(near_dev_train),
        "near_paraphrase_threshold": params["cross_case_jaccard"],
        "official_eval_exact_prompt_overlap": sum(r["question"].strip() in eval_exact for r in heldout_rows),
        "official_eval_normalized_prompt_overlap": sum(normalize(r["question"]) in eval_norm
                                                       for r in heldout_rows),
        "dev_rows_derived_from_eval_fields": 0,
        "max_same_case_eval_jaccard": round(max(max_same_case_eval, default=0.0), 4),
        "source_level_overlap": {
            "dev_cases": len(dev_cases),
            "dev_cases_fact_in_train": len(dev_cases),
            "dev_cases_with_other_qa_in_train": sum(1 for c in dev_cases if train_qa_by_case[c]),
            "dev_rows_answer_in_same_case_train_qa_text": answer_in_other_train_qa},
    }
    return {
        "schema": SPLIT_SCHEMA, "version": SPLIT_VERSION, "params": params,
        "counts": {"released_qa": len(items), "cases": len({i["case_id"] for i in items}),
                   "question_groups": len(group_sizes),
                   "multi_member_groups": sum(1 for v in group_sizes.values() if v > 1),
                   "group_size_histogram": dict(sorted(Counter(group_sizes.values()).items())),
                   "links": links,
                   "test_adjacent_items": sum(1 for r in reasons if r),
                   "test_adjacent_reasons": dict(Counter(x for r in reasons for x in r)),
                   "heldout_rows": len(heldout_rows), "heldout_groups": len(chosen),
                   "heldout_cases": len(dev_cases),
                   "heldout_group_sizes": dict(sorted(Counter(r["group_size"] for r in heldout_rows).items())),
                   "heldout_by_year": dict(sorted(Counter(r["year"] for r in heldout_rows).items())),
                   "heldout_by_month": dict(sorted(Counter(r["month"] for r in heldout_rows).items())),
                   "train_qa_after_split": len(train_idx),
                   **selection},
        "overlap_checks": overlap,
        "heldout_ids": ids, "heldout_ids_sha256": sha_json(ids),
        "heldout_groups": sorted(chosen),
        "heldout": heldout_rows,
    }


def protected_qa_ids(records: list) -> set:
    """The QA half of the seed-42 training-loss probe sample (256 facts, then 256 QA)."""
    rng = random.Random(PROBE_SEED)
    facts = sorted(r["id"] for r in records if r["metadata"]["kind"] == "fact")
    qas = sorted(r["id"] for r in records if r["metadata"]["kind"] == "qa")
    rng.sample(facts, PROBES_PER_KIND)
    return set(rng.sample(qas, PROBES_PER_KIND))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="the pinned WikiDYK release JSON")
    parser.add_argument("--base", default="data/wikidyk/base", help="build_base.py output directory")
    parser.add_argument("--out", default="data/wikidyk/split")
    for key, value in DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    raw = load_source(args.source)
    train_path = Path(args.base) / "train.jsonl"
    require(sha_file(train_path) == BASE_TRAIN_SHA256, f"{train_path} differs from the pinned base stream")
    with train_path.open() as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    params = {k: getattr(args, k) for k in DEFAULTS}
    split = compute_split(raw, protected_qa_ids(records), params)
    qa_ids = {r["id"] for r in records if r["metadata"]["kind"] == "qa"}
    missing = [i for i in split["heldout_ids"] if i not in qa_ids]
    require(not missing, f"held-out ids absent from the base stream: {missing[:3]}")
    require(split["counts"]["released_qa"] == len(qa_ids), "released QA count differs from the base stream")
    split["source"] = {"sha256": SOURCE_SHA256, "base_train_sha256": BASE_TRAIN_SHA256}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "split.json.partial"
    tmp.write_text(json.dumps(split, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.rename(out / "split.json")
    print(json.dumps({"split": str(out / "split.json"), "heldout_ids_sha256": split["heldout_ids_sha256"],
                      "counts": split["counts"], "overlap_checks": split["overlap_checks"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
