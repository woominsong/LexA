#!/usr/bin/env python3
"""Final-answer scoring of WikiDYK generations (CPU).

Input: a directory of ``predictions.shard-*.jsonl`` written by ``wikidyk_evaluate.py`` (raw
greedy generations, prompt excluded) and the evaluation file they cover (``eval/full.jsonl``).

Parser ``final-marker-v1``: the answer is the text after the LAST exact
``### Final answer:`` (case- and spacing-sensitive), stripped. A missing marker or an empty
answer is a format failure and scores zero on every span metric. The explanation is never
scored.

Per item, on the extracted span:
  match          case-sensitive reference substring (any reference); the reported metric
  norm_em        normalized exact match (WikiDYK ``normalize_answer``; any reference)
  norm_substring normalized reference substring of the normalized span (any reference)
  token_f1       normalized token F1, best reference
  rougeL_f1      ROUGE-L F1 on normalized tokens, best reference
On the raw whole generation (reported separately, never mixed with the above):
  raw_match, raw_norm_substring
Also: format_ok, hit_cap (no EOS within the cap), generated_tokens.

Aggregates: per category; ``acquisition_macro`` = unweighted mean of reliability, generality,
paraphrase and portability; ``primary_macro`` adds locality; locality is also reported weighted
per distinct question. ``--paired label=dir`` adds a paired bootstrap that resamples fact
(case) ids: 2000 draws, numpy ``default_rng(42)``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import string

PARSER_VERSION = "final-marker-v1"
MARKER = "### Final answer:"
PRIMARY = ("reliability", "generality", "paraphrase", "portability", "locality")
ACQUISITION = ("reliability", "generality", "paraphrase", "portability")
SPAN_METRICS = ("match", "norm_em", "norm_substring", "token_f1", "rougeL_f1")
RAW_METRICS = ("raw_match", "raw_norm_substring")
METRICS = SPAN_METRICS + RAW_METRICS + ("format_ok",)
SCHEMA = "lexa.qra_scores.v1"


def require(condition, message):
    if not condition:
        raise SystemExit(f"qra_score: {message}")


def parse_final_answer(text: str) -> dict:
    if text is None or MARKER not in text:
        return {"answer": None, "format_ok": False}
    answer = text.rsplit(MARKER, 1)[1].strip()
    if not answer:
        return {"answer": None, "format_ok": False}
    return {"answer": answer, "format_ok": True}


def normalize_answer(text: str) -> str:
    """WikiDYK ``normalize_answer``: lower case, drop punctuation and articles."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, truth: str) -> float:
    predicted, gold = normalize_answer(prediction).split(), normalize_answer(truth).split()
    common = Counter(predicted) & Counter(gold)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(predicted), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def lcs(a, b):
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def rouge_l_f1(prediction, truth):
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    common = lcs(p, t)
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


def item_scores(raw, refs):
    parsed = parse_final_answer(raw)
    span = parsed["answer"]
    out = {"format_ok": float(parsed["format_ok"])}
    if span is None:
        out.update({m: 0.0 for m in SPAN_METRICS})
    else:
        norm_span = normalize_answer(span)
        out["match"] = float(any(ref in span for ref in refs))
        out["norm_em"] = float(any(norm_span == normalize_answer(ref) for ref in refs))
        out["norm_substring"] = float(any(normalize_answer(ref) and normalize_answer(ref) in norm_span
                                          for ref in refs))
        out["token_f1"] = max(token_f1(span, ref) for ref in refs)
        out["rougeL_f1"] = max(rouge_l_f1(span, ref) for ref in refs)
    norm_raw = normalize_answer(raw or "")
    out["raw_match"] = float(any(ref in (raw or "") for ref in refs))
    out["raw_norm_substring"] = float(any(normalize_answer(ref) and normalize_answer(ref) in norm_raw
                                          for ref in refs))
    return out, span


def load_eval(path):
    rows = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                require(r["id"] not in rows, "Duplicate evaluation id")
                rows[r["id"]] = r
    return rows


def load_predictions(directory, expected):
    rows = {}
    for path in sorted(Path(directory).glob("predictions.shard-*.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn last line of a killed job; the item is reported missing below
            require(r["id"] in expected and r["id"] not in rows, "Unknown or duplicate prediction id")
            rows[r["id"]] = r
    missing = set(expected) - set(rows)
    require(not missing, f"{directory}: {len(missing)} items missing (incomplete predictions)")
    return {i: rows[i] for i in expected}


def score_directory(directory, eval_rows):
    predictions = load_predictions(directory, eval_rows)
    items = {}
    for i, r in eval_rows.items():
        p = predictions[i]
        scores, span = item_scores(p["prediction"], r["references"])
        items[i] = {"task": r["task"], "case_id": (r.get("metadata") or {}).get("case_id", i),
                    "question_key": hashlib.sha256(json.dumps(r["prompt_ids"]).encode()).hexdigest()[:16],
                    "scores": scores, "span": span, "hit_cap": bool(p.get("hit_cap")),
                    "generated_tokens": int(p.get("generated_tokens", 0)),
                    "overlap_exact": p.get("overlap_exact"), "primary": p.get("primary")}
    return items


def summarize(items):
    by_task = defaultdict(list)
    for item in items.values():
        by_task[item["task"]].append(item)
    per = {}
    for task, rows in sorted(by_task.items()):
        n = len(rows)
        per[task] = {"count": n,
                     **{m: 100 * sum(r["scores"][m] for r in rows) / n for m in METRICS},
                     "format_failure_rate": 100 * sum(1 - r["scores"]["format_ok"] for r in rows) / n,
                     "cap_hit_rate": 100 * sum(r["hit_cap"] for r in rows) / n,
                     "mean_generated_tokens": sum(r["generated_tokens"] for r in rows) / n}
        if task == "locality":
            questions = defaultdict(list)
            for r in rows:
                questions[r["question_key"]].append(r)
            per[task]["distinct_questions"] = len(questions)
            per[task]["question_weighted"] = {
                m: 100 * sum(sum(x["scores"][m] for x in q) / len(q) for q in questions.values())
                / len(questions) for m in METRICS}
    out = {"per_task": per}
    for macro, tasks in (("acquisition_macro", ACQUISITION), ("primary_macro", PRIMARY)):
        if all(t in per for t in tasks):
            out[macro] = {m: sum(per[t][m] for t in tasks) / len(tasks) for m in METRICS}
    return out


def bootstrap(a, b, *, samples=2000, seed=42):
    """Paired a - b, resampling case ids (clustered by fact); every metric and macro."""
    import numpy as np
    shared = sorted(set(a) & set(b))
    require(len(shared) == len(a) == len(b), "paired bootstrap needs identical item sets")
    cases = sorted({a[i]["case_id"] for i in shared})
    case_index = {c: k for k, c in enumerate(cases)}
    tasks = sorted({a[i]["task"] for i in shared})
    task_index = {t: k for k, t in enumerate(tasks)}
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(cases), [1 / len(cases)] * len(cases), size=samples)
    result = {"samples": samples, "seed": seed, "cluster": "case_id", "cases": len(cases), "metrics": {}}
    for metric in METRICS:
        sums = np.zeros((len(cases), len(tasks)))
        counts = np.zeros((len(cases), len(tasks)))
        for i in shared:
            k = (case_index[a[i]["case_id"]], task_index[a[i]["task"]])
            sums[k] += a[i]["scores"][metric] - b[i]["scores"][metric]
            counts[k] += 1
        num, den = weights @ sums, weights @ counts
        with np.errstate(invalid="ignore", divide="ignore"):
            per = 100 * num / den
        observed = 100 * sums.sum(0) / counts.sum(0)
        out = {}
        for t, k in task_index.items():
            dist = per[:, k][np.isfinite(per[:, k])]
            out[t] = {"difference": float(observed[k]),
                      "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))]}
        for macro, members in (("acquisition_macro", ACQUISITION), ("primary_macro", PRIMARY)):
            if all(t in task_index for t in members):
                cols = [task_index[t] for t in members]
                dist = per[:, cols].mean(1)
                dist = dist[np.isfinite(dist)]
                out[macro] = {"difference": float(observed[cols].mean()),
                              "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))]}
        result["metrics"][metric] = out
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="directory of predictions.shard-*.jsonl")
    ap.add_argument("--data", required=True, help="evaluation JSONL the predictions cover")
    ap.add_argument("--label", required=True)
    ap.add_argument("--paired", nargs="*", default=[], help="label=predictions-dir pairs")
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    ap.add_argument("--output", required=True, help="scores.json")
    ap.add_argument("--items-output", default=None, help="per-item JSONL (span, scores); input of ci_wikidyk.py")
    args = ap.parse_args()
    eval_rows = load_eval(args.data)
    items = score_directory(args.predictions, eval_rows)
    result = {"schema": SCHEMA, "label": args.label, "parser": PARSER_VERSION,
              "data": {"path": str(Path(args.data).resolve()), "items": len(eval_rows)},
              "predictions": str(Path(args.predictions).resolve()),
              "all_items": summarize(items)}
    disjoint = {i: v for i, v in items.items() if not v.get("overlap_exact")}
    if len(disjoint) != len(items):
        result["overlap_disjoint"] = summarize(disjoint)
    result["paired"] = {}
    for spec in args.paired:
        name, directory = spec.split("=", 1)
        other = score_directory(directory, eval_rows)
        result["paired"][name] = {"all_items": bootstrap(items, other, samples=args.bootstrap_samples)}
    Path(args.output).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    if args.items_output:
        with open(args.items_output, "w") as handle:
            for i, v in items.items():
                handle.write(json.dumps({"id": i, **v}, ensure_ascii=False) + "\n")
    s = result["all_items"]
    print(json.dumps({"label": args.label, "items": len(items),
                      "acquisition_match": (s.get("acquisition_macro") or {}).get("match"),
                      "tasks": {t: round(v["token_f1"], 2) for t, v in s["per_task"].items()}}))


if __name__ == "__main__":
    main()
