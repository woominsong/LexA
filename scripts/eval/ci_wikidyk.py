#!/usr/bin/env python3
"""Fact-cluster bootstrap confidence intervals for the WikiDYK acquisition scores (CPU).

``stats``: reduce one scored run (``qra_score.py`` output: ``items.jsonl`` + ``scores.json``)
to per-fact sufficient statistics: for each ``case_id``, the number of correct ``match`` items
and the number of items in each acquisition category. Written as ``<arm>.json.gz``.

``bootstrap``: resample the 12,290 facts with replacement (multinomial weights, 5000 draws,
numpy ``default_rng(42)``, drawn in batches of 100) jointly across categories and arms; in
every draw recompute each category accuracy as a ratio and their unweighted mean. Reported
interval: observed estimate +/- 1.96 bootstrap SE (``ddof=1``), with percentile intervals
alongside. The weights do not depend on the arms, so an arm's interval is the same whichever
other arms are passed. ``--paired A:B`` adds the difference A - B of the averages over the
same draws.

Paper tables (rank 16 then rank 32; LexA minus each baseline of its rank)::

    ci_wikidyk.py bootstrap --stats {lora16,bora16,smora16,moe16,lexa16,lora32,bora32,smora32,moe32,lexa32}.json.gz \\
        --paired lexa16:lora16 lexa16:bora16 lexa16:smora16 lexa16:moe16 \\
                 lexa32:lora32 lexa32:bora32 lexa32:smora32 lexa32:moe32 --output confidence.json
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

TASKS = ["reliability", "generality", "paraphrase", "portability"]
NAMES = TASKS + ["average"]
FULL_PANEL_ITEMS = 78449
CATEGORY_COUNTS = [12290, 11020, 12290, 8500]
DRAWS = 5000
SEED = 42
BATCH = 100


def command_stats(args) -> None:
    run = Path(args.scores_dir)
    score_bytes = (run / "scores.json").read_bytes()
    score = json.loads(score_bytes)
    digest = hashlib.sha256()
    cases, ids, total = {}, set(), 0
    with (run / "items.jsonl").open("rb") as handle:
        for raw in handle:
            digest.update(raw)
            r = json.loads(raw)
            total += 1
            assert r["id"] not in ids
            ids.add(r["id"])
            if r["task"] not in TASKS:
                continue
            j = TASKS.index(r["task"])
            v = r["scores"]["match"]
            assert v in (0, 1)
            counts = cases.setdefault(r["case_id"], [0] * 8)
            counts[j] += int(v)
            counts[j + 4] += 1
    assert total == FULL_PANEL_ITEMS, total
    out = {"arm": args.arm, "scores_sha256": hashlib.sha256(score_bytes).hexdigest(),
           "items_sha256": digest.hexdigest(), "full_panel_items": total, "tasks": TASKS, "metric": "match",
           "parser": score["parser"], "label": score["label"], "source_all_items": score["all_items"],
           "columns": ["correct_" + t for t in TASKS] + ["count_" + t for t in TASKS],
           "cases": [[k] + v for k, v in sorted(cases.items())]}
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(gzip.compress((json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n").encode(),
                                   mtime=0))
    print(args.arm, len(out["cases"]), "facts", flush=True)


def interval(value, samples):
    se = float(np.std(samples, ddof=1))
    half = 1.96 * se
    return dict(estimate=float(value), se=se, halfwidth95=half,
                normal95=[float(value - half), float(value + half)],
                percentile95=[float(x) for x in np.percentile(samples, [2.5, 97.5])])


def command_bootstrap(args) -> None:
    data, digests = [], {}
    for path in map(Path, args.stats):
        raw = path.read_bytes()
        digests[path.name] = hashlib.sha256(raw).hexdigest()
        d = json.loads(gzip.decompress(raw))
        assert d["tasks"] == TASKS and d["full_panel_items"] == FULL_PANEL_ITEMS
        data.append(d)
    arms = [d["arm"] for d in data]
    assert len(set(arms)) == len(arms), "duplicate arm names"
    ids = [r[0] for r in data[0]["cases"]]
    counts = np.array([r[5:] for r in data[0]["cases"]], dtype=float)
    assert counts.sum(0).tolist() == CATEGORY_COUNTS
    sums, observed = [], []
    for d in data:
        assert [r[0] for r in d["cases"]] == ids
        arr = np.array([r[1:] for r in d["cases"]], dtype=float)
        assert np.array_equal(arr[:, 4:], counts)
        assert np.all((arr[:, :4] >= 0) & (arr[:, :4] <= counts))
        total = 100 * arr[:, :4].sum(0) / counts.sum(0)
        source = d["source_all_items"]
        assert np.allclose(total, [source["per_task"][t]["match"] for t in TASKS], atol=1e-10, rtol=0)
        assert abs(total.mean() - source["acquisition_macro"]["match"]) < 1e-10
        sums.append(arr[:, :4])
        observed.append(np.r_[total, total.mean()])
    sums = np.concatenate(sums, axis=1)
    rng = np.random.default_rng(SEED)
    boot = np.empty((DRAWS, len(arms), 5))
    for start in range(0, DRAWS, BATCH):
        weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=min(BATCH, DRAWS - start))
        denom = weights @ counts
        assert np.all(denom > 0)
        values = 100 * (weights @ sums).reshape(-1, len(arms), 4) / denom[:, None, :]
        boot[start:start + len(weights), :, :4] = values
        boot[start:start + len(weights), :, 4] = values.mean(2)

    result = dict(method="fact-cluster bootstrap; observed estimate +/- 1.96 bootstrap SE",
                  draws=DRAWS, seed=SEED, facts=len(ids), numpy_version=np.__version__,
                  units="percentage points",
                  scope="evaluation-sample uncertainty conditional on each fixed checkpoint; "
                        "not training-seed variation",
                  input_sha256=dict(sorted(digests.items())), arms={}, paired_differences={})
    for j, key in enumerate(arms):
        result["arms"][key] = {name: interval(observed[j][k], boot[:, j, k]) for k, name in enumerate(NAMES)}
        a = result["arms"][key]["average"]
        print(f"{key:8s} {a['estimate']:.2f} +/- {a['halfwidth95']:.2f}; percentile {a['percentile95']}")
    for spec in args.paired:
        left, right = spec.split(":")
        i, j = arms.index(left), arms.index(right)
        result["paired_differences"][f"{left}-minus-{right}"] = interval(
            observed[i][4] - observed[j][4], boot[:, i, 4] - boot[:, j, 4])
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--scores-dir", required=True, help="directory holding items.jsonl and scores.json")
    s.add_argument("--arm", required=True, help="arm name, e.g. lexa16")
    s.add_argument("--output", required=True, help="<arm>.json.gz")
    b = sub.add_parser("bootstrap")
    b.add_argument("--stats", nargs="+", required=True, help="<arm>.json.gz files, in reporting order")
    b.add_argument("--paired", nargs="*", default=[], help="A:B pairs (difference A - B of the averages)")
    b.add_argument("--output", default="confidence.json")
    args = parser.parse_args()
    if args.command == "stats":
        command_stats(args)
    else:
        command_bootstrap(args)


if __name__ == "__main__":
    main()
