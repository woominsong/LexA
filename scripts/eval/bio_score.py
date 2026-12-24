"""Score a Bio full-QA evaluation: exact match per stratum and attribute, person-level bootstrap.

Reads ``predictions-{s}.jsonl`` and ``complete-{s}.json`` of every shard (all shards must share
one protocol). For each stratum (``qa:seen`` then ``qa:heldout``) the score is the mean over
individuals of their six-question accuracy (equal to item-level exact match, since every
individual has six questions). The 95% interval resamples individuals: 10 x 100 bootstrap
replicates from ``numpy.random.default_rng(20261010)``, consumed by ``qa:seen`` first and then
``qa:heldout``, so the held-out interval depends on that order. The reported Bio number is
``metrics["qa:heldout"].exact_match``.

Usage: bio_score.py EVAL_DIR SHARDS
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

POPULATIONS = (8192, 16384, 33332, 100000)
BOOTSTRAP_SEED = 20261010


def main():
    out, shards = Path(sys.argv[1]), int(sys.argv[2])
    rows, protocol = [], None
    for s in range(shards):
        current = json.loads((out / f"complete-{s}.json").read_text())["protocol"]
        if protocol is None:
            protocol = current
        else:
            assert protocol == current, "shards were produced under different protocols"
        rows.extend(json.loads(line) for line in (out / f"predictions-{s}.jsonl").open())
    expected = sum(json.loads((out / f"complete-{s}.json").read_text())["completed"] for s in range(shards))
    assert expected in [n * 6 for n in POPULATIONS]
    assert len(rows) == expected and len({r["id"] for r in rows}) == expected
    result = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for task in ["qa:seen", "qa:heldout"]:
        part = [r for r in rows if r["task"] == task]
        assert len(part) == expected // 2
        persons = collections.defaultdict(list)
        for r in part:
            persons[r["individual_id"]].append(float(r["exact_match"]))
        assert len(persons) == expected // 12 and all(len(x) == 6 for x in persons.values())
        means = np.array([np.mean(x) for _, x in sorted(persons.items())])
        boots = []
        for _ in range(10):
            boots.extend(means[rng.integers(0, len(means), size=(100, len(means)))].mean(axis=1).tolist())
        result[task] = dict(
            records=len(part), individuals=len(persons), exact_match=float(means.mean()),
            entity_bootstrap_95=list(np.quantile(boots, [.025, .975])),
            hit_cap_count=sum(r["hit_cap"] for r in part),
            per_attribute={attr: dict(records=len(rs), exact_match=sum(r["exact_match"] for r in rs) / len(rs),
                                      hit_cap_count=sum(r["hit_cap"] for r in rs))
                           for attr in sorted({r["attribute"] for r in part})
                           for rs in [[r for r in part if r["attribute"] == attr]]})
    (out / "scores.json").write_text(json.dumps(dict(
        complete=True, protocol=protocol,
        scope=f"Full{expected // 6}individuals,sixattributes,seen/heldout separately",
        metrics=result, bootstrap=dict(unit="individual", replicates=1000, seed=BOOTSTRAP_SEED)), indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
