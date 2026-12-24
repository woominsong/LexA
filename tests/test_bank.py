"""Bank mining (TF-IDF L, frequency F, random R) and hashed addressing on a tiny stream.

Golden values were computed with the miner that produced the reported banks, on the same
fixture: vocabulary and statistics hashes per (capacity, selector), plus hash-bank coverage.
"""
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((Path(__file__).parent / "fixtures/bank_golden.json").read_text())
ROWS = 151700


def map_artifact():
    from lexa.token_canonical import SCHEMA
    values = [i - 1 if 30 <= i < 120 and i % 3 == 1 else i for i in range(ROWS)]
    sha = hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
    record = {"version": "token-canonical-lower-ws-v1", "rows": ROWS,
              "preserved_special_ids": list(range(151643, 151700)),
              "stats": {"changed_ids": sum(v != i for i, v in enumerate(values))}, "map_sha256": sha}
    return {"schema": SCHEMA, "record": record, "map": values}


def records():
    rng = random.Random(7)
    out = []
    for i in range(60):
        n = rng.randint(5, 25)
        ids = [rng.choice(range(0, 280)) if rng.random() > 0.05 else rng.choice(range(151643, 151653))
               for _ in range(n)]
        r = {"id": f"r{i}", "input_ids": ids, "labels": [-100] * 2 + ids[2:], "route_mask": [True] * n,
             "metadata": {"stratum": "bio:train", "individual_id": i % 17}}
        out.append(r)
        if i % 9 == 0:
            out.append(dict(r, id=f"r{i}-dup"))
    return out


@pytest.fixture(scope="module")
def stream(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "src"))
    d = tmp_path_factory.mktemp("stream")
    with (d / "train.jsonl").open("w") as f:
        for r in records():
            f.write(json.dumps(r) + "\n")
    sha = hashlib.sha256((d / "train.jsonl").read_bytes()).hexdigest()
    (d / "manifest.json").write_text(json.dumps({"splits": {"train": {"sha256": sha}}}))
    (d / "map.json").write_text(json.dumps(map_artifact()))
    return d


def run(script, *args):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True, env=env,
                   capture_output=True)


def identity(bank, key):
    return hashlib.sha256(json.dumps(bank[key], sort_keys=True).encode()).hexdigest()


def test_selectors_match_golden(stream):
    out = stream / "banks"
    run("scripts/bank/mine.py", "--train", stream / "train.jsonl", "--manifest", stream / "manifest.json",
        "--capacity", 5, 40, 1000, "--selector", "L", "F", "R", "--vocab-size", ROWS,
        "--token-map", stream / "map.json", "--boundary-token-ids", 151645, 151646, "--output-dir", out)
    for k in (5, 40, 1000):
        for s in "LFR":
            bank = json.loads((out / f"k{k}-o3-{s}.json").read_text())
            golden = GOLDEN[f"k{k}-{s}"]
            assert bank["entries"] == golden["entries"]
            assert identity(bank, "vocabulary") == golden["vocabulary"], (k, s)
            assert identity(bank, "statistics") == golden["statistics"], (k, s)
    stats = json.loads((out / "statistics.json").read_text())
    for key, value in GOLDEN["statistics"].items():
        assert stats[key] == value, key
    large = json.loads((out / "k1000-o3-L.json").read_text())["vocabulary"]["keys"]
    assert json.loads((out / "k40-o3-L.json").read_text())["vocabulary"]["keys"] == large[:40]


def test_hash_bank_matches_golden(stream):
    out = stream / "hash.json"
    run("scripts/bank/hash_bank.py", "--train", stream / "train.jsonl", "--manifest", stream / "manifest.json",
        "--token-map", stream / "map.json", "--capacity", 1000, "--vocab-size", ROWS, "--output", out)
    bank = json.loads(out.read_text())
    golden = GOLDEN["hash1000"]
    assert bank["hash_addressing_binding"]["spec_sha256"] == golden["spec_sha256"]
    assert bank["entries"] == golden["rows"]
    stats = bank["statistics"]
    assert (stats["input_tokens"], stats["covered_tokens"], stats["coverage"]) == (
        golden["input_tokens"], golden["covered_tokens"], golden["coverage"])


def test_paper_hash_spec():
    sys.path.insert(0, str(ROOT / "src"))
    from lexa import hash_routing as hr
    spec = hr.build_spec(32768, seed=42, layer_id=0, max_order=3, token_bound=151936, exclude_token_min=151643)
    assert spec["rows"] == 32703
    assert hr.spec_sha256(spec) == GOLDEN["hash32768_spec_sha256"]
