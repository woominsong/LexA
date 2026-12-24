"""WikiDYK scorer, confidence intervals and evaluator I/O against golden values produced by the
code used for the paper (CPU)."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/eval"))
GOLDEN = json.loads((ROOT / "tests/fixtures/wikidyk_golden.json").read_text())

import qra_score as Q  # noqa: E402
import wikidyk_evaluate as E  # noqa: E402


def _plain(value):
    return json.loads(json.dumps(value))


def _close(got, expected, path=""):
    """Equal, except that floats may differ in the last bits (Python 3.12 changed float ``sum``)."""
    if isinstance(expected, dict):
        assert isinstance(got, dict) and set(got) == set(expected), path
        for key in expected:
            _close(got[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, list):
        assert isinstance(got, list) and len(got) == len(expected), path
        for i, (a, b) in enumerate(zip(got, expected)):
            _close(a, b, f"{path}/{i}")
    elif isinstance(expected, float):
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-12), path
    else:
        assert got == expected, path


def test_final_marker_parser():
    assert Q.PARSER_VERSION == GOLDEN["qra_constants"]["parser"]
    for fixture in GOLDEN["marker_fixtures"]:
        assert Q.parse_final_answer(fixture["text"]) == fixture["expect"], fixture["name"]


def test_item_scores():
    raws = [" Ann Lee founded Acme.\n### Final answer: Ann Lee", "### Final answer: ann lee!", "Ann Lee",
            "### Final answer:  ", "x\n### Final answer: Bob\n### Final answer: The Ann Lee Group"]
    assert _plain([list(Q.item_scores(r, ["Ann Lee", "A. Lee"])) for r in raws]) == GOLDEN["item_scores"]


def test_summary_and_paired_bootstrap():
    items, other = GOLDEN["summary_items"], GOLDEN["summary_other"]
    _close(_plain(Q.summarize(items)), GOLDEN["summary"])
    _close(_plain(Q.bootstrap(items, other, samples=200)), GOLDEN["bootstrap"])


def _write_stats(path, arm, correct):
    """Synthetic sufficient statistics with the full-panel category counts."""
    counts = [[1, int(i < 11020), 1, int(i < 8500)] for i in range(12290)]
    cases = [[f"c{i:05d}"] + [min(c, int(f(i))) for c, f in zip(row, correct)] + row
             for i, row in enumerate(counts)]
    totals = np.array([r[1:5] for r in cases], float).sum(0) * 100 / np.array(counts, float).sum(0)
    per_task = {t: {"match": float(v)} for t, v in zip(["reliability", "generality", "paraphrase", "portability"],
                                                       totals)}
    payload = {"arm": arm, "tasks": ["reliability", "generality", "paraphrase", "portability"],
               "full_panel_items": 78449, "cases": cases,
               "source_all_items": {"per_task": per_task, "acquisition_macro": {"match": float(totals.mean())}}}
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))


def test_ci_bootstrap_is_per_arm_and_paired(tmp_path):
    _write_stats(tmp_path / "a.json.gz", "a", [lambda i: i % 3 == 0, lambda i: i % 2, lambda i: i % 5 < 2,
                                                lambda i: i % 7 == 0])
    _write_stats(tmp_path / "b.json.gz", "b", [lambda i: i % 2, lambda i: i % 3 == 0, lambda i: i % 4 == 0,
                                                lambda i: i % 5 == 0])
    script = ROOT / "scripts/eval/ci_wikidyk.py"
    both, alone = tmp_path / "both.json", tmp_path / "alone.json"
    subprocess.run([sys.executable, str(script), "bootstrap", "--stats", str(tmp_path / "a.json.gz"),
                    str(tmp_path / "b.json.gz"), "--paired", "a:b", "--output", str(both)],
                   check=True, capture_output=True)
    subprocess.run([sys.executable, str(script), "bootstrap", "--stats", str(tmp_path / "a.json.gz"),
                    "--output", str(alone)], check=True, capture_output=True)
    both, alone = json.loads(both.read_text()), json.loads(alone.read_text())
    assert both["arms"]["a"] == alone["arms"]["a"]
    diff = both["paired_differences"]["a-minus-b"]
    est = both["arms"]["a"]["average"]["estimate"] - both["arms"]["b"]["average"]["estimate"]
    assert abs(diff["estimate"] - est) < 1e-12
    assert both["draws"] == 5000 and both["seed"] == 42 and both["facts"] == 12290


def test_prediction_row_and_torn_tail(tmp_path):
    record = {"id": "wdk:eval:reliability:c1", "task": "reliability", "references": ["Ann Lee"],
              "prompt_ids": [1, 2, 3],
              "metadata": {"case_id": "c1", "primary": True, "overlap_exact_train_question": False,
                           "overlap_normalized_train_question": True, "first_answer_token_straddles": False}}
    row = E.prediction_row(record, [5, 6, E.EOS_ID], True, lambda ids: " ".join(map(str, ids)), 4, 1.23456, "x")
    assert row["prediction"] == "5 6" and row["generated_tokens"] == 3 and row["stopped_on_eos"]
    assert not row["hit_cap"] and row["prompt_tokens"] == 3 and row["batch_seconds"] == 1.235
    capped = E.prediction_row(record, list(range(E.MAX_NEW_TOKENS)), False, str, 1, 0.0, "x")
    assert capped["hit_cap"] and capped["generated_tokens"] == E.MAX_NEW_TOKENS
    path = tmp_path / "predictions.shard-0-of-1.jsonl"
    path.write_bytes(b'{"id": "a"}\n{"id": "b"')
    E.repair_torn_tail(path)
    assert path.read_bytes() == b'{"id": "a"}\n'
    path.write_bytes(b'{"id": "a"}\n{"id": "b"}')
    E.repair_torn_tail(path)
    assert path.read_bytes() == b'{"id": "a"}\n{"id": "b"}\n'


def test_reject_stale_output_and_duplicate_predictions(tmp_path):
    E.check_output(tmp_path, {"checkpoint": "first"})
    with pytest.raises(SystemExit):
        E.check_output(tmp_path, {"checkpoint": "second"})
    path = tmp_path / "predictions.shard-0-of-1.jsonl"
    path.write_text('{"id": "a"}\n' * 2)
    with pytest.raises(SystemExit):
        Q.load_predictions(tmp_path, {"a": {}})
