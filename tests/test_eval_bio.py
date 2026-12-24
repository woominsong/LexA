"""Bio scoring and normalization on synthetic predictions."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(ROOT / "scripts/eval"))

ATTRS = ["birth_city", "birth_date", "company", "major", "university", "company_city"]


def write_bio_predictions(out):
    rng = random.Random(11)
    rows = []
    for person in range(8192):
        task = "qa:seen" if person < 4096 else "qa:heldout"
        pid = person if person < 4096 else 50000 + person - 4096
        p = 0.9 if task == "qa:seen" else 0.6
        for a in ATTRS:
            rows.append(dict(id=f"bio:{pid}:{a}", task=task, attribute=a, individual_id=pid,
                             exact_match=rng.random() < p, hit_cap=rng.random() < 0.01))
    protocol = {"panel_sha256": "0" * 64, "shards": 2}
    for s in range(2):
        part = rows[s::2]
        (out / f"predictions-{s}.jsonl").write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in part))
        (out / f"complete-{s}.json").write_text(json.dumps(dict(completed=len(part), protocol=protocol)))


def test_bio_score_is_byte_identical(tmp_path):
    import hashlib
    write_bio_predictions(tmp_path)
    subprocess.run([sys.executable, str(ROOT / "scripts/eval/bio_score.py"), str(tmp_path), "2"],
                   check=True, capture_output=True)
    golden = json.loads((FIXTURES / "bio_score_golden.json").read_text())
    raw = (tmp_path / "scores.json").read_bytes()
    assert json.loads(raw) == golden["scores"]
    assert hashlib.sha256(raw).hexdigest() == golden["scores_sha256"]


@pytest.mark.parametrize("prediction, reference, equal", [
    ("Paris.", "paris", True),
    ("  The   Beatles!", "the beatles", True),
    ("1st of May, 1990", "1st of May 1990", True),
    ("New-York", "New York", False),
    ("Université", "université", True),
    ("", "x", False),
])
def test_normalize_answer(prediction, reference, equal):
    from metrics import exact_match, normalize_answer
    assert (normalize_answer(prediction) == normalize_answer(reference)) is equal
    assert exact_match(prediction, [reference, "unrelated"]) is equal
