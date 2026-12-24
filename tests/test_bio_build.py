"""Bio population builder on a 200-person population, against golden hashes of the reported builder.

Needs the composition-bound generator at the pinned commit and a Qwen3-0.6B-Base tokenizer
snapshot; set LEXA_BIO_SOURCE and LEXA_BIO_TOKENIZER to run it (CPU, about a minute).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = os.environ.get("LEXA_BIO_SOURCE")
TOKENIZER = os.environ.get("LEXA_BIO_TOKENIZER")
GOLDEN = {
    "train.jsonl": "9d63c4216967f7338a7460f2578098dd81c9dce3fc7d0b6b09c5337f3bdb7657",
    "dev.jsonl": "96a69a292b41efde3b8d165cac5cc037fb621f0f522aa87a51b54bdb23626689",
    "probe.jsonl": "52abcaaf4809cef6ba2426df6583d2b32364055c96ce59ddcdea3699c359f834",
}


@pytest.mark.skipif(not (SOURCE and TOKENIZER), reason="set LEXA_BIO_SOURCE and LEXA_BIO_TOKENIZER")
def test_population_200_matches_reported_builder(tmp_path):
    out = tmp_path / "population"
    subprocess.run([sys.executable, str(ROOT / "scripts/data/bio/build_population.py"), "--source", SOURCE,
                    "--individuals", "200", "--output", str(out), "--tokenizer", TOKENIZER],
                   check=True, capture_output=True)
    for name, sha in GOLDEN.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha, name
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["scale"]["individuals"] == 200
    assert manifest["splits"]["train"]["records"] == 1600
