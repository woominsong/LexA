"""WikiDYK data pipeline against golden values produced by the code used for the paper.

The tokenizer-dependent tests need the Qwen/Qwen2.5-1.5B snapshot directory (revision
8faed761...) in LEXA_QWEN25_TOKENIZER; the full-pipeline hash test also needs the released
WikiDYK JSON in LEXA_WIKIDYK_SOURCE (CPU, about five minutes).
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "scripts/data/wikidyk"
sys.path.insert(0, str(DATA))
GOLDEN = json.loads((ROOT / "tests/fixtures/wikidyk_golden.json").read_text())
TOKENIZER = os.environ.get("LEXA_QWEN25_TOKENIZER")
SOURCE = os.environ.get("LEXA_WIKIDYK_SOURCE")

import split  # noqa: E402
import teacher_generate as T  # noqa: E402
import validate as V  # noqa: E402
import wikidyk_common as C  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plain(value):
    return json.loads(json.dumps(value))


def test_text_helpers():
    texts = ["that the Eiffel Tower is 330 m tall?", "thatcher was ... ?", "  A cat, the dog! "]
    assert [C.official_fact_text(t) for t in texts] == GOLDEN["official_fact_text"]
    assert [C.normalize(t) for t in texts + ["The Answer: An apple."]] == GOLDEN["normalize"]
    assert [C.references(p) for p in (None, " x ", ["a", " ", None, 3])] == GOLDEN["references"]


def test_split_on_fixture():
    assert split.rank(42, "case:abc") == GOLDEN["rank"]
    pairs = split.near_pairs([frozenset("a b c d".split()), frozenset("x y".split())],
                             [frozenset("a b c".split()), frozenset("a b c d e".split()),
                              frozenset("x y z".split())], 0.6)
    assert _plain(pairs) == GOLDEN["near_pairs"]
    fx = GOLDEN["split_fixture"]
    result = split.compute_split(fx["raw"], set(fx["protected"]), fx["params"])
    assert result["heldout_ids"] == fx["heldout_ids"]
    assert result["heldout_groups"] == fx["heldout_groups"]
    assert _plain(result["counts"]) == fx["counts"]
    assert result["overlap_checks"] == fx["overlap_checks"]


def test_training_view_drops_eval():
    view = C.training_view(GOLDEN["split_fixture"]["raw"])
    assert all("eval" not in d for d in view)
    _, prompts = split.extract_items(view)
    assert not any(prompts.values())


def test_validators():
    fact, q, a = GOLDEN["fact"], GOLDEN["question"], GOLDEN["answer"]
    assert [V.check_rewrite_choice(fact, c) for c in GOLDEN["rewrite_choices"]] == GOLDEN["rewrite_checks"]
    assert [V.check_explanation_choice(fact, q, a, c)
            for c in GOLDEN["explanation_choices"]] == GOLDEN["explanation_checks"]
    assert [V.check_explanation_choice(fact, q, a, c, V.REPAIR_SOURCE_REF)
            for c in GOLDEN["explanation_choices"]] == GOLDEN["explanation_checks_repair_rule"]


def test_teacher_requests():
    assert T.PROMPT_SHA256 == GOLDEN["prompt_sha256_v2"]
    fact = {"case_id": "c1", "fact_id": "wdk:fact:c1", "text": GOLDEN["fact"]}
    item = {"qa_id": "wdk:qa:c1:0", "case_id": "c1", "split": "heldout", "question": GOLDEN["question"],
            "answer": GOLDEN["answer"]}
    built = [T.rewrite_request(fact), T.explain_request(item, fact, attempt=2)]
    assert [{**r, "request_sha256": T.request_sha(r)} for r in built] == GOLDEN["requests"]


def test_teacher_rejects_eval_fields(tmp_path):
    facts = tmp_path / "facts.jsonl"
    qa = tmp_path / "qa.jsonl"
    facts.write_text(json.dumps({"fact_id": "wdk:fact:c1", "case_id": "c1", "source_index": 0, "year": "2024",
                                 "text": "x"}) + "\n")
    row = {"qa_id": "wdk:qa:c1:0", "case_id": "c1", "fact_id": "wdk:fact:c1", "source_index": 0,
           "generated_qa_index": 0, "question": "q", "answer": "a", "references": ["a"], "year": "2024",
           "split": "train"}
    qa.write_text(json.dumps(row) + "\n")
    T.load_inputs(facts, qa)
    qa.write_text(json.dumps({**row, "eval": {"reliability": {"prompt": "q2"}}}) + "\n")
    with pytest.raises(AssertionError):
        T.load_inputs(facts, qa)


@pytest.mark.skipif(not TOKENIZER, reason="set LEXA_QWEN25_TOKENIZER")
def test_serializer_and_rendering():
    ser, tok = C.load_serializer(TOKENIZER)
    want = GOLDEN["serializer"]
    assert ser.template_sha == want["template_sha"]
    assert _plain(ser.fact("machine learning can be used to recognize rock fractures")) == want["fact"]
    assert _plain(ser.qa("Who founded Acme?", "Ann Lee")) == want["qa"]
    assert _plain(ser.qa("What is it?", ":colon answer")) == want["qa_merge"]
    stream = _load("wikidyk_build_stream", DATA / "build_stream.py")
    got = [stream.render_qa(ser, tok, GOLDEN["question"], GOLDEN["answer"], e)
           for e in ("Ann Lee founded Acme in 2001.", None)]
    assert _plain(got) == GOLDEN["render_qa"]


@pytest.mark.skipif(not (TOKENIZER and SOURCE), reason="set LEXA_QWEN25_TOKENIZER and LEXA_WIKIDYK_SOURCE")
def test_deterministic_pipeline_hashes(tmp_path):
    def run(script, *args):
        subprocess.run([sys.executable, str(DATA / script), *map(str, args)], check=True, capture_output=True)

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    run("build_base.py", "--source", SOURCE, "--model-path", TOKENIZER, "--output", tmp_path / "base")
    assert sha(tmp_path / "base/train.jsonl") == C.BASE_TRAIN_SHA256
    assert sha(tmp_path / "base/eval/full.jsonl") == (
        "37dcafea31f7a81b3be6ea4d1107df65524bb8e2e3fafa5d4d7c603fc5f55636")
    run("split.py", "--source", SOURCE, "--base", tmp_path / "base", "--out", tmp_path / "split")
    run("prepare_inputs.py", "--source", SOURCE, "--base", tmp_path / "base", "--split",
        tmp_path / "split/split.json", "--out", tmp_path / "inputs")
    assert sha(tmp_path / "inputs/facts.jsonl") == (
        "876f1e152d6e8e52bd30305dea635953ebe0e951cf558b2be1bf32e85e862b0a")
    assert sha(tmp_path / "inputs/qa.jsonl") == (
        "5206bb4adc8b0cbb157db8673649643c5bb8c2dd3beefbda4705ac4c9ca33b5b")


def test_selection_and_cache_integrity(tmp_path):
    from argparse import Namespace
    from check_responses import check
    (tmp_path / "inputs").mkdir()

    args = Namespace(facts=tmp_path / "inputs/facts.jsonl", qa=tmp_path / "inputs/qa.jsonl",
                     responses=tmp_path / "teacher", rewrites_per_fact=4, out=tmp_path / "selection")
    fact = dict(fact_id="wdk:fact:c1", case_id="c1", text=GOLDEN["fact"], source_index=0, year="2024")
    args.facts.write_text(json.dumps(fact) + "\n")
    items = [dict(qa_id=f"wdk:qa:c1:{i}", generated_qa_index=i, split=split_name,
                  question=GOLDEN["question"], answer=GOLDEN["answer"], references=[GOLDEN["answer"]],
                  case_id="c1", fact_id=fact["fact_id"], source_index=0, year="2024")
             for i, split_name in enumerate(["train", "train", "heldout"])]
    args.qa.write_text("".join(json.dumps(q) + "\n" for q in items))
    inputs = T.load_inputs(args.facts, args.qa)
    for stage in T.TRAIN_CHAIN + T.HELDOUT_CHAIN:
        rows = []
        for req in T.stage_requests(args.responses, stage, *inputs):
            if req["id"].startswith("rw:"):
                choice = GOLDEN["rewrite_choices"][0]
            else:
                i = int(req["id"][-1])
                choice = GOLDEN["explanation_choices"][[5, 6, 0][i]]
            rows.append(dict(ok=True, id=req["id"], request_sha256=T.request_sha(req),
                             stage=stage, model=T.TEACHER, revision=T.TEACHER_REVISION,
                             meta=req["meta"], params=req["params"], choices=[choice]))
        path = args.responses / stage / "responses.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    check(tmp_path)
    V.command_select(args)
    selected = C.read_jsonl(args.out / "explanations.jsonl")
    assert [(r["status"], r["attempts"]) for r in selected] == [
        ("unsupported", 1), ("fallback", 3), ("accepted", 1)]
    assert len(C.read_jsonl(args.out / "rewrites.jsonl")) == 2
    assert len(C.read_jsonl(args.out / "quarantine.jsonl")) == 1
    path = args.responses / T.TRAIN_CHAIN[0] / "responses.jsonl"
    rows = C.read_jsonl(path)
    for damaged in [rows[1:], rows + rows[:1], [dict(rows[0], request_sha256="other"), *rows[1:]],
                    [dict(rows[0], revision="wrong"), *rows[1:]]]:
        path.write_text("".join(json.dumps(r) + "\n" for r in damaged))
        with pytest.raises(ValueError):
            check(tmp_path)
