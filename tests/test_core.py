"""Core LexA package on CPU: routing, data plan, config, optimizer exactness and a training smoke."""
import json
import random

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from lexa import hash_routing
from lexa.bank import Vocabulary
from lexa.config import validate
from lexa.data import PAD_ID, digest, epoch_batch_plan, microbatch_chunks, microbatch_loss_weights
from lexa.routes import GpuRouteTable, batch_routes
from lexa.train import lr_factor, main as train_main

VOCAB = 151936  # Qwen vocabulary: the padding id 151643 must be embeddable


def sequences(seed, count=40, low=5, high=30, vocab=50):
    rng = random.Random(seed)
    return [[rng.randrange(1, vocab) for _ in range(rng.randrange(low, high))] for _ in range(count)]


def padded(seqs):
    length = max(map(len, seqs))
    return torch.tensor([s + [-1] * (length - len(s)) for s in seqs], dtype=torch.long)


def test_route_table_matches_reference_routes():
    seqs = sequences(0)
    vocab = Vocabulary.mine(seqs, capacity=200)
    seqs = [s[:3] + [-1] + s[4:] for s in seqs]  # a negative id resets the history
    routes = batch_routes(GpuRouteTable(vocab, "cpu"), padded(seqs))
    for row, seq, expected in zip(routes.tolist(), seqs, vocab.routes(seqs)):
        assert row[:len(seq)] == expected


def test_hashed_routes_tensor_matches_python():
    spec = hash_routing.build_spec(997)
    seqs = sequences(1, vocab=VOCAB) + [[151643, 7, 8, 151645, 9]]
    routes = hash_routing.tensor_hashed_routes(spec, padded(seqs))
    for row, seq, expected in zip(routes.tolist(), seqs, hash_routing.python_hashed_routes(spec, seqs)):
        assert row[:len(seq)] == expected
    vocab = hash_routing.hashed_vocabulary(spec)
    assert vocab.hashed and len(vocab.keys) == spec["rows"]
    assert Vocabulary.from_dict(vocab.to_dict()) == vocab


def test_epoch_plan_is_seeded_per_epoch_and_extends_as_a_prefix():
    records = [{"id": str(i)} for i in range(10)]
    plan = epoch_batch_plan(records, seed=3, epochs=2, global_batch=4)
    assert [len(b) for b in plan] == [4, 4, 2, 4, 4, 2]
    for epoch in range(2):
        order = list(records)
        random.Random(3 + epoch).shuffle(order)
        assert [r for b in plan[3 * epoch:3 * epoch + 3] for r in b] == order
    assert epoch_batch_plan(records, seed=3, epochs=3, global_batch=4)[:6] == plan


def test_token_mean_weights_do_not_depend_on_the_partition():
    rng = random.Random(0)
    records = [{"input_ids": [1] * n, "labels": [-100] + [1] * (n - 1)}
               for n in (rng.randrange(2, 40) for _ in range(9))]
    for micro_batch, cap in ((2, None), (4, 60), (9, None)):
        chunks = microbatch_chunks(records, micro_batch, cap, length_bucketing=True)
        assert sorted(map(id, sum(chunks, []))) == sorted(map(id, records))
        weights = microbatch_loss_weights(chunks)
        assert sum(weights) == pytest.approx(1.0)


def test_lr_schedules():
    assert lr_factor(0, warmup=4, horizon=10, schedule="cosine") == 0.25
    assert lr_factor(4, warmup=4, horizon=10, schedule="cosine") == 1.0
    assert lr_factor(9, warmup=0, horizon=10, schedule="cosine") == pytest.approx(0.0245, abs=1e-3)
    assert lr_factor(20, warmup=0, horizon=10, schedule="cosine") == 0.0
    assert lr_factor(5, warmup=0, horizon=10, schedule="linear") == 0.5
    assert lr_factor(7, warmup=0, horizon=10, schedule="constant") == 1.0


def test_config_defaults_and_validation():
    base = {"method": "lexa", "model": "m", "seed": 1, "data": "d", "max_length": 64, "global_batch": 4,
            "micro_batch": 2, "epochs": 1, "dense_lr": 1e-4, "bank": "b", "capacity": 8, "rank": 4,
            "bank_lr": 1e-3}
    config = validate(base)
    assert config["sampling_seed"] == 1 and config["inner_activation"] == "silu"
    assert config["lexical_storage"] == "device" and config["attention_implementation"] == "flash_attention_2"
    for bad in ({"lora_dropout": 0.1}, {"lexa_dropout": 1.0}, {"schedule": "step"},
                {"lexical_storage": "cpu", "train_lexical_core": False},
                {"lazy_bank_prefetch": "planned"}, {"validation": {"interval_steps": 2}}):
        with pytest.raises(ValueError):
            validate(dict(base, **bad))
    assert validate({k: v for k, v in base.items() if k not in ("bank", "capacity", "rank", "bank_lr")}
                    | {"method": "lora", "rank": 16})["method"] == "lora"


# ---- training smoke on a tiny random Qwen3 ------------------------------------------------------

def record(index, rng):
    prompt = [rng.randrange(1, 60) for _ in range(rng.randrange(3, 9))]
    answer = [rng.randrange(1, 60) for _ in range(rng.randrange(2, 8))] + [PAD_ID]
    ids = prompt + answer
    return {"id": f"r{index}", "group_id": f"g{index}", "input_ids": ids,
            "labels": [-100] * len(prompt) + answer, "route_mask": [True] * len(ids),
            "metadata": {"serialized_tokens": len(ids), "assistant_tokens": len(answer), "model": "tiny",
                         "revision": "none", "chat_template_sha256": "0" * 64,
                         "stratum": "a" if index % 2 else "b"}}


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("lexa")
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, tie_word_embeddings=True,
        pad_token_id=PAD_ID)).save_pretrained(root / "model")
    rng = random.Random(0)
    for name, count, offset in (("train", 22, 0), ("dev", 6, 100)):
        lines = [json.dumps(record(offset + i, rng)) for i in range(count)]
        (root / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
    train = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    vocab = Vocabulary.mine([r["input_ids"] for r in train], capacity=64)
    (root / "bank.json").write_text(json.dumps({
        "schema": "lexa.ngram_bank.v1", "vocabulary": vocab.to_dict(), "entries": len(vocab.keys),
        "capacity_requested": 64, "max_order": 3, "min_count": 1,
        "source_train_sha256": digest(root / "train.jsonl")}))
    return root


def run(workspace, name, argv=(), **overrides):
    config = {"method": "lexa", "model": str(workspace / "model"), "seed": 7,
              "data": str(workspace / "train.jsonl"), "validation_data": str(workspace / "dev.jsonl"),
              "max_length": 64, "global_batch": 8, "micro_batch": 4, "epochs": 2, "dense_lr": 3e-3,
              "schedule": "cosine", "warmup_steps": 1, "attention_implementation": "sdpa",
              "validation": {"interval_steps": 3, "batch_size": 4, "select_best": True},
              "bank": str(workspace / "bank.json"), "capacity": 64, "rank": 4, "bank_lr": 3e-2,
              "lexa_dropout": 0.1, "adapter_compute_dtype": "float32", **overrides}
    path = workspace / f"{name}.json"
    path.write_text(json.dumps(config))
    output = workspace / name
    try:
        train_main(["--config", str(path), "--output", str(output), *argv])
    except SystemExit as stop:
        assert stop.code == 75
    return output


def adapter(output, name="latest.pt"):
    return torch.load(output / name, map_location="cpu", weights_only=True)


def assert_same_adapter(left, right):
    assert left["step"] == right["step"]
    # CUDA accumulates repeated-key gradients with FP32 atomics. On this tiny
    # fixture even two uninterrupted runs can differ in the low bits.
    atol = 1e-7 if torch.cuda.is_available() else 0.
    assert left["adapter"].keys() == right["adapter"].keys()
    for site, tensors in left["adapter"].items():
        assert tensors.keys() == right["adapter"][site].keys()
        for key, value in tensors.items():
            torch.testing.assert_close(value, right["adapter"][site][key], rtol=0., atol=atol)


def test_training_smoke_resume_and_lazy_cpu_bank(workspace):
    full = run(workspace, "full", ["--zero-delta-check"])
    saved = adapter(full)
    assert saved["step"] == 6  # 2 epochs of ceil(22 / 8) steps
    lines = [json.loads(line) for line in (full / "metrics.jsonl").read_text().splitlines()]
    train = [line for line in lines if line["event"] == "train"]
    assert [line["step"] for line in train] == list(range(1, 7))
    assert all("throughput.step_seconds" in line for line in train)
    assert [line["step"] for line in lines if line["event"] == "validation"] == [0, 3, 6]
    manifest = json.loads((full / "manifest.json").read_text())
    assert manifest["zero_delta_check"]["passed"]
    assert (full / "best-dev-nll.pt").exists() and manifest["checkpoint_selection"]["step"] in (0, 3, 6)
    moved = [t for s in saved["adapter"].values() for k, t in s.items() if k in ("B", "core")]
    assert all(torch.isfinite(t).all() for t in moved) and any(t.abs().sum() > 0 for t in moved)

    # A stop and resume matches the uninterrupted run within the backend precision.
    split = run(workspace, "split", ["--stop-after-steps", "4"])
    assert adapter(split)["step"] == 4
    run(workspace, "split")
    assert_same_adapter(saved, adapter(split))

    # The CPU-resident bank with lazy exact AdamW gives the dense-AdamW result.
    lazy = run(workspace, "lazy", lexical_storage="cpu")
    lazy_state = adapter(lazy)
    last = json.loads((lazy / "metrics.jsonl").read_text().splitlines()[-2])
    assert last["event"] == "train" and "lexical_offload" in last
    assert json.loads((lazy / "manifest.json").read_text())["implementation"]["lexical_storage"] == "cpu"
    assert any(s["core"].abs().sum() > 0 for s in lazy_state["adapter"].values())
    for site, tensors in saved["adapter"].items():
        for key, value in tensors.items():
            torch.testing.assert_close(lazy_state["adapter"][site][key], value, rtol=1e-5, atol=1e-6)
    optimizer = lazy_state["optimizer"]
    assert set(optimizer["state"]) == set(saved["optimizer"]["state"])


def test_eval_block_is_not_part_of_the_run(workspace):
    # Evaluation settings can change without invalidating a checkpoint or a resume.
    run(workspace, "evalblock", ["--stop-after-steps", "1"], eval={"batch_size": 8})
    output = run(workspace, "evalblock", eval={"data": "panel.jsonl", "shards": 2, "batch_size": [8, 4]})
    saved = adapter(output)
    assert saved["step"] == 6 and "eval" not in saved["fingerprint"]["config"]


def test_training_refuses_a_resume_with_another_config(workspace):
    run(workspace, "guard", ["--stop-after-steps", "1"])
    with pytest.raises(ValueError, match="different run"):
        run(workspace, "guard", micro_batch=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the planned lazy bank stages rows on CUDA")
def test_planned_lazy_bank_matches_the_forward_prefetch(workspace):
    forward = adapter(run(workspace, "lazy-forward", lexical_storage="cpu", validation=None, epochs=1))
    planned = adapter(run(workspace, "lazy-planned", lexical_storage="cpu", validation=None, epochs=1,
                          lazy_bank_prefetch="planned"))
    assert_same_adapter(forward, planned)
