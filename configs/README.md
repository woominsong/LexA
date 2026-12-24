# Selected paper experiments

These recipes cover the rank-16 LexA and LoRA comparisons on Bio and WikiDYK.
The table gives the original single-seed results as reference points. GPU reduction
order, batch composition and sampled teacher text can affect a rerun.

| Dataset | Configuration | Metric | Reference (%) |
| --- | --- | --- | ---: |
| Bio, 33,332 people | [LoRA](bio32k/lora-r16.json) | Held-out EM | 15.23 |
| Bio | [LexA 32K](bio32k/lexa-m32k.json) | Held-out EM | 61.51 |
| Bio | [LexA 64K](bio32k/lexa-m64k.json) | Held-out EM | 77.15 |
| Bio | [LexA 128K](bio32k/lexa-m128k.json) | Held-out EM | 88.76 |
| Bio | [LexA 256K](bio32k/lexa-m256k.json) | Held-out EM | 85.78 |
| WikiDYK | [LoRA](wikidyk/lora-r16.json) | Acquisition macro | 25.64 |
| WikiDYK | [LexA 256K](wikidyk/lexa-r16-m256k.json) | Acquisition macro | 33.63 |

The Bio 256K run is the additional masking reference. Figure 1 stops at 128K.
K denotes 1,024 bank keys. The comparisons hold rank fixed. LexA also trains
a bank and a shared vector per projection. The Bio configurations offload the bank
to CPU. The WikiDYK configuration keeps it on the GPU.

## Environment

Run from the repository root on Linux with Python 3.10, a BF16 CUDA GPU and
a CUDA 12.8 toolchain. The pinned Python version matters for Unicode normalization
in the token map. Each training run uses one GPU.

```bash
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip install -e . --no-deps
```

Use a fresh output directory per comparison. The trainer checks the configuration,
training stream, validation stream and bank before resuming from `latest.pt`.
The examples below evaluate the final snapshot. Validation does not select the checkpoint.

## Bio

`bio32k` is the configuration directory for 33,332 people. The builder downloads the
[pinned generator](https://github.com/ykrmm/composition-bound/tree/5f28cbf17fc2339039d26238a2f1fdc244683e09)
and checks the generated files against reference hashes.

```bash
set -e
export LEXA_BIO_TOKENIZER=$(python -c 'from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-0.6B-Base",
    revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    allow_patterns=["*.json", "*.txt", "*.jinja"]))')
bash scripts/data/bio/build.sh data/bio "$LEXA_BIO_TOKENIZER"

for arm in lora-r16 lexa-m128k; do
    cfg=configs/bio32k/$arm.json
    out=runs/bio32k/$arm
    python -m lexa.train --config "$cfg" --output "$out"
    for shard in 0 1; do
        python scripts/eval/bio_evaluate.py --config "$cfg" \
            --checkpoint "$out/snapshots/step-5210.pt" --output "$out/eval" --shard "$shard"
    done
    python scripts/eval/bio_score.py "$out/eval" 2
done
```

Add `lexa-m32k`, `lexa-m64k` or `lexa-m256k` to the same loop to run other capacities.
All people contribute five biographies. Only half contribute training QA.
The primary score is `100 × metrics["qa:heldout"].exact_match` in each
`eval/scores.json`. It averages six normalized exact matches per person over
16,666 people without QA supervision. Both arms learn the same four chat-token deltas.

## WikiDYK

Follow [WikiDYK augmentation](../scripts/data/wikidyk/README.md) once. Reuse the
same stream, validation set and evaluation file for both methods.

The reference configs specify 17,600 steps over ten epochs. The number of accepted
rewrites and QA pairs can change on regeneration. The following commands copy the
configs into the run directory, keeping ten epochs and adjusting snapshot steps
only when the number of batches changes. The checked-in configs stay unchanged.

```bash
set -e
python - <<'PY'
import json
import math
from pathlib import Path

root = Path("runs/wikidyk")
root.mkdir(parents=True, exist_ok=True)
train = json.loads(Path("data/wikidyk/stream/manifest.json").read_text())["splits"]["train"]
for source in Path("configs/wikidyk").glob("*.json"):
    cfg = json.loads(source.read_text())
    batches = math.ceil(train["records"] / cfg["global_batch"])
    cfg["steps"] = batches * cfg["epochs"]
    cfg["eval_snapshot_steps"] = [3 * batches, cfg["steps"]]
    (root / source.name).write_text(json.dumps(cfg, indent=2))
    print(source.name, cfg["steps"], train["sha256"])
PY

for arm in lora-r16 lexa-r16-m256k; do
    cfg=runs/wikidyk/$arm.json
    out=runs/wikidyk/$arm
    python -m lexa.train --config "$cfg" --output "$out"
    step=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["steps"])' "$cfg")
    python scripts/eval/wikidyk_evaluate.py --config "$cfg" \
        --checkpoint "$out/snapshots/step-$step.pt" --output "$out/eval"
    python scripts/eval/qra_score.py --predictions "$out/eval" \
        --data data/wikidyk/base/eval/full.jsonl --label "$arm" \
        --output "$out/eval/scores.json" --items-output "$out/eval/items.jsonl"
done
```

Compare `fingerprint.data_sha256` and `fingerprint.validation_data_sha256` in the
two run manifests. The hashes must agree across methods. The evaluator gives the
student only the question and the answer cue. It greedily decodes up to 256 tokens.
[Scoring](../scripts/eval/qra_score.py) takes the text after the last exact
`### Final answer:`. A missing marker or empty span scores zero. A case-sensitive
substring match to any reference scores one.

Read `all_items.acquisition_macro.match` in `eval/scores.json` (already a percentage).
This averages reliability, generality, paraphrase and portability equally.
Locality is reported separately. `overlap_disjoint` excludes exact question matches
against the released training QA before augmentation.

## Data checks

After preparing both datasets, use the paths above to run the source-dependent tests.

```bash
export LEXA_BIO_SOURCE=data/bio/composition-bound
export LEXA_QWEN25_TOKENIZER="$STUDENT"
export LEXA_WIKIDYK_SOURCE="$SOURCE"
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q tests/test_bio_build.py tests/test_wikidyk_data.py
```
