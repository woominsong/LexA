# WikiDYK augmentation

Run from the repository root in the [student environment](../../../configs/README.md).
You can rebuild the teacher inputs on CPU before downloading any model weights.

## 1. Prepare the inputs

```bash
export SOURCE=$(python -c 'from huggingface_hub import hf_hub_download
print(hf_hub_download("YWZBrandon/wikidyk_exp",
    "wikidyk2022-2025_01082025_gpt-4o_evalv2_pages_formatted_combined_v2_trainqas.json",
    repo_type="dataset", revision="200359709de8c5c7d69d2902e4fa4a8d6d8d0aca"))')
export STUDENT=$(python -c 'from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen2.5-1.5B",
    revision="8faed761d45a263340a0528343f099c05c9a4323",
    allow_patterns=["*.json", "*.txt", "*.jinja"]))')
bash scripts/data/wikidyk/run.sh inputs
```

[build_base.py](build_base.py) verifies the [source dataset](https://huggingface.co/datasets/YWZBrandon/wikidyk_exp)
and writes the base training stream and a separate evaluation file of 78,449 items.
[split.py](split.py) reserves 512 of the 52,103 released training QA pairs for development.
It uses official evaluation prompts to exclude similar questions **from the dev candidates**.
The training questions can still overlap with evaluation prompts.

[prepare_inputs.py](prepare_inputs.py) drops the official evaluation fields before
writing `data/wikidyk/inputs/{facts,qa}.jsonl`. The script checks the split IDs.
The shell command verifies the teacher inputs and evaluation file by SHA-256.

## 2. Generate rewrites and explanations

Use a separate environment with `vllm==0.29.0` for the teacher. Point `VLLM` at its
executable and run the following in the student environment on a GPU with FP8 support.

```bash
export VLLM=/path/to/teacher-env/bin/vllm
export TEACHER=$(python -c 'from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
    revision="5a5a776300a41aaa681dd7ff0106608ef2bc90db"))')
bash scripts/data/wikidyk/run.sh generate
```

[run.sh](run.sh) starts the teacher locally on port 8000 (override with `PORT`).
[teacher_generate.py](teacher_generate.py) contains the exact prompts and sampling
parameters. Rewrites use the fact alone. Explanations use the fact, question and
fixed released answer. Dev explanations run separately and stay in the dev split.

Each request uses temperature 0.7, top-p 0.9, top-k 20 and seed 42. Up to two repair
rounds use seeds 1042 and 2042. Run the same command to resume after an interruption.
Keep the logs under `data/wikidyk/teacher/` to replay the selection and serialization
steps. A fresh sample can differ across hardware and batch composition.

## 3. Select, serialize and mine the bank

```bash
bash scripts/data/wikidyk/run.sh build
```

[check_responses.py](check_responses.py) checks the expected request IDs, request
hashes and recorded teacher revision before selection. [validate.py](validate.py)
keeps up to four distinct accepted rewrites per fact. It excludes training QA marked
unsupported. If no valid explanation verdict arrives after repairs, the original
answer is kept without an explanation. The checks are heuristic. Inspect
`summary.json`, `quarantine.jsonl` and `rejections.jsonl` under
`data/wikidyk/selection/` for the counts and decisions.

[build_stream.py](build_stream.py) writes `stream/train.jsonl`, `stream/dev.jsonl`
and `stream/manifest.json` under `data/wikidyk/`. The training answer follows
`### Final answer:`. The script then builds the routing map and the 256K bank.

The reference stream contained 112,623 records (12,290 facts, 51,243 QA and 49,090
rewrites). Its training SHA-256 was
`79b07797310fa039155b747ec7010e32a347b83dade9221b81b366058a4442b6`.
Generated responses are not distributed. Use **one** rebuilt stream for both
[training runs](../../../configs/README.md#wikidyk).
