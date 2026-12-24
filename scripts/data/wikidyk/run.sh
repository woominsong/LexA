#!/usr/bin/env bash
# WikiDYK data pipeline: base stream + evaluation file, held-out split, teacher rewrites and
# explanations, selection, training stream, lexical bank. Run from the repository root.
#
#   SOURCE=<wikidyk2022-2025_01082025_gpt-4o_evalv2_pages_formatted_combined_v2_trainqas.json>
#   STUDENT=<Qwen/Qwen2.5-1.5B snapshot directory at 8faed761d45a263340a0528343f099c05c9a4323>
#   TEACHER=<Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 snapshot directory at 5a5a776300a41aaa681dd7ff0106608ef2bc90db>
#   bash scripts/data/wikidyk/run.sh
#
# Source: huggingface.co/datasets/YWZBrandon/wikidyk_exp at revision
# 200359709de8c5c7d69d2902e4fa4a8d6d8d0aca (sha256 2a80a018...).
#
# Expected sha256 of the deterministic outputs:
#   base/train.jsonl        d614e2a2e69ee6beb9751375fb7088fe0c8b4392e45027e62f5a70354798a550
#   base/eval/full.jsonl    37dcafea31f7a81b3be6ea4d1107df65524bb8e2e3fafa5d4d7c603fc5f55636
#   split heldout_ids       b8958647ef288146babea2a1bdc041d076516706d8070ffcf7bbee6e42fc4058
#   inputs/facts.jsonl      876f1e152d6e8e52bd30305dea635953ebe0e951cf558b2be1bf32e85e862b0a
#   inputs/qa.jsonl         5206bb4adc8b0cbb157db8673649643c5bb8c2dd3beefbda4705ac4c9ca33b5b
# The teacher step samples text, so teacher/, selection/ and stream/ differ from the released
# run's (stream/train.jsonl 79b07797..., stream/dev.jsonl 5c89eda3...) unless its responses are reused.
set -euo pipefail
D=data/wikidyk
W=scripts/data/wikidyk
PORT=${PORT:-8000}
stage=${1:-all}
case "$stage" in inputs|generate|build|all) ;; *) echo "Expected inputs, generate, build or all" >&2; exit 2 ;; esac
if [[ $stage == inputs || $stage == all ]]; then
  : "${SOURCE:?}" "${STUDENT:?}"
  python $W/build_base.py --source "$SOURCE" --model-path "$STUDENT" --output $D/base
  python $W/split.py --source "$SOURCE" --base $D/base --out $D/split
  python $W/prepare_inputs.py --source "$SOURCE" --base $D/base --split $D/split/split.json --out $D/inputs

fi
sha256sum -c <<'HASHES'
37dcafea31f7a81b3be6ea4d1107df65524bb8e2e3fafa5d4d7c603fc5f55636  data/wikidyk/base/eval/full.jsonl
876f1e152d6e8e52bd30305dea635953ebe0e951cf558b2be1bf32e85e862b0a  data/wikidyk/inputs/facts.jsonl
5206bb4adc8b0cbb157db8673649643c5bb8c2dd3beefbda4705ac4c9ca33b5b  data/wikidyk/inputs/qa.jsonl
HASHES
if [[ $stage == inputs ]]; then exit 0; fi
if [[ $stage == generate || $stage == all ]]; then
  : "${TEACHER:?}"
  [[ $(basename "$TEACHER") == 5a5a776300a41aaa681dd7ff0106608ef2bc90db ]] || { echo "Check teacher revision" >&2; exit 1; }
  if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then
    echo "Choose a free PORT for the teacher" >&2
    exit 1
  fi
  # Teacher server (vLLM 0.29.0, one GPU). The client sets top_k/min_p explicitly, so the
  # checkpoint's generation_config defaults never apply.
  "${VLLM:-vllm}" serve "$TEACHER" --served-model-name served --host 127.0.0.1 --port "$PORT" --max-model-len 4096 \
    --gpu-memory-utilization 0.92 --max-num-seqs 384 --enable-prefix-caching --seed 0 &
  server=$!
  trap 'kill "$server" 2>/dev/null || true' EXIT
  until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    kill -0 "$server" || exit 1
    sleep 10
  done
  # Stages run in chain order; with several servers, run each with --shard I --num-shards N
  # (shards are keyed by case id) and let every shard finish a stage before its repair stage.
  python $W/teacher_generate.py --facts $D/inputs/facts.jsonl --qa $D/inputs/qa.jsonl --out $D/teacher \
    --base-url "http://127.0.0.1:$PORT/v1" --concurrency 128
  kill "$server"
  trap - EXIT
fi
python "$W/check_responses.py"
if [[ $stage == generate ]]; then exit 0; fi
: "${STUDENT:?}"

python $W/validate.py select --facts $D/inputs/facts.jsonl --qa $D/inputs/qa.jsonl --responses $D/teacher \
  --out $D/selection
python $W/build_stream.py --inputs $D/inputs --selection $D/selection --base $D/base --split $D/split/split.json \
  --model-path "$STUDENT" --out $D/stream

# Lexical bank: token-canonical-lower-ws-v1 map (map_sha256 42894454f68855b5f4a6d65d8cf288ca145ac83866a4ba908895a7929af0134d),
# TF-IDF selector L, capacity 262,144 (M = 256K); the Qwen special ids 151643..151656 are n-gram boundaries.
python scripts/bank/make_maps.py --model "$STUDENT" --rows 151936 --output $D/maps \
  --expect 42894454f68855b5f4a6d65d8cf288ca145ac83866a4ba908895a7929af0134d
python scripts/bank/mine.py --train $D/stream/train.jsonl --manifest $D/stream/manifest.json --capacity 262144 \
  --selector L --token-map $D/maps/token-canonical-lower-ws-v1.json \
  --boundary-token-ids 151643 151644 151645 151646 151647 151648 151649 151650 151651 151652 151653 151654 151655 151656 \
  --output-dir $D/stream/banks
