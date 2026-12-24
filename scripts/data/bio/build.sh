#!/bin/bash
# Build the 33,332-person stream, TF-IDF banks and evaluation panel.
#
#   bash scripts/data/bio/build.sh [DATA_DIR=data/bio] [TOKENIZER_DIR]
#
# TOKENIZER_DIR is a local snapshot of Qwen/Qwen3-0.6B-Base@da87bfb6 (tokenizer files suffice).
# Run from the repository root with `src/` on PYTHONPATH. Python 3.10 (Unicode 13.0.0) is
# required for the token map; transformers 5.3.0 / tokenizers 0.22.2 were used.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
D=${1:-data/bio}
TOK=${2:?path to a Qwen3-0.6B-Base snapshot}
PY=${PYTHON:-python}
HERE=scripts/data/bio
BANK=scripts/bank
SRC=$D/composition-bound
mkdir -p "$D"

check() {  # file expected-sha256
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] || { echo "sha256 mismatch for $1: $got (expected $2)" >&2; exit 1; }
}

# 1. Upstream generator at the pinned commit.
if [ ! -d "$SRC/.git" ]; then
  git clone -q --no-checkout https://github.com/ykrmm/composition-bound.git "$SRC"
  git -C "$SRC" checkout -q --detach 5f28cbf17fc2339039d26238a2f1fdc244683e09
fi

# 2. Build and serialize the 33,332-person population.
$PY $HERE/build_population.py --source "$SRC" --individuals 33332 --output "$D/population-33332" --tokenizer "$TOK"
check "$D/population-33332/train.jsonl" f939081379d96dba2023e0449c8ad4106a1228776710598f14a52f4f9ada47a8
n=33332
$PY $HERE/derive_stream.py --source "$D/population-33332" --population $n --output "$D/bio$n/stream"
check "$D/bio$n/stream/dev.jsonl" 9a3859206aa406e0f64e51dfb05a609a06a91ea45271209565355e5a4238778c
check "$D/bio$n/stream/probe.jsonl" 57e148e4e894e06b424f62114dbebfd291fabec6f21e57719c4ff6bcc7052c14
check "$D/bio33332/stream/train.jsonl" cd6a6d12e4928109529a683ba38ece95091b542635eeda91fabbf052a794381e

# 3. Canonical token map (map_sha256 42894454...).
$PY $BANK/make_maps.py --model "$TOK" --rows 151936 --output "$D/maps" \
  --expect 42894454f68855b5f4a6d65d8cf288ca145ac83866a4ba908895a7929af0134d
MAP=$D/maps/token-canonical-lower-ws-v1.json

# 4. TF-IDF (L) banks. A bank of capacity K is the top-K prefix of one ranking per stream.
mine() {  # stream-dir out-dir capacities... [-- extra args]
  local s=$1 o=$2; shift 2
  $PY $BANK/mine.py --train "$s/train.jsonl" --manifest "$s/manifest.json" --token-map "$MAP" --output-dir "$o" --capacity "$@"
}
mine "$D/bio33332/stream" "$D/bio33332/banks" 32768 65536 131072 262144

# 5. Build the full panel and verify the dev anchors.
$PY $HERE/build_qa_panel.py --source "$SRC" --population $n --anchors "$D/bio$n/stream/dev.jsonl" \
    --output "$D/bio$n/full-qa-v1" --tokenizer "$TOK"
check "$D/bio33332/full-qa-v1/panel.jsonl" 5740d11a6dd7c23f6a60fdbbdfe0cc36ec8369cb30e6c6d83a4e456581d038f8
echo "Bio assets built under $D"
