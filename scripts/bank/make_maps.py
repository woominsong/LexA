"""Write the canonical token map (`token-canonical-lower-ws-v1`) for a pinned tokenizer.

The map rule lives in `lexa.token_canonical`. The map is bound by ``map_sha256`` (SHA-256 of
its compact JSON ID list) and depends on the tokenizer files and on the interpreter's Unicode
tables (Python 3.10 / Unicode 13.0.0). Reference values: 42894454... for Qwen3 and
Qwen2.5-1.5B at 151,936 rows, c82ab9da... for Qwen2.5-7B at 152,064 rows (padded embedding
rows past the tokenizer keep their own IDs).

An existing artifact is validated against the rebuilt hash and never overwritten.
"""
import argparse
import json
from pathlib import Path

from lexa.token_canonical import CANONICAL_VERSION, load_map, make_map_artifact


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Directory holding the pinned tokenizer files")
    p.add_argument("--rows", type=int, default=151936, help="Embedding rows of the backbone")
    p.add_argument("--output", required=True)
    p.add_argument("--expect", default=None, help="Fail unless the rebuilt map_sha256 equals this")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{CANONICAL_VERSION}.json"
    artifact, _ = make_map_artifact(args.model, args.rows, CANONICAL_VERSION)
    digest = artifact["record"]["map_sha256"]
    if args.expect and digest != args.expect:
        raise SystemExit(f"rebuilt map {digest} differs from the expected {args.expect}")
    if path.exists():
        load_map(path, digest, CANONICAL_VERSION)
        print(json.dumps({"event": "map_present", "map_sha256": digest, "path": str(path)}))
        return
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(artifact, separators=(",", ":"), ensure_ascii=False) + "\n")
    load_map(tmp, digest, CANONICAL_VERSION)
    tmp.rename(path)
    print(json.dumps({"event": "map_written", "map_sha256": digest, "path": str(path),
                      "stats": artifact["record"]["stats"]}), flush=True)


if __name__ == "__main__":
    main()
