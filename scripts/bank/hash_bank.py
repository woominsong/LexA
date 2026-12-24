"""Write the hashed-addressing bank (`engram_hash_v1`) used as the selection-ablation hash arm.

Instead of mined keys, every causal 1..3-gram of the canonical routing view is hashed into one
prime-sized row table per order (seeded odd multipliers from
``numpy.random.default_rng(seed + 10007 * layer_id)``, XOR mixing, ``row = mix mod p_n``); the
three primes are searched downward from ``budget // 3`` so the total stays within the budget.
Windows holding a token id >= 151643 have no lookup, matching the exact miners' candidate
exclusion. At budget 32,768 (seed 42, layer 0) the spec has 32,703 rows and
spec_sha256 5e2cae7e....

The bank file carries the placeholder vocabulary (the spec is embedded in it) plus the
coverage of the training stream under hashed sum routing.
"""
import argparse
import json
import sys
from pathlib import Path

from lexa import hash_routing as hr
from lexa.token_canonical import load_map

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mine import (  # noqa: E402
    EXCLUDE_TOKEN_MIN, MAX_ORDER, MIN_COUNT, SCHEMA, representative_rows, require, sha_file,
    unit_multiplicities,
)


def hashed_coverage(spec, sequences, weights) -> dict:
    total = covered = 0
    for sequence, weight, lanes in zip(sequences, weights, hr.python_hashed_routes(spec, sequences)):
        total += len(sequence) * weight
        covered += weight * sum(1 for row in lanes if any(row))
    return {"input_tokens": total, "covered_tokens": covered,
            "coverage": covered / total if total else 0.0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--token-map", required=True)
    p.add_argument("--capacity", type=int, default=32768, help="Row budget")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vocab-size", type=int, default=151936)
    p.add_argument("--output", required=True, help="Bank file to write, e.g. banks/k32768-o3-H-engram.json")
    args = p.parse_args()

    train = Path(args.train)
    train_sha256 = sha_file(train)
    require(json.loads(Path(args.manifest).read_text())["splits"]["train"]["sha256"] == train_sha256,
            "train.jsonl does not match the digest its manifest declares")
    token_map, map_record = load_map(args.token_map)
    spec = hr.build_spec(args.capacity, seed=args.seed, layer_id=0, max_order=MAX_ORDER,
                         token_bound=args.vocab_size, exclude_token_min=EXCLUDE_TOKEN_MIN)
    multiplicity, offsets, emitted = unit_multiplicities(train)
    sequences, weights = representative_rows(train, offsets, list(multiplicity.values()), token_map)
    bank = {
        "schema": SCHEMA,
        "capacity_requested": args.capacity,
        "entries": spec["rows"],
        "underfilled": spec["rows"] < args.capacity,
        "max_order": MAX_ORDER,
        "min_count": MIN_COUNT,
        "vocabulary": hr.hashed_vocabulary(spec).to_dict(),
        "statistics": hashed_coverage(spec, sequences, weights),
        "source_train": train.name,
        "source_train_sha256": train_sha256,
        "source_manifest": Path(args.manifest).name,
        "source_manifest_sha256": sha_file(args.manifest),
        "selector": {"version": hr.KIND, "name": "H-engram", "unique_units": len(multiplicity),
                     "emitted_records": emitted},
        "candidate_exclusion": {"rule": f"windows containing any token id >= {EXCLUDE_TOKEN_MIN} have no lookup"},
        "token_canonicalization": {"version": map_record["version"], "map_sha256": map_record["map_sha256"],
                                   "map_file": Path(args.token_map).name,
                                   "map_file_sha256": sha_file(args.token_map), "map_rows": len(token_map),
                                   "map_changed_ids": map_record["stats"]["changed_ids"]},
        "hash_addressing_binding": {"spec_sha256": hr.spec_sha256(spec), "data_train_sha256": train_sha256},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".json.partial")
    tmp.write_text(json.dumps(bank, indent=2, sort_keys=True) + "\n")
    tmp.replace(output)
    print(json.dumps({"event": "hash_bank_written", "rows": spec["rows"], "spec_sha256": hr.spec_sha256(spec),
                      "coverage": round(bank["statistics"]["coverage"], 5), "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
