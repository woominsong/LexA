"""Mine LexA lexical banks from a training stream (selector contract `record-tfidf-v1`).

Candidates are token n-grams of order 1..3 inside one record, read in the canonical routing
view ``token_map[raw id]``, with emitted count >= 1. Keys holding any token id >= 151643 (Qwen
special tokens) are never candidates; ``--boundary-token-ids`` additionally clear the n-gram
history so no key spans them.

Statistics are taken over unique units: a unit is a canonical ``(input_ids, labels,
route_mask)`` record, ``N`` is the number of units, ``c_u(k)`` the occurrences of ``k`` across
units and ``df_u(k)`` the number of units containing ``k``. The emitted count ``c(k)`` is the
per-unit count weighted by how many times the unit is emitted.

Selectors (ties always break on the token-ID tuple, lexicographic):

| name | rule |
| --- | --- |
| L | ``ln(1 + c_u) * ln(N / df_u)`` descending (TF-IDF; the default) |
| F | emitted count ``c`` descending (frequency) |
| R | ``random.Random(seed).sample`` of K keys from the whole eligible pool sorted by token tuple |

A bank of capacity K under L or F is the top-K prefix of that ranking. Each bank is written
as ``<output-dir>/k{K}-o3-{selector}.json``; ``statistics.json`` summarizes the counts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

from lexa.token_canonical import load_map

SCHEMA = "lexa.ngram_bank.v1"
SELECTOR_VERSION = "record-tfidf-v1"
SELECTORS = ("L", "F", "R")
MAX_ORDER = 3
MIN_COUNT = 1
EXCLUDE_TOKEN_MIN = 151643
RANDOM_POOL_ORDER = "eligible pool sorted by token-ID tuple, then random.Random(seed).sample"


def require(value: bool, message: str) -> None:
    if not value:
        raise SystemExit(f"mine: {message}")


def sha_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_unit(row: dict) -> bytes:
    """Bytes that identify a training unit; record ids and other metadata are incidental."""
    payload = {"input_ids": row["input_ids"], "labels": row["labels"]}
    if row.get("route_mask") is not None:
        payload["route_mask"] = row["route_mask"]
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()


def encode(key: tuple[int, ...], base: int) -> int:
    """Injective integer code of a key; tokens are offset by one so orders never collide."""
    code = 0
    for token in key:
        code = code * base + token + 1
    return code


def decode(code: int, base: int) -> tuple[int, ...]:
    tokens: list[int] = []
    while code:
        code, remainder = divmod(code, base)
        tokens.append(remainder - 1)
    return tuple(reversed(tokens))


def unit_multiplicities(path: Path) -> tuple[dict[bytes, int], list[int], int]:
    """Emission count of each unique unit, line offsets of its first copy, and records emitted."""
    multiplicity: dict[bytes, int] = {}
    representative: dict[bytes, int] = {}
    stored: dict[bytes, bytes] = {}
    emitted = 0
    with path.open() as handle:
        for offset, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            unit = canonical_unit(json.loads(line))
            digest = hashlib.blake2b(unit, digest_size=16).digest()
            emitted += 1
            if digest in multiplicity:
                require(stored[digest] == unit,
                        "canonical digest collision: two different units share a digest")
                multiplicity[digest] += 1
                continue
            multiplicity[digest] = 1
            representative[digest] = offset
            stored[digest] = unit
    order = sorted(representative, key=representative.get)
    return ({digest: multiplicity[digest] for digest in order},
            [representative[digest] for digest in order], emitted)


def count_units(path: Path, offsets: list[int], multiplicity: list[int], *, base: int,
                boundary_ids: frozenset, token_map: list[int]):
    """Emitted count, per-unit count and document frequency of every candidate key."""
    emitted_count: Counter = Counter()
    unit_count: Counter = Counter()
    document_frequency: Counter = Counter()
    wanted = dict(zip(offsets, multiplicity))
    with path.open() as handle:
        for offset, line in enumerate(handle):
            weight = wanted.get(offset)
            if weight is None:
                continue
            row = json.loads(line)
            local: Counter = Counter()
            history: list[int] = []
            for token in row["input_ids"]:
                if int(token) in boundary_ids:
                    history = []
                    continue
                history = (history + [token_map[int(token)]])[-MAX_ORDER:]
                for order in range(1, len(history) + 1):
                    local[encode(tuple(history[-order:]), base)] += 1
            for code, occurrences in local.items():
                unit_count[code] += occurrences
                emitted_count[code] += occurrences * weight
                document_frequency[code] += 1
    return emitted_count, unit_count, document_frequency


def rankings(emitted_count, unit_count, document_frequency, units: int, *, base: int) -> dict:
    eligible = [code for code, count in emitted_count.items() if count >= MIN_COUNT]
    tuples = {code: decode(code, base) for code in eligible}
    kept = [code for code in eligible if max(tuples[code]) < EXCLUDE_TOKEN_MIN]
    excluded = len(eligible) - len(kept)
    eligible = kept
    tuples = {code: tuples[code] for code in eligible}
    frequency = sorted(eligible, key=lambda code: (-emitted_count[code], tuples[code]))
    idf = {code: math.log(units / document_frequency[code]) for code in eligible}
    damped = sorted(eligible,
                    key=lambda code: (-math.log1p(unit_count[code]) * idf[code], tuples[code]))
    return {"eligible": len(eligible), "tuples": tuples, "F": frequency, "L": damped,
            "excluded_special_keys": excluded,
            "zero_score_keys": sum(1 for code in eligible if document_frequency[code] == units),
            "df": {code: document_frequency[code] for code in eligible}}


def select(name: str, orders: dict, capacity: int, random_seed: int) -> list[int]:
    if name in ("F", "L"):
        return orders[name][:capacity]
    tuples = orders["tuples"]
    pool = sorted(orders["F"], key=lambda code: tuples[code])
    return random.Random(random_seed).sample(pool, min(capacity, len(pool)))


def representative_rows(path: Path, offsets: list[int], multiplicity: list[int],
                        token_map: list[int]):
    """One copy of every unit in emitted order, in the routing view, with its multiplicity."""
    wanted = dict(zip(offsets, multiplicity))
    sequences, weights = [], []
    with path.open() as handle:
        for offset, line in enumerate(handle):
            weight = wanted.get(offset)
            if weight is None:
                continue
            row = json.loads(line)
            sequences.append([token_map[int(token)] for token in row["input_ids"]])
            weights.append(weight)
    return sequences, weights


def route_statistics(sequences, weights, keys) -> dict:
    """Coverage of the emitted stream under sum routing, computed from one copy of each unit.

    A position is covered when any of its causal 1..3-gram suffixes is a key. Weighting each
    unit by its multiplicity gives exactly the full-stream token totals.
    """
    index = {key: row + 1 for row, key in enumerate(keys)}
    total = covered = 0
    hit_by_order: Counter = Counter()
    for sequence, weight in zip(sequences, weights):
        history: list[int] = []
        total += len(sequence) * weight
        for token in sequence:
            history = (history + [int(token)])[-MAX_ORDER:]
            matched = [n for n in range(1, len(history) + 1) if tuple(history[-n:]) in index]
            if matched:
                covered += weight
                hit_by_order[max(matched)] += weight
    return {"input_tokens": total, "covered_tokens": covered,
            "coverage": covered / total if total else 0.0,
            "longest_match_order_counts": {str(k): v for k, v in sorted(hit_by_order.items())}}


def build_bank(name: str, capacity: int, orders: dict, sequences, weights, *, units: int,
               emitted: int, args) -> dict:
    boundary = sorted(args.boundary_token_ids)
    codes = select(name, orders, capacity, args.random_seed)
    keys = tuple(orders["tuples"][code] for code in codes)
    require(len(set(keys)) == len(keys), "duplicate keys")
    return {
        "schema": SCHEMA,
        "capacity_requested": capacity,
        "entries": len(keys),
        "eligible_keys_at_min_count": orders["eligible"],
        "underfilled": len(keys) < capacity,
        "max_order": MAX_ORDER,
        "min_count": MIN_COUNT,
        "vocabulary": {"keys": [list(key) for key in keys], "max_order": MAX_ORDER},
        "statistics": route_statistics(sequences, weights, keys),
        "source_train": Path(args.train).name,
        "source_train_sha256": args.train_sha256,
        "source_manifest": Path(args.manifest).name,
        "source_manifest_sha256": sha_file(args.manifest),
        "selector": {
            "version": SELECTOR_VERSION,
            "name": name,
            "unique_units": units,
            "emitted_records": emitted,
            "candidate_rule": (f"token n-grams of order 1 to {MAX_ORDER}, within a record, "
                               f"emitted count at least {MIN_COUNT}"
                               + (", never containing or crossing a boundary id"
                                  if boundary else "")),
            **({"boundary_token_ids": boundary} if boundary else {}),
            **({"random_seed": args.random_seed, "random_pool": orders["eligible"],
                "random_rule": RANDOM_POOL_ORDER} if name == "R" else {}),
            "tie_break": "token-ID tuple, lexicographic",
        },
        "candidate_exclusion": {
            "rule": f"keys containing any token id >= {EXCLUDE_TOKEN_MIN} are not candidates",
            "excluded_eligible_keys": orders["excluded_special_keys"]},
        "token_canonicalization": args.token_canonicalization,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="The exact train.jsonl the run consumes")
    parser.add_argument("--manifest", required=True, help="Its manifest.json (declares the train sha256)")
    parser.add_argument("--capacity", type=int, nargs="+", required=True)
    parser.add_argument("--selector", nargs="+", default=["L"], choices=SELECTORS)
    parser.add_argument("--random-seed", type=int, default=42, help="Seed of selector R")
    parser.add_argument("--vocab-size", type=int, default=151936, help="Embedding rows of the backbone")
    parser.add_argument("--token-map", required=True, help="token-canonical-lower-ws-v1.json from make_maps.py")
    parser.add_argument("--boundary-token-ids", type=int, nargs="*", default=[],
                        help="Special ids that are never part of a key and clear the n-gram history")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    train = Path(args.train)
    manifest = json.loads(Path(args.manifest).read_text())
    args.train_sha256 = sha_file(train)
    require(manifest["splits"]["train"]["sha256"] == args.train_sha256,
            "train.jsonl does not match the digest its manifest declares")
    token_map, map_record = load_map(args.token_map)
    require(len(token_map) <= args.vocab_size, "token map is longer than --vocab-size")
    require(all(token_map[i] == i for i in args.boundary_token_ids),
            "token map must preserve every boundary token id")
    args.token_canonicalization = {
        "version": map_record["version"], "map_sha256": map_record["map_sha256"],
        "map_file": Path(args.token_map).name, "map_file_sha256": sha_file(args.token_map),
        "map_rows": len(token_map), "map_changed_ids": map_record["stats"]["changed_ids"]}
    base = args.vocab_size + 1
    started = time.time()

    def log(event, **fields):
        print(json.dumps({"event": event, **fields,
                          "elapsed_seconds": round(time.time() - started, 1)}), flush=True)

    multiplicity, offsets, emitted = unit_multiplicities(train)
    units = len(multiplicity)
    log("units_counted", emitted_records=emitted, unique_units=units)
    emitted_count, unit_count, document_frequency = count_units(
        train, offsets, list(multiplicity.values()), base=base,
        boundary_ids=frozenset(args.boundary_token_ids), token_map=token_map)
    log("keys_counted", distinct_keys=len(emitted_count))
    orders = rankings(emitted_count, unit_count, document_frequency, units, base=base)
    log("ranked", eligible_keys=orders["eligible"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "statistics.json").write_text(json.dumps({
        "selector_version": SELECTOR_VERSION,
        "train_sha256": args.train_sha256,
        "emitted_records": emitted, "unique_units": units,
        "distinct_keys": len(emitted_count),
        "eligible_keys_at_min_count": orders["eligible"],
        "exclude_token_min": EXCLUDE_TOKEN_MIN,
        "excluded_special_keys": orders["excluded_special_keys"],
        "zero_score_keys": orders["zero_score_keys"],
        "max_order": MAX_ORDER, "min_count": MIN_COUNT,
        "boundary_token_ids": sorted(args.boundary_token_ids),
        "token_canonicalization": args.token_canonicalization,
    }, indent=2, sort_keys=True) + "\n")

    sequences, weights = representative_rows(train, offsets, list(multiplicity.values()), token_map)
    for capacity in sorted(set(args.capacity)):
        for name in args.selector:
            output = output_dir / f"k{capacity}-o{MAX_ORDER}-{name}.json"
            if output.exists():
                log("bank_present", output=str(output))
                continue
            bank = build_bank(name, capacity, orders, sequences, weights, units=units,
                              emitted=emitted, args=args)
            tmp = output.with_suffix(".json.partial")
            tmp.write_text(json.dumps(bank, indent=2, sort_keys=True) + "\n")
            tmp.replace(output)
            log("bank_written", selector=name, capacity_requested=capacity,
                entries=bank["entries"], coverage=round(bank["statistics"]["coverage"], 5),
                output=str(output))


if __name__ == "__main__":
    main()
