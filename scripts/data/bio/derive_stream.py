"""Derive the Bio33K / Bio16K / Bio8K training streams from the 33,332-person population.

Input: the ``build_population.py --individuals 33332`` directory. Every record is kept or
dropped by its individual id (a population ``n`` keeps ids ``[0, n/2)`` and
``[50000, 50000 + n/2)``) and re-serialized with compact JSON separators; record order,
token arrays, labels and route masks are unchanged. With ``--population 33332`` nothing is
dropped. The published stream hashes are of this serialization:

| population | train.jsonl sha256 | records |
| --- | --- | --- |
| 33332 | cd6a6d12... | 266,656 |
| 16384 | ad790339... | 131,072 |
| 8192 | 908c4df0... | 65,536 |

dev.jsonl (9a385920...) and probe.jsonl (57e148e4...) are identical at every population: their
individuals lie inside the smallest population. The Bio100K stream is the
``build_population.py --individuals 100000`` output used as is.

Usage: derive_stream.py --source <33332 population dir> --population N --output DIR
"""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path

PARENT_INDIVIDUALS = 33332
MAX_SOURCE_TOKENS = 256


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def selected(pid: int, population: int) -> bool:
    half = population // 2
    return 0 <= pid < half or 50000 <= pid < 50000 + half


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--population", type=int, choices=[8192, 16384, PARENT_INDIVIDUALS], required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    source, out, n = Path(a.source), Path(a.output), a.population
    parent = json.loads((source / "manifest.json").read_text())
    assert parent["scale"]["individuals"] == PARENT_INDIVIDUALS
    template = parent["chat_template_sha256"]
    out.mkdir(parents=True, exist_ok=True)
    manifest = copy.deepcopy(parent)
    for split in ("train", "dev", "probe"):
        src = source / f"{split}.jsonl"
        assert sha(src) == parent["splits"][split]["sha256"], split
        dest = out / src.name
        tmp = dest.with_suffix(".partial")
        count = tokens = supervised = 0
        strata = collections.Counter()
        people = set()
        with src.open() as fi, tmp.open("w") as fo:
            for line in fi:
                r = json.loads(line)
                if not selected(r["metadata"]["individual_id"], n):
                    continue
                assert r["metadata"]["chat_template_sha256"] == template
                assert len(r["input_ids"]) <= MAX_SOURCE_TOKENS
                assert len(r["input_ids"]) == len(r["labels"]) == len(r["route_mask"])
                fo.write(json.dumps(r, separators=(",", ":")) + "\n")
                count += 1
                tokens += len(r["input_ids"])
                supervised += sum(t != -100 for t in r["labels"][1:])
                strata[r["metadata"]["stratum"]] += 1
                people.add(r["metadata"]["individual_id"])
        tmp.replace(dest)
        if split == "train":
            half = n // 2
            assert people == set(range(half)) | set(range(50000, 50000 + half))
        manifest["splits"][split] = dict(path=dest.name, records=count, sha256=sha(dest), strata=dict(strata),
                                         input_tokens=tokens, supervised_tokens=supervised)
    half = n // 2
    manifest["scale"].update(individuals=n, facts=n * 6, train_half_ids=[0, half - 1],
                             eval_half_ids=[50000, 50000 + half - 1])
    manifest["lengths"]["train_supervised_tokens"] = manifest["splits"]["train"]["supervised_tokens"]
    manifest["derived_from"] = dict(parent_manifest_sha256=sha(source / "manifest.json"),
                                    rule="individual-id filter of the 33,332-person population; order and arrays "
                                         "unchanged; compact JSON serialization")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: (v["sha256"], v["records"]) for k, v in manifest["splits"].items()}), flush=True)


if __name__ == "__main__":
    main()
