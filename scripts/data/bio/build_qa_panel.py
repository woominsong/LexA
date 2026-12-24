"""Build the Bio full-QA evaluation panel of one population.

All six attribute questions of every individual in the population: the seen half
(``qa:seen``, ids ``[0, n/2)``) first, then the held-out half (``qa:heldout``,
``[50000, 50000 + n/2)``), in id order and attribute order. Records are serialized exactly as
the training QA records (same builder, same prompt rule) with ids ``kbio:full:{pid}:{attr}``.

Before writing, every record of ``--anchors`` (a population's ``dev.jsonl``) is rebuilt and must
match its tokens, labels, route mask, references and stop ids.

Published panel hashes: 33332 -> 5740d11a..., 16384 -> 778c278f..., 8192 -> 28ac7d54...,
100000 -> 9b32b703.... Writes ``<output>/panel.jsonl`` and ``<output>/complete.json``.

Usage: build_qa_panel.py --source <composition-bound checkout> --population N --anchors DEV --output DIR
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_population as b  # noqa: E402

POPULATIONS = (8192, 16384, 33332, 100000)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="Clean composition-bound checkout at the pinned commit")
    p.add_argument("--population", type=int, choices=POPULATIONS, required=True)
    p.add_argument("--anchors", required=True, help="dev.jsonl of a built population")
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", default=None, help="Local tokenizer snapshot (default: the hub)")
    a = p.parse_args()
    half = a.population // 2
    total = a.population * 6
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(a.source).resolve()
    start = time.monotonic()

    bios, qa = b.bind_source(source)
    people = b.load_individuals(source)
    b.build_biographies(bios, people)
    questions = b.build_questions(qa, people)
    tok = b.load_tokenizer(a.tokenizer)
    template = b.template_fingerprint(tok)

    anchors = [json.loads(line) for line in Path(a.anchors).open()]
    for anchor in anchors:
        m = anchor["metadata"]
        q = next(q for q in questions[m["individual_id"]] if q["attr"] == m["attribute"])
        v = b.qa_record(tok, template, m["individual_id"], q, m["stratum"], anchor["id"])
        assert all(v[k] == anchor[k] for k in
                   ("input_ids", "labels", "route_mask", "references", "generation_stop_ids")), anchor["id"]

    count = 0
    tmp = out / "panel.jsonl.partial"
    with tmp.open("w") as f:
        for stratum, ids in (("qa:seen", range(half)), ("qa:heldout", range(50000, 50000 + half))):
            for pid in ids:
                for q in questions[pid]:
                    v = b.qa_record(tok, template, pid, q, stratum, f"kbio:full:{pid:06d}:{q['attr']}")
                    f.write(json.dumps(v, separators=(",", ":")) + "\n")
                    count += 1
    assert count == total
    tmp.replace(out / "panel.jsonl")
    proof = dict(records=count, individuals=a.population, seen=half * 6, heldout=half * 6,
                 attributes=list(b.ATTRIBUTES), source_revision=b.SOURCE_REVISION,
                 individuals_sha256=b.INDIVIDUALS_SHA256, panel_sha256=b.sha_file(out / "panel.jsonl"),
                 anchors_equal=len(anchors), model=b.MODEL, revision=b.REVISION,
                 seconds=time.monotonic() - start)
    (out / "complete.json").write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
