"""Build a Bio training population from the released synthetic-biography corpus.

Upstream: https://github.com/ykrmm/composition-bound at commit 5f28cbf1 (a bioS-style
generator with friend/enemy edges). Its ``graph_bios_data/individuals.json`` (100,000
individuals, sha256 4702edeb...) and its generators ``gen_data/generate_graph_bios.py`` /
``gen_data/generate_graph_qa.py`` are used unmodified from a clean checkout at that commit.

Protocol. A population of ``n`` individuals takes ids ``[0, n/2)`` (the *seen* half) and
``[50000, 50000 + n/2)`` (the *held-out* half), so smaller populations nest inside larger ones.
Biographies of every individual are trained on (five permuted biographies each); QA pairs for
the six attributes (birthday, birth city, university, major, employer, employer city) are
supervised for the seen half only. The held-out half is evaluated by QA it never saw.

RNG. ``random.seed(42)`` is set before loading the released individuals and the generator's
``build_bios_single`` + ``random.shuffle`` + ``build_bios_multi_permute(n_multi=5)`` calls are
replayed in that order, so the biography texts are those of the generator's own
``--from_individuals`` path. The biographies are built for all 100,000 individuals, so the
texts of an individual do not depend on the population size. A seed-42 replay of the sampler is
checked against all twelve sampled attributes of the released file before anything is built.

Records are native Qwen3 chat turns (``canonical_sft_v1``): the user turn is
``Write a biography of {name}.`` or the released QA prompt with its trailing `` Answer:``
removed; the assistant turn is the biography or the answer. Train order: biographies by
individual id (5 each), then the seen half's QA by id; no shuffle (the trainer shuffles per
epoch). ``dev.jsonl`` holds the QA of the first 1,000 held-out and 250 seen individuals;
``probe.jsonl`` holds document-format cloze records (500 held-out + 250 seen), scored by
teacher-forced NLL only.

Usage: build_population.py --source <composition-bound checkout> --individuals N --output DIR
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SOURCE_REPOSITORY = "https://github.com/ykrmm/composition-bound"
SOURCE_REVISION = "5f28cbf17fc2339039d26238a2f1fdc244683e09"
INDIVIDUALS_SHA256 = "4702edeba30b1d7d038f0359c35cfc524af535552299d5e00551948612375d45"
POPULATION = 100_000
SPLIT_POINT = 50_000
N_MULTI = 5
GENERATION_SEED = 42
SCHEMA = "lexa.bio_builder.v1"
MAX_LENGTH = 2048
DEV_HELDOUT, DEV_SEEN = 1000, 250
PROBE_HELDOUT, PROBE_SEEN = 500, 250

ATTRIBUTES = ("birthday", "birthcity", "university", "major", "employer", "employer_city")
ATTRIBUTE_FIELDS = ("id", "first_name", "middle_name", "last_name", "birthday",
                    "birthmonth", "birthyear", "birthcity", "university", "field",
                    "company1name", "company1city")
BIO_PROMPT = "Write a biography of {name}."


def require(value: bool, message: str) -> None:
    if not value:
        raise SystemExit(f"build_population: {message}")


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bind_source(source: Path):
    """Import the released generators from a clean checkout at the pinned commit."""
    require(source.is_dir(), f"source checkout not found: {source}")
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    require(head == SOURCE_REVISION, f"source checkout is at {head}, expected {SOURCE_REVISION}")
    dirty = subprocess.run(["git", "-C", str(source), "status", "--porcelain"],
                           capture_output=True, text=True, check=True).stdout
    require(not dirty.strip(), "source checkout is dirty; the generators must be unmodified")
    sys.path.insert(0, str(source))
    bios = load_module(source / "gen_data/generate_graph_bios.py", "cb_generate_graph_bios")
    qa = load_module(source / "gen_data/generate_graph_qa.py", "cb_generate_graph_qa")
    require(sha_file(source / "graph_bios_data/individuals.json") == INDIVIDUALS_SHA256,
            "released individuals.json does not match its pinned digest")
    return bios, qa


def verify_sampler_matches_release(bios, shipped: list[dict]) -> None:
    """A seed-42 replay of the sampler must reproduce every sampled attribute of the release.

    The released file's friend/enemy edges come from a different RNG path, so they are used
    as shipped (the generator's ``--from_individuals`` path) rather than resampled.
    """
    random.seed(GENERATION_SEED)
    replayed = [bios.sample_person(i) for i in range(POPULATION)]
    require(len(shipped) == POPULATION, f"released population is not {POPULATION} individuals")
    mismatches = sum(any(a[key] != b[key] for key in ATTRIBUTE_FIELDS)
                     for a, b in zip(replayed, shipped))
    require(mismatches == 0, f"seed-42 replay differs from the release in {mismatches} individuals")
    for person in shipped:
        require("friend_id" in person and "enemy_id" in person,
                "released population is missing the friend/enemy edges")


def load_individuals(source: Path) -> list[dict]:
    random.seed(GENERATION_SEED)
    return json.loads((source / "graph_bios_data/individuals.json").read_text())


def build_biographies(bios, individuals: list[dict]) -> list[list[str]]:
    """``build_bios_multi_permute`` output aligned to (id, rep).

    The generator builds and shuffles the single-biography set before the multi set; both
    calls are replayed so the RNG stream matches. Only the multi set is used.
    """
    single = bios.build_bios_single(individuals)
    random.shuffle(single)
    flat = bios.build_bios_multi_permute(individuals, N_MULTI)
    require(len(flat) == POPULATION * N_MULTI, "biography count does not match population")
    return [flat[i * N_MULTI:(i + 1) * N_MULTI] for i in range(POPULATION)]


def build_questions(qa, individuals: list[dict]) -> dict[int, list[dict]]:
    """One-hop QA for the six biography attributes, from the released templates."""
    wanted = {attr["key"]: attr for attr in qa.ATTRIBUTES}
    require(not set(ATTRIBUTES) - set(wanted), "released QA templates lack an attribute")
    questions: dict[int, list[dict]] = {}
    for person in individuals:
        rows = []
        for key in ATTRIBUTES:
            record = qa.make_record(person, [], wanted[key], individuals)
            require(record["hops"] == 1 and record["attr"] == key, "unexpected QA record shape")
            rows.append(record)
        questions[person["id"]] = rows
    return questions


def strip_answer_cue(prompt: str) -> str:
    """Drop the released prompt's trailing ' Answer:'; the assistant slot marks the answer."""
    return prompt[:-len(" Answer:")] if prompt.endswith(" Answer:") else prompt


def attribute_surface(person: dict, attr: str) -> str:
    if attr == "birthday":
        return f"{person['birthmonth']} {person['birthday']}, {person['birthyear']}"
    return person[{"birthcity": "birthcity", "university": "university", "major": "field",
                   "employer": "company1name", "employer_city": "company1city"}[attr]]


def build_probe(person: dict, biography: str, attr: str) -> dict | None:
    """The biography cut just before the attribute value; None if the value is not unique."""
    value = attribute_surface(person, attr)
    if biography.count(value) != 1:
        return None
    prefix = biography[:biography.index(value)]
    if not prefix.strip():
        return None
    return {"prefix": prefix, "value": value}


def chat_ids(tokenizer, messages, *, add_generation_prompt: bool) -> list[int]:
    value = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt,
        enable_thinking=False, return_dict=False)
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if value and isinstance(value[0], list):
        require(len(value) == 1, "native chat template returned a batch")
        value = value[0]
    require(isinstance(value, list) and value
            and all(type(token) is int and token >= 0 for token in value),
            "native chat template returned invalid token IDs")
    return value


def template_fingerprint(tokenizer) -> str:
    template = getattr(tokenizer, "chat_template", None)
    require(isinstance(template, str) and bool(template), "tokenizer has no native chat template")
    return sha_bytes(template.encode())


def serialize(*, prompt: str, response: str, supervised_suffix: str | None,
              stratum: str, record_id: str, group_id: str, person_id: int,
              attribute: str | None, tokenizer, template_sha: str) -> dict:
    """One ``canonical_sft_v1`` record.

    With ``supervised_suffix`` (a cloze probe) only that tail of the response is supervised:
    the template's terminal tokens are excluded, otherwise the probe would ask the model to
    end the turn mid-biography.
    """
    messages = [{"role": "user", "content": prompt}]
    prefix = chat_ids(tokenizer, messages, add_generation_prompt=True)
    full = chat_ids(tokenizer, messages + [{"role": "assistant", "content": response}],
                    add_generation_prompt=False)
    require(full[:len(prefix)] == prefix and len(full) > len(prefix),
            f"{record_id}: assistant turn does not extend its generation prefix")
    if supervised_suffix is None:
        supervised_from, supervised_to = len(prefix), len(full)
    else:
        head = response[:len(response) - len(supervised_suffix)]
        partial = chat_ids(tokenizer, messages + [{"role": "assistant", "content": head}],
                           add_generation_prompt=False)
        # partial = P + H + T and full = P + H + V + T (T = terminal block): the common
        # prefix gives P + H, the common suffix gives T, and V lies between them.
        boundary = len(prefix)
        while (boundary < len(partial) and boundary < len(full)
               and partial[boundary] == full[boundary]):
            boundary += 1
        tail = 0
        while (tail < len(partial) - boundary and tail < len(full) - boundary
               and partial[len(partial) - 1 - tail] == full[len(full) - 1 - tail]):
            tail += 1
        supervised_from, supervised_to = boundary, len(full) - tail
        require(len(prefix) < supervised_from < supervised_to <= len(full),
                f"{record_id}: cloze boundary did not land inside the response")
        require(not (set(full[supervised_from:supervised_to]) & set(tokenizer.all_special_ids)),
                f"{record_id}: cloze supervises a special token")
    labels = ([-100] * supervised_from + full[supervised_from:supervised_to]
              + [-100] * (len(full) - supervised_to))
    special = set(tokenizer.all_special_ids)
    terminal = []
    for token in reversed(full):
        if token in special:
            terminal.append(token)
        elif terminal:
            break
    require(bool(terminal), f"{record_id}: serialized turn lacks a terminal special token")
    return {
        "id": record_id,
        "group_id": group_id,
        "task": stratum,
        "split": "train" if stratum.endswith(":train") else "eval",
        "source_index": person_id,
        "source_record_id": record_id,
        "raw_record_sha256": sha_bytes(canonical([prompt, response])),
        "prompt_sha256": sha_bytes(prompt.encode()),
        "prompt_format": "native_qwen_chat",
        "enable_thinking": False,
        "references": [supervised_suffix if supervised_suffix is not None else response],
        "selected_reference": 0,
        "generation_stop_ids": list(reversed(terminal)),
        "input_ids": full,
        "labels": labels,
        "route_mask": [True] * len(full),
        "metadata": {
            "serialized_tokens": len(full),
            "assistant_tokens": sum(label != -100 for label in labels),
            "model": MODEL,
            "revision": REVISION,
            "chat_template_sha256": template_sha,
            "stratum": stratum,
            "individual_id": person_id,
            **({"attribute": attribute} if attribute else {}),
            **({"scoring": "nll_only"} if supervised_suffix is not None else {}),
        },
    }


def qa_record(tokenizer, template_sha, pid, row, stratum, record_id):
    return serialize(prompt=strip_answer_cue(row["prompt"]), response=row["answer"],
                     supervised_suffix=None, stratum=stratum, record_id=record_id,
                     group_id=f"kbio:individual:{pid:06d}", person_id=pid,
                     attribute=row["attr"], tokenizer=tokenizer, template_sha=template_sha)


def load_tokenizer(path: str | None):
    from transformers import AutoTokenizer
    if path:
        return AutoTokenizer.from_pretrained(path, local_files_only=True)
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def stratum_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["metadata"]["stratum"]] = counts.get(row["metadata"]["stratum"], 0) + 1
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Clean composition-bound checkout at the pinned commit")
    parser.add_argument("--individuals", type=int, required=True, help="Population size (even, <= 100000)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", default=None,
                        help=f"Local {MODEL}@{REVISION[:8]} snapshot (default: the hub)")
    args = parser.parse_args()

    started = time.time()
    require(args.individuals >= 2 and args.individuals % 2 == 0, "population must be even")
    half = args.individuals // 2
    require(half <= SPLIT_POINT, f"population exceeds the released halves ({SPLIT_POINT} each)")

    source = Path(args.source).resolve()
    bios, qa = bind_source(source)
    verify_sampler_matches_release(bios, json.loads((source / "graph_bios_data/individuals.json").read_text()))
    individuals = load_individuals(source)
    biographies = build_biographies(bios, individuals)
    questions = build_questions(qa, individuals)

    seen_ids = list(range(0, half))
    heldout_ids = list(range(SPLIT_POINT, SPLIT_POINT + half))
    tokenizer = load_tokenizer(args.tokenizer)
    template_sha = template_fingerprint(tokenizer)
    fullname = bios._fullname

    train_rows: list[dict] = []
    for pid in seen_ids + heldout_ids:
        name = fullname(individuals[pid])
        for rep, text in enumerate(biographies[pid]):
            train_rows.append(serialize(
                prompt=BIO_PROMPT.format(name=name), response=text, supervised_suffix=None,
                stratum="bio:train", record_id=f"kbio:bio:{pid:06d}:{rep:d}",
                group_id=f"kbio:individual:{pid:06d}", person_id=pid, attribute=None,
                tokenizer=tokenizer, template_sha=template_sha))
    for pid in seen_ids:
        for row in questions[pid]:
            train_rows.append(qa_record(tokenizer, template_sha, pid, row, "qa:train",
                                        f"kbio:qa:{pid:06d}:{row['attr']}"))
    print(json.dumps({"event": "train_serialized", "records": len(train_rows),
                      "elapsed_seconds": round(time.time() - started, 1)}), flush=True)

    dev_rows: list[dict] = []
    for stratum, ids in (("qa:heldout", heldout_ids[:DEV_HELDOUT]), ("qa:seen", seen_ids[:DEV_SEEN])):
        for pid in ids:
            for row in questions[pid]:
                dev_rows.append(qa_record(tokenizer, template_sha, pid, row, stratum,
                                          f"kbio:dev:{stratum}:{pid:06d}:{row['attr']}"))

    probe_rows: list[dict] = []
    for stratum, ids in (("probe:heldout", heldout_ids[:PROBE_HELDOUT]),
                         ("probe:seen", seen_ids[:PROBE_SEEN])):
        for pid in ids:
            biography = biographies[pid][0]
            name = fullname(individuals[pid])
            for attr in ATTRIBUTES:
                cut = build_probe(individuals[pid], biography, attr)
                if cut is None:
                    continue
                probe_rows.append(serialize(
                    prompt=BIO_PROMPT.format(name=name),
                    response=cut["prefix"] + cut["value"], supervised_suffix=cut["value"],
                    stratum=stratum, record_id=f"kbio:probe:{stratum}:{pid:06d}:{attr}",
                    group_id=f"kbio:individual:{pid:06d}", person_id=pid, attribute=attr,
                    tokenizer=tokenizer, template_sha=template_sha))

    every = train_rows + dev_rows + probe_rows
    longest = max(row["metadata"]["serialized_tokens"] for row in every)
    require(longest <= MAX_LENGTH, f"a record has {longest} tokens (> {MAX_LENGTH}); truncation is not allowed")
    ids = [row["id"] for row in every]
    require(len(set(ids)) == len(ids), "record ids are not unique")

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows), ("probe", probe_rows)):
        path = output / f"{split}.jsonl"
        write_jsonl(path, rows)
        splits[split] = {"path": path.name, "records": len(rows), "sha256": sha_file(path),
                         "strata": stratum_counts(rows)}
    manifest = {
        "schema": SCHEMA,
        "record_format": "canonical_sft_v1",
        "model": MODEL,
        "revision": REVISION,
        "chat_template_sha256": template_sha,
        "source": {"repository": SOURCE_REPOSITORY, "revision": SOURCE_REVISION,
                   "released_individuals_sha256": INDIVIDUALS_SHA256, "generation_seed": GENERATION_SEED},
        "scale": {
            "individuals": args.individuals,
            "facts": args.individuals * len(ATTRIBUTES),
            "attributes_per_individual": len(ATTRIBUTES),
            "train_half_ids": [seen_ids[0], seen_ids[-1]],
            "eval_half_ids": [heldout_ids[0], heldout_ids[-1]],
            "biography_reps_per_individual": N_MULTI,
        },
        "splits": splits,
        "lengths": {"max_length": MAX_LENGTH,
                    "train_supervised_tokens": sum(r["metadata"]["assistant_tokens"] for r in train_rows)},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "population_built", "individuals": args.individuals,
                      **{f"{k}_records": v["records"] for k, v in splits.items()},
                      "train_sha256": splits["train"]["sha256"],
                      "elapsed_seconds": round(time.time() - started, 1)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
