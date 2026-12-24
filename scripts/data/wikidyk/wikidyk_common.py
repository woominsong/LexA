"""Shared constants, hashing helpers and the record serializer of the WikiDYK builders.

Records follow the canonical SFT format read by ``lexa.data``: ``input_ids``, ``labels``
(``-100`` = not supervised), ``route_mask`` and ``metadata``. Serialization for the
Qwen2.5-1.5B Base tokenizer::

    fact : <fact><EOS>                       every token after the first supervised
    QA   : <question>\\nAnswer: <answer><EOS>  prompt masked; answer tokens and EOS supervised

A single space follows ``Answer:`` so that ``:`` is always its own token and the trained
answer boundary matches the standalone generation prompt ``question + "\\nAnswer:"``.
The QA boundary comes from the joint tokenization's character offsets: every token that
covers an answer character is supervised. No BOS, no chat template, one native EOS.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import string

MODEL = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
EOS_ID = 151643
SOURCE_DATASET = "YWZBrandon/wikidyk_exp"
SOURCE_REVISION = "200359709de8c5c7d69d2902e4fa4a8d6d8d0aca"
SOURCE_FILENAME = ("wikidyk2022-2025_01082025_gpt-4o_evalv2_pages_formatted_combined_v2"
                   "_trainqas.json")
SOURCE_SHA256 = "2a80a018f03a126ef5c31fced1d4596e312018590ff4c018227753d67fbeed61"
# train.jsonl written by build_base.py; the split and the teacher inputs are bound to it.
BASE_TRAIN_SHA256 = "d614e2a2e69ee6beb9751375fb7088fe0c8b4392e45027e62f5a70354798a550"
PROMPT_TEMPLATE = "{input_str}\nAnswer:"
ANSWER_SEPARATOR = " "
FINAL_MARKER = "### Final answer:"
PRIMARY = ("reliability", "generality", "paraphrase", "portability", "locality")
SUPPLEMENTARY = ("factual", "counterfactual", "alternative")
# Fields of a released entry that training-side code may read. The official ``eval``
# entries are read only by build_base.py (evaluation file) and split.py (to keep
# test-adjacent questions out of the held-out split).
TRAINING_FIELDS = ("case_id", "fact", "year", "month", "date", "generated_qas")


def require(value: bool, message: str) -> None:
    if not value:
        raise SystemExit(message)


def sha_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sha_json(value) -> str:
    return sha_text(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def dumps_line(record: dict) -> bytes:
    """One JSONL line in the convention of every hashed output here."""
    return (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode()


def write_lines(path: Path, lines) -> str:
    """Write byte lines atomically; return the file's sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as handle:
        for line in lines:
            handle.write(line)
    tmp.rename(path)
    return sha_file(path)


def read_jsonl(path) -> list[dict]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_source(path) -> list:
    require(sha_file(path) == SOURCE_SHA256, f"{path} is not the pinned WikiDYK release "
            f"{SOURCE_DATASET}@{SOURCE_REVISION}/{SOURCE_FILENAME}")
    raw = json.loads(Path(path).read_text())
    require(isinstance(raw, list) and raw, "source is not a nonempty list")
    return raw


def training_view(raw: list) -> list:
    """The released entries restricted to their training fields (no official eval entries)."""
    view = [{k: v for k, v in datum.items() if k in TRAINING_FIELDS} for datum in raw]
    assert all("eval" not in datum for datum in view)
    return view


def normalize(text: str) -> str:
    """WikiDYK ``normalize_answer``: lower case, drop punctuation and articles."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def official_fact_text(fact: str) -> str:
    """WikiDYK's fact transform, including its ``startswith("that")`` without a space."""
    text = fact
    if text.startswith("that"):
        text = text[4:]
    if text.endswith("?"):
        text = text[:-1]
    return text.strip()


def references(payload) -> list[str]:
    """A released answer is a list or a bare string; a string is a singleton."""
    if payload is None:
        return []
    values = [payload] if isinstance(payload, str) else list(payload)
    return [str(v).strip() for v in values if v is not None and str(v).strip()]


class Serializer:
    def __init__(self, tokenizer, special_ids: set[int], eos_id: int, template_sha: str):
        self.tokenizer = tokenizer
        self.special_ids = special_ids
        self.eos_id = eos_id
        self.template_sha = template_sha

    def encode(self, text: str, *, offsets: bool = False):
        out = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=offsets)
        ids = list(out["input_ids"])
        # A literal special-token string inside released or generated text would be parsed
        # as the special id; the build stops instead of routing it.
        require(not any(token in self.special_ids for token in ids),
                f"text contains a special-token string: {text[:120]!r}")
        return (ids, [tuple(pair) for pair in out["offset_mapping"]]) if offsets else ids

    def metadata(self, ids, labels, stratum, extra):
        return {"serialized_tokens": len(ids),
                "assistant_tokens": sum(label != -100 for label in labels),
                "model": MODEL, "revision": REVISION,
                "chat_template_sha256": self.template_sha, "stratum": stratum, **extra}

    def fact(self, text: str):
        ids = self.encode(text) + [self.eos_id]
        require(len(ids) >= 3, f"fact too short after serialization: {text!r}")
        labels = [-100] + ids[1:]
        return ids, labels

    def qa(self, question: str, answer: str):
        """Joint tokenization; supervise every token covering an answer character, then EOS."""
        prompt = PROMPT_TEMPLATE.format(input_str=question)
        full = prompt + ANSWER_SEPARATOR + answer
        ids, offsets = self.encode(full, offsets=True)
        boundary = len(prompt)
        first = next((i for i, (start, end) in enumerate(offsets) if end > boundary), None)
        require(first is not None and first > 0,
                f"QA answer is empty or swallows the prompt: {full!r}")
        straddles = offsets[first][0] < boundary
        standalone = self.encode(prompt)
        labels = [-100] * first + ids[first:]
        ids = ids + [self.eos_id]
        labels = labels + [self.eos_id]
        return ids, labels, {"prompt_tokens": first, "first_answer_token_straddles": straddles,
                             "standalone_prompt_tokens": len(standalone)}


def load_serializer(model_path):
    """Serializer and tokenizer of the pinned Qwen2.5-1.5B snapshot directory."""
    from transformers import AutoTokenizer

    path = Path(model_path).resolve()
    require(path.name == REVISION, f"{path} is not the {MODEL} snapshot {REVISION}")
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    require(tokenizer.is_fast, "a fast tokenizer is required for offset-based masking")
    require(tokenizer.bos_token_id is None and tokenizer.eos_token_id == EOS_ID,
            "tokenizer BOS/EOS differ from the pinned snapshot")
    template = getattr(tokenizer, "chat_template", None)
    require(isinstance(template, str) and template, "tokenizer has no chat template to fingerprint")
    special = set(int(i) for i in tokenizer.all_special_ids)
    special |= {int(i) for i, token in tokenizer.added_tokens_decoder.items() if token.special}
    return Serializer(tokenizer, special, EOS_ID, sha_text(template)), tokenizer
