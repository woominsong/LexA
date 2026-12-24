"""Canonical token IDs for lexical routing only (``token-canonical-lower-ws-v1``).

The canonical view applies only ``str.lower()`` and ASCII-whitespace collapse/trim. There is no NFKC/NFD,
no accent stripping, no stopword deletion and no semantic clustering, so ``²``/``₂``/``2``, full-width and
ASCII forms, and accented/plain letters stay in different classes ("É" and "é" share a class: that is
lowercasing, not accent removal).

The backbone input IDs, labels, prompts and detokenization are never changed; only the n-gram router (and
the miner that builds its bank) looks tokens up through ``map[raw_id]``. Positions are unchanged: a token is
replaced, never dropped. Rule, per raw token ID of the pinned tokenizer (the map covers every embedding row):

1. special / added tokens and embedding rows past the tokenizer keep a unique raw identity;
2. an ordinary token is decoded on its own with cleanup disabled. It keeps a unique raw identity when the
   text is empty, contains U+FFFD (a partial UTF-8 byte fragment), or is not reversibly decoded (re-encoding
   the decoded text does not give back exactly this one token);
3. otherwise ``str.lower() -> collapse runs of ASCII space/tab/CR/LF to one space -> strip outer ASCII
   spaces``; a whitespace-only token becomes the single-space text " " (it is NOT dropped);
4. tokens with identical normalized text share one class, keyed in two disjoint namespaces
   ``("text", s)`` / ``("raw", id)``. The canonical ID of a text class is its smallest member whose own
   decoded text equals ``s`` when one exists, else its smallest member; a raw class is its own ID.

The map is idempotent, in range, fixes every special ID, and is bound by the SHA-256 of its compact JSON
ID list (``lexa.token_canonical_map.v1``); configs, banks and checkpoints carry that hash. The identity map
(``token-identity-v1``) reproduces raw-ID banks.
"""
import hashlib
import json
import platform
import re
import unicodedata
from pathlib import Path

CANONICAL_VERSION = "token-canonical-lower-ws-v1"
IDENTITY_VERSION = "token-identity-v1"
VERSIONS = (CANONICAL_VERSION, IDENTITY_VERSION)
SCHEMA = "lexa.token_canonical_map.v1"
_ASCII_WS_RUN = re.compile(r"[ \t\r\n]+")
REPLACEMENT = "�"


def normalize_text(text):
    """Normalized routing text of one decoded token, or None when it keeps its raw identity."""
    if not text or REPLACEMENT in text:
        return None
    value = _ASCII_WS_RUN.sub(" ", text.lower())
    if value == " ":
        return " "          # whitespace-only token: the canonical single space, never dropped
    value = value.strip(" ")
    return value if value else None


def map_sha256(values):
    """Binding hash of a map: SHA-256 of its compact JSON ID list."""
    return hashlib.sha256(json.dumps([int(v) for v in values], separators=(",", ":")).encode()).hexdigest()


def classes_to_map(keys, exact=()):
    """``keys[i]`` is the class key of raw ID i; canonical ID = smallest exact member, else smallest member."""
    first, preferred = {}, {}
    exact = set(exact)
    for index, key in enumerate(keys):
        first.setdefault(key, index)
        if index in exact:
            preferred.setdefault(key, index)
    return [preferred.get(key, first[key]) for key in keys]


def build_canonical_map(texts, preserved, reversible=None):
    """Canonical map from per-ID decoded texts.

    ``texts[i]``: separately decoded text of raw ID i (None if not decodable); ``preserved``: special/added
    IDs; ``reversible[i]`` (optional): whether re-encoding ``texts[i]`` gives back exactly ``[i]``.
    Returns ``(map, stats, keys)``.
    """
    keys, exact = [], []
    reasons = {"special": 0, "replacement_char": 0, "empty": 0, "not_reversible": 0, "text": 0}
    for index, text in enumerate(texts):
        if index in preserved:
            keys.append(("raw", index)); reasons["special"] += 1
            continue
        if text and REPLACEMENT in text:
            keys.append(("raw", index)); reasons["replacement_char"] += 1
            continue
        if not text:
            keys.append(("raw", index)); reasons["empty"] += 1
            continue
        if reversible is not None and not reversible[index]:
            keys.append(("raw", index)); reasons["not_reversible"] += 1
            continue
        normalized = normalize_text(text)
        if normalized is None:
            keys.append(("raw", index)); reasons["empty"] += 1
            continue
        keys.append(("text", normalized)); reasons["text"] += 1
        if text == normalized:
            exact.append(index)
    values = classes_to_map(keys, exact)
    sizes = {}
    for value in values:
        sizes[value] = sizes.get(value, 0) + 1
    whitespace = [i for i, key in enumerate(keys) if key == ("text", " ")]
    stats = {"rows": len(values), "preserved_raw": {k: v for k, v in reasons.items() if k != "text"},
             "normalized_text_tokens": reasons["text"],
             "canonical_ids": len(sizes), "changed_ids": sum(1 for i, v in enumerate(values) if v != i),
             "merged_classes": sum(1 for size in sizes.values() if size > 1),
             "tokens_in_merged_classes": sum(size for size in sizes.values() if size > 1),
             "largest_class": max(sizes.values()) if sizes else 0,
             "whitespace_only_tokens": len(whitespace),
             "whitespace_canonical_id": values[whitespace[0]] if whitespace else None}
    stats["vocabulary_merge_rate"] = stats["changed_ids"] / max(1, stats["rows"])
    return values, stats, keys


def tokenizer_texts(tokenizer, rows):
    """Separately decoded text of every raw ID (cleanup off); None past the tokenizer."""
    size = len(tokenizer)
    return [tokenizer.decode([index], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if index < size else None for index in range(rows)]


def reversible_ids(tokenizer, texts):
    """``[encode(texts[i]) == [i]]`` with the same tokenizer (no special tokens added)."""
    out = []
    for index, text in enumerate(texts):
        if not text:
            out.append(False)
            continue
        out.append(tokenizer.encode(text, add_special_tokens=False) == [index])
    return out


def preserved_ids(tokenizer, rows):
    """Special/added IDs and embedding rows past the tokenizer."""
    special = set(int(i) for i in getattr(tokenizer, "added_tokens_decoder", {}) or {})
    special |= set(int(i) for i in tokenizer.all_special_ids)
    special |= set(range(len(tokenizer), rows))
    return special


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


RULE = ("special/added/past-tokenizer IDs, U+FFFD/empty decodes and non-reversible decodes (encode(decode([i])) != "
        "[i]) keep raw identity; else decode alone (cleanup off) -> str.lower() -> collapse [ \\t\\r\\n]+ to ' ' -> "
        "strip outer ' '; whitespace-only -> ' '; no NFKC/NFD, no accent stripping; class keys ('text', s) / "
        "('raw', id); canonical ID = smallest member whose own decoded text equals s, else smallest member")


def make_map_artifact(model_path, rows, version=CANONICAL_VERSION):
    """Build the map artifact for the pinned tokenizer at ``model_path`` (``rows`` = embedding rows)."""
    import tokenizers
    import transformers
    from transformers import AutoTokenizer
    if version not in VERSIONS:
        raise ValueError(f"unknown token map version {version}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    special = preserved_ids(tokenizer, rows)
    if version == IDENTITY_VERSION:
        values, keys = list(range(rows)), None
        stats = {"rows": rows, "canonical_ids": rows, "changed_ids": 0, "vocabulary_merge_rate": 0.0}
    else:
        texts = tokenizer_texts(tokenizer, rows)
        values, stats, keys = build_canonical_map(texts, special, reversible_ids(tokenizer, texts))
    files = {name: _file_sha(Path(model_path) / name) for name in
             ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
             if (Path(model_path) / name).is_file()}
    record = {"version": version, "rows": rows, "tokenizer_length": len(tokenizer),
              "preserved_special_ids": sorted(i for i in special if i < len(tokenizer)),
              "tokenizer_files_sha256": files, "unicodedata_version": unicodedata.unidata_version,
              "python": platform.python_version(), "tokenizers": tokenizers.__version__,
              "transformers": transformers.__version__,
              "rule": RULE if version == CANONICAL_VERSION else "identity",
              "stats": stats, "map_sha256": map_sha256(values)}
    return {"schema": SCHEMA, "record": record, "map": values}, keys


def validate_map(values, record=None):
    """Structural invariants of a routing map (in range, idempotent, specials fixed)."""
    rows = len(values)
    for index, value in enumerate(values):
        if type(value) is not int or not 0 <= value < rows or values[value] != value:
            raise ValueError(f"token map entry {index} -> {value} is not an idempotent class ID")
    if record is not None:
        if record.get("rows") != rows:
            raise ValueError("token map length differs from its record")
        for special in record.get("preserved_special_ids", []):
            if values[special] != special:
                raise ValueError(f"special token {special} is not preserved by the map")
        if record.get("version") == IDENTITY_VERSION and any(v != i for i, v in enumerate(values)):
            raise ValueError("identity map is not the identity")


def load_map(path, expected_sha256=None, expected_version=None):
    """Load and fully validate a map artifact; returns ``(map list, record)``."""
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} artifact")
    values, record = payload["map"], payload["record"]
    digest = map_sha256(values)
    if digest != record.get("map_sha256"):
        raise ValueError("token map content differs from its recorded map_sha256")
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"token map sha256 {digest} differs from the declared {expected_sha256}")
    if expected_version is not None and record.get("version") != expected_version:
        raise ValueError(f"token map version {record.get('version')} differs from {expected_version}")
    if record.get("version") not in VERSIONS:
        raise ValueError("unknown token map version")
    validate_map(values, record)
    return values, record


def spec_of(config):
    """Validated ``token_canonicalization`` config block, or None (raw-ID routing)."""
    spec = config.get("token_canonicalization")
    if spec is None:
        return None
    if (not isinstance(spec, dict) or set(spec) != {"version", "map_path", "map_sha256"}
            or spec["version"] not in VERSIONS or not isinstance(spec["map_path"], str)
            or not isinstance(spec["map_sha256"], str) or len(spec["map_sha256"]) != 64):
        raise ValueError("token_canonicalization needs exactly version, map_path, map_sha256 "
                         f"(version one of {list(VERSIONS)})")
    return spec


def apply_map(tokens, table):
    """Routing view of a token tensor: nonnegative IDs through ``table``; negatives (masked/reset) kept."""
    import torch
    if tokens.numel() and tokens.device.type == "cpu" and int(tokens.max()) >= table.numel():
        raise ValueError("token ID outside the canonical map")
    mapped = table[tokens.clamp(min=0)]
    return torch.where(tokens >= 0, mapped, tokens)
