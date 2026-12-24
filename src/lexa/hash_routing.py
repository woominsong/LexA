"""Engram-inspired hashed n-gram addressing for LexA lexical rows (``engram_hash_v1``).

Exact LexA routes a causal 1..max_order-gram to a row only when that n-gram is a
mined bank key.  This module is the separately named alternative
``engram_hash_v1``: every eligible n-gram is hashed into a fixed, prime-sized
row segment of its order, following the addressing of DeepSeek Engram
(``engram_demo_v1.py``, ``NgramHashMapping``):

* canonical ids: routing reads the same canonical token view as exact LexA
  (``lexa.token_canonical``, the lower-ws map), which plays the role of
  Engram's ``CompressedTokenizer`` normalization;
* seeded odd multipliers per n-gram position, drawn exactly as Engram does
  (``numpy.random.default_rng(seed + 10007 * layer_id)``, ``r * 2 + 1`` with
  ``r < (int64_max // token_bound) // 2``, so ``token * multiplier`` never
  overflows int64);
* ``mix = x_t * m_0 XOR x_{t-1} * m_1 XOR ...`` and ``row = mix mod p_n``;
* one prime-sized table per (order, head), primes distinct across tables.

Differences from Engram, all deliberate and recorded in the spec:

* orders 1..max_order (Engram hashes 2- and 3-grams only); exact routing includes
  unigrams, so hashed routing does too;
* one head per order, so a token reads at most ``max_order`` rows, the same
  active-lookup ceiling as exact sum routing;
* primes are searched downward from ``budget // (orders * heads)`` so the total
  row count stays within the requested K (Engram searches upward);
* a position whose causal history is shorter than n (record start or a masked
  reset) has no order-n lookup, exactly as in exact routing (Engram hashes a pad
  id there); a window containing a token id >= ``exclude_token_min`` (Qwen
  special tokens) has no lookup, matching the exact miners' candidate exclusion;
* the rows feed LexA's own diagonal lexical cores, shared path, sites,
  optimizer and initialization; Engram's gating, short convolution and
  multi-head embedding concatenation are not used.

Row 0 remains the no-lookup sentinel; order n's rows are
``offset_n + 1 .. offset_n + p_n``.  A hashed ``Vocabulary`` holds ``rows``
placeholder keys ``(token_bound + i,)``: no token stream can match them, so any
exact-match consumer sees zero hits rather than wrong rows, while every
row-count consumer (cores, CPU lazy bank) sees K rows.
"""
from __future__ import annotations

import hashlib
import json

KIND = "engram_hash_v1"
ENGRAM_PRIME_1 = 10007
ENGRAM_REFERENCE = {
    "repository": "https://github.com/deepseek-ai/Engram",
    "file": "engram_demo_v1.py",
    "commit": "fb7f84a21f91223715394a33a1dc24bbfb7f788e",
    "file_sha256": "9d082070654df217e21bbca9926a4267bdf2cce7777aa6739747c24de30d2044",
}
INT64_MAX = (1 << 63) - 1
SPEC_FIELDS = {"kind", "seed", "layer_id", "prime_1", "token_bound", "max_order", "orders",
               "heads_per_order", "multipliers", "table_sizes", "offsets", "rows",
               "budget", "exclude_token_min", "placeholder_base", "reference"}


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def previous_prime(start: int, seen: set) -> int:
    """Largest prime <= start that is not in ``seen``."""
    candidate = start
    while candidate >= 2:
        if candidate not in seen and is_prime(candidate):
            return candidate
        candidate -= 1
    raise ValueError("no prime available below the table budget")


def engram_multipliers(seed: int, layer_id: int, max_order: int, token_bound: int) -> list[int]:
    """Engram's per-position odd multipliers (``NgramHashMapping.__init__``)."""
    import numpy as np
    m_max = int(np.iinfo(np.int64).max // token_bound)
    half_bound = max(1, m_max // 2)
    g = np.random.default_rng(int(seed + ENGRAM_PRIME_1 * int(layer_id)))
    r = g.integers(low=0, high=half_bound, size=(max_order,), dtype=np.int64)
    return [int(x) for x in (r * 2 + 1)]


def build_spec(budget: int, *, seed: int = 42, layer_id: int = 0, max_order: int = 3,
               token_bound: int = 151936, exclude_token_min: int | None = 151643) -> dict:
    """The full, self-describing hash spec for a K-row budget."""
    if budget < max_order or max_order < 1:
        raise ValueError("budget must allow one prime table per order")
    per_table = budget // max_order
    seen: set = set()
    sizes = []
    start = per_table
    for _ in range(max_order):
        prime = previous_prime(start, seen)
        seen.add(prime)
        sizes.append(prime)
        start = prime - 1
    offsets = [sum(sizes[:i]) for i in range(max_order)]
    spec = {
        "kind": KIND, "seed": int(seed), "layer_id": int(layer_id), "prime_1": ENGRAM_PRIME_1,
        "token_bound": int(token_bound), "max_order": int(max_order),
        "orders": list(range(1, max_order + 1)), "heads_per_order": 1,
        "multipliers": engram_multipliers(seed, layer_id, max_order, token_bound),
        "table_sizes": sizes, "offsets": offsets, "rows": sum(sizes), "budget": int(budget),
        "exclude_token_min": exclude_token_min, "placeholder_base": int(token_bound),
        "reference": dict(ENGRAM_REFERENCE),
    }
    validate_spec(spec)
    return spec


def canonical_spec(spec: dict) -> str:
    validate_spec(spec)
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def spec_sha256(spec: dict) -> str:
    return hashlib.sha256(canonical_spec(spec).encode()).hexdigest()


def validate_spec(spec: dict) -> None:
    if not isinstance(spec, dict) or set(spec) != SPEC_FIELDS or spec["kind"] != KIND:
        raise ValueError("hash_addressing must be a complete engram_hash_v1 spec")
    order = spec["max_order"]
    if (spec["orders"] != list(range(1, order + 1)) or spec["heads_per_order"] != 1
            or len(spec["multipliers"]) != order or len(spec["table_sizes"]) != order
            or len(spec["offsets"]) != order):
        raise ValueError("hash spec order/head layout is inconsistent")
    bound = spec["token_bound"]
    m_max = INT64_MAX // bound
    if any(type(m) is not int or m < 1 or m % 2 == 0 or m >= m_max for m in spec["multipliers"]):
        raise ValueError("hash multipliers must be odd and bounded so token*m fits int64")
    sizes = spec["table_sizes"]
    if (any(not is_prime(p) for p in sizes) or len(set(sizes)) != len(sizes)
            or spec["offsets"] != [sum(sizes[:i]) for i in range(order)]
            or spec["rows"] != sum(sizes) or spec["rows"] > spec["budget"]
            or spec["placeholder_base"] != bound):
        raise ValueError("hash tables must be distinct primes laid out within the budget")


def placeholder_keys(spec: dict) -> tuple:
    base = spec["placeholder_base"]
    return tuple((base + i,) for i in range(spec["rows"]))


def validate_hashed_vocabulary(vocabulary) -> None:
    spec = json.loads(vocabulary.hashing)
    validate_spec(spec)
    if vocabulary.hashing != canonical_spec(spec):
        raise ValueError("hashed vocabulary spec is not canonical JSON")
    if vocabulary.max_order != spec["max_order"]:
        raise ValueError("hashed vocabulary max_order differs from its spec")
    if vocabulary.keys != placeholder_keys(spec):
        raise ValueError("hashed vocabulary keys must be the spec's row placeholders")


def hashed_vocabulary(spec: dict):
    from .bank import Vocabulary
    return Vocabulary(placeholder_keys(spec), spec["max_order"], hashing=canonical_spec(spec))


def window_row(spec: dict, window) -> int:
    """Row (1-based, 0 = no lookup) of one causal window, oldest token first."""
    n = len(window)
    excluded = spec["exclude_token_min"]
    if excluded is not None and max(window) >= excluded:
        return 0
    m = spec["multipliers"]
    mix = window[-1] * m[0]
    for k in range(1, n):
        mix ^= window[-1 - k] * m[k]
    return spec["offsets"][n - 1] + mix % spec["table_sizes"][n - 1] + 1


def python_hashed_routes(spec: dict, sequences) -> list:
    """Reference implementation: sum-routing lanes (lane n-1 = order n)."""
    width = spec["max_order"]
    bound = spec["token_bound"]
    result = []
    for seq in sequences:
        history, rows = [], []
        for token in seq:
            if token < 0:
                history = []
                rows.append([0] * width)
                continue
            if token >= bound:
                raise ValueError("token id outside the hash token bound")
            history = (history + [int(token)])[-width:]
            lanes = [window_row(spec, history[-n:]) for n in range(1, len(history) + 1)]
            rows.append(lanes + [0] * (width - len(lanes)))
        result.append(rows)
    return result


def tensor_hashed_routes(spec: dict, tokens):
    """Vectorized ``python_hashed_routes`` on a padded ``[batch, length]`` long tensor.

    Negative ids are masked positions and reset the causal history, as in exact
    routing.  Returns ``[batch, length, max_order]`` int64 rows on ``tokens.device``.
    """
    import torch
    import torch.nn.functional as F
    if tokens.dtype != torch.long or tokens.dim() != 2:
        raise ValueError("hashed routing expects a 2-D int64 token tensor")
    if tokens.numel() and int(tokens.max()) >= spec["token_bound"]:
        raise ValueError("token id outside the hash token bound")
    width = spec["max_order"]
    length = tokens.shape[1]
    excluded = spec["exclude_token_min"]
    ok = torch.ones_like(tokens, dtype=torch.bool)
    mix = None
    lanes = []
    for k in range(width):
        x = tokens if k == 0 else F.pad(tokens, (k, 0), value=-1)[:, :length]
        ok = ok & x.ge(0)
        if excluded is not None:
            ok = ok & x.lt(excluded)
        term = x.clamp(min=0) * spec["multipliers"][k]
        mix = term if mix is None else torch.bitwise_xor(mix, term)
        row = spec["offsets"][k] + torch.remainder(mix, spec["table_sizes"][k]) + 1
        lanes.append(torch.where(ok, row, torch.zeros_like(row)))
    return torch.stack(lanes, dim=-1)


def addressing_config(config, vocabulary):
    """Bind the config's declared addressing to the vocabulary's (both directions).

    Absent ``lexical_addressing`` means exact addressing; a hashed vocabulary then
    fails.  Hashed addressing is declared as ``{"mode": "engram_hash_v1",
    "spec_sha256": H}`` and must name the vocabulary's own spec.
    """
    value = config.get("lexical_addressing")
    hashed = vocabulary is not None and getattr(vocabulary, "hashed", False)
    if value is None:
        if hashed:
            raise ValueError("Hashed vocabulary requires a lexical_addressing declaration")
        return None
    if (not isinstance(value, dict) or set(value) != {"mode", "spec_sha256"}
            or value["mode"] != KIND or not isinstance(value["spec_sha256"], str)):
        raise ValueError("lexical_addressing must be {mode: engram_hash_v1, spec_sha256}")
    if not hashed or spec_sha256(vocabulary.hash_addressing()) != value["spec_sha256"]:
        raise ValueError("lexical_addressing does not match the vocabulary's hash spec")
    return dict(value)

