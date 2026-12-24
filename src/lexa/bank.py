from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import json


@dataclass(frozen=True)
class Vocabulary:
    """The n-gram keys of a lexical bank.

    Row zero is the no-lookup sentinel; keys map to rows 1..K. Negative tokens reset the
    n-gram history. ``hashing`` is the canonical JSON of an ``engram_hash_v1`` spec
    (``lexa.hash_routing``), empty for exact addressing. A hashed vocabulary's ``keys``
    are row placeholders that no token stream can match, so every row-count consumer
    sees K rows and every exact-match path finds zero hits.
    """
    keys: tuple[tuple[int, ...], ...]
    max_order: int
    hashing: str = ""

    def __post_init__(self):
        if self.max_order < 1 or len(set(self.keys)) != len(self.keys):
            raise ValueError("Invalid order or duplicate keys")
        if any(not k or len(k) > self.max_order or min(k) < 0 for k in self.keys):
            raise ValueError("Invalid key")
        if self.hashing:
            from .hash_routing import validate_hashed_vocabulary
            validate_hashed_vocabulary(self)

    @property
    def hashed(self):
        return bool(self.hashing)

    def hash_addressing(self):
        """The hash spec dict for hashed addressing; None for exact keys."""
        if not self.hashing:
            return None
        return json.loads(self.hashing)

    @cached_property
    def key_index(self):
        return {key: index + 1 for index, key in enumerate(self.keys)}

    @classmethod
    def mine(cls, sequences, capacity, max_order=3, min_count=1):
        """Frequency-ranked n-grams (ties broken by the key), the top ``capacity`` kept."""
        if capacity < 0 or min_count < 1 or max_order < 1:
            raise ValueError("Invalid mining configuration")
        counts = Counter()
        for seq in sequences:
            history = []
            for token in seq:
                if token < 0:
                    history = []
                    continue
                history = (history + [int(token)])[-max_order:]
                counts.update(tuple(history[-n:]) for n in range(1, len(history)+1))
        ranked = sorted((k for k, c in counts.items() if c >= min_count),
                        key=lambda k: (-counts[k], k))
        return cls(tuple(ranked[:capacity]), max_order)

    def routes(self, sequences):
        """Reference sum routing: per position, the rows of its causal 1..max_order-grams (0 = miss)."""
        if self.hashing:
            from .hash_routing import python_hashed_routes
            return python_hashed_routes(self.hash_addressing(), sequences)
        index = self.key_index
        width = self.max_order
        result = []
        for seq in sequences:
            history, rows = [], []
            for token in seq:
                if token < 0:
                    history = []
                    rows.append([0]*width)
                    continue
                history = (history + [int(token)])[-self.max_order:]
                hits = [index.get(tuple(history[-n:]), 0) for n in range(1, len(history)+1)]
                rows.append(hits + [0]*(width-len(hits)))
            result.append(rows)
        return result

    def to_dict(self):
        result = {"keys": [list(k) for k in self.keys], "max_order": self.max_order}
        if self.hashing:
            result["hash_addressing"] = self.hash_addressing()
        return result

    @classmethod
    def from_dict(cls, obj):
        keys = tuple(tuple(k) for k in obj["keys"])
        if obj.get("hash_addressing") is not None:
            from .hash_routing import canonical_spec
            return cls(keys, obj["max_order"], hashing=canonical_spec(obj["hash_addressing"]))
        return cls(keys, obj["max_order"])
