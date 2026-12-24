"""Device-side exact sum routing.

Every lexical key ``(k_1, ..., k_n)`` (oldest first) is encoded as the exact integer
``n * B**n + sum_j d_j * B**j`` with ``d_0 = k_n`` (the newest token) and ``B = max key
token + 2``. Different orders occupy disjoint ranges, so the code is a bijection on
(order, digits): there are no hash collisions to check. A query token that no key
contains is mapped to the digit ``B - 1``, which no key uses, so an n-gram containing it
cannot match. The sorted key codes are searched with ``torch.searchsorted``; a lookup
is a hit only when the stored code equals the query code exactly.

The result equals :meth:`lexa.bank.Vocabulary.routes`. No operation reads a device
value on the host.
"""
import torch

from .bank import Vocabulary

_CODE_LIMIT = 2 ** 62


class GpuRouteTable:
    """Exact sorted n-gram codes for one vocabulary on one device."""

    def __init__(self, vocabulary: Vocabulary, device):
        if not vocabulary.keys:
            raise ValueError("Device routes need a nonempty vocabulary")
        self.max_order = int(vocabulary.max_order)
        self.width = self.max_order
        self.capacity = len(vocabulary.keys)
        self.max_token = max(max(key) for key in vocabulary.keys)
        self.base = self.max_token + 2
        if (self.max_order + 1) * self.base ** self.max_order >= _CODE_LIMIT:
            raise ValueError("Vocabulary codes do not fit in int64")
        codes = [self.encode(key) for key in vocabulary.keys]
        order = sorted(range(len(codes)), key=codes.__getitem__)
        self.device = torch.device(device)
        self.codes = torch.tensor([codes[i] for i in order], dtype=torch.long, device=self.device)
        # One-based row ids: row zero stays the sentinel, exactly as Vocabulary.key_index.
        self.rows = torch.tensor([i + 1 for i in order], dtype=torch.long, device=self.device)
        if self.codes.numel() > 1 and not bool((self.codes[1:] > self.codes[:-1]).all()):
            raise ValueError("Vocabulary codes are not unique")
        self.powers = torch.tensor([self.base ** j for j in range(self.max_order)],
                                   dtype=torch.long, device=self.device)
        self.prefix = torch.tensor([(n + 1) * self.base ** (n + 1) for n in range(self.max_order)],
                                   dtype=torch.long, device=self.device)

    def encode(self, key) -> int:
        """Exact integer code of one n-gram given oldest token first."""
        n = len(key)
        value = n * self.base ** n
        for j, token in enumerate(reversed(key)):
            if not 0 <= token <= self.max_token:
                raise ValueError("Key token outside the encoded range")
            value += int(token) * self.base ** j
        return value

    def lookup(self, codes: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """One-based row id for each code, zero where absent or ``valid`` is false."""
        index = torch.searchsorted(self.codes, codes).clamp_max_(self.codes.numel() - 1)
        hit = self.codes[index].eq(codes) & valid
        return torch.where(hit, self.rows[index], torch.zeros_like(index))

    def routes_from_windows(self, tokens: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        """Routes for ``tokens[t, j]`` = the token ``j`` positions before token ``t``.

        ``available[t, j]`` says whether that position exists in the sequence
        (position >= 0).  Column ``j = 0`` is the token itself and must be
        available for every row that is routed.
        """
        if tokens.shape[-1] != self.max_order or available.shape != tokens.shape:
            raise ValueError("Device route windows must have max_order columns")
        tokens = tokens.long()
        digits = torch.where(tokens.ge(0) & tokens.le(self.max_token), tokens,
                             torch.full_like(tokens, self.base - 1))
        # Order n uses digits 0..n-1: a cumulative sum of d_j * B**j along j.
        partial = torch.cumsum(digits * self.powers, dim=-1)
        codes = partial + self.prefix
        # The n-gram of order n exists iff the oldest of its n positions does;
        # a missing position also makes every higher order missing.
        valid = torch.cumprod(available.to(torch.long), dim=-1).bool()
        return self.lookup(codes, valid)


def padded_batch_windows(tokens: torch.Tensor, max_order: int):
    """Causal windows of a ``[batch, length]`` token tensor where negative ids reset history.

    ``window[b, t, j]`` is the token ``j`` positions before ``t``; ``available`` is true only
    while every position from ``t - j`` to ``t`` exists and is nonnegative, which is exactly the
    history :meth:`lexa.bank.Vocabulary.routes` keeps after a reset.
    """
    batch, length = tokens.shape
    window = torch.full((batch, length, max_order), -1, dtype=torch.long, device=tokens.device)
    window[..., 0] = tokens
    for j in range(1, max_order):
        window[:, j:, j] = tokens[:, :length - j]
    valid = window.ge(0)
    available = torch.cumprod(valid.to(torch.long), dim=-1).bool()
    return window, available


def batch_routes(table: GpuRouteTable, tokens: torch.Tensor) -> torch.Tensor:
    """``Vocabulary.routes`` for a padded ``[batch, length]`` tensor, on the tensor's device.

    Negative entries reset history and route to zero, like the Python loop.
    """
    window, available = padded_batch_windows(tokens.long(), table.max_order)
    return table.routes_from_windows(window, available)
