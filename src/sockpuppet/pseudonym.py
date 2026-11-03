"""Consistent, format-preserving pseudonyms via format-preserving encryption.

Each value is split into a *template* (which positions are uppercase letters,
lowercase letters or digits, plus the literal characters around them) and the
variable characters. The variable characters are encrypted with a keyed
Feistel network over their mixed-radix value, so the result has exactly the
same template: "PT-00123" might become "QX-00948", "jane.doe@unibas.ch" might
become "xqbk.mwr@pqowsl.zr". Leading zeros of digit runs are kept, and the first
nonzero digit stays nonzero.

Because this is a keyed permutation (not a hash), it is
- collision-free: distinct real values always get distinct fakes;
- consistent: the same value gets the same fake in every table and run, with
  no registry of real values kept anywhere;
- reversible with the key (`reveal`), which the un-puppet step relies on.

The round function is SipHash-2-4, vectorized in numpy, so millions of values
are processed in seconds. Non-ASCII characters are kept as literals.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

_SIP_C = (0x736F6D6570736575, 0x646F72616E646F6D, 0x6C7967656E657261, 0x7465646279746573)
_M64 = (1 << 64) - 1

# Character classes: 0 literal, 1 uppercase, 2 lowercase, 3 first nonzero digit of
# a run, 4 any digit after that, 5 DNA base (A/C/G/T in barcode-like values).
_RADIX = np.array([1, 26, 26, 9, 10, 4], dtype=np.uint64)
# Alphabet of each character class (class 0 = literal, kept as is).
_ALPHABETS = [None, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz", "123456789", "0123456789", "ACGT"]
_TO_DIGIT = np.zeros((len(_ALPHABETS), 128), dtype=np.int64)    # [class, codepoint] -> digit
_FROM_DIGIT = np.zeros((len(_ALPHABETS), 26), dtype=np.int64)   # [class, digit] -> codepoint
for _c, _alpha in enumerate(_ALPHABETS):
    for _i, _ch in enumerate(_alpha or ""):
        _TO_DIGIT[_c, ord(_ch)] = _i
        _FROM_DIGIT[_c, _i] = ord(_ch)

ROUNDS = 8
SMALL_DOMAIN = 1 << 16  # below this, use an explicit keyed permutation table
MAX_BLOCK = 1 << 40  # keeps modular bias of the 64-bit round function negligible
CHUNK = 1 << 17


def siphash24(key: bytes, msg: bytes) -> int:
    """Reference SipHash-2-4 (pure Python), used to test the vectorized version."""
    k0 = int.from_bytes(key[:8], "little")
    k1 = int.from_bytes(key[8:16], "little")
    v = [k0 ^ _SIP_C[0], k1 ^ _SIP_C[1], k0 ^ _SIP_C[2], k1 ^ _SIP_C[3]]

    def rotl(x, b):
        return ((x << b) | (x >> (64 - b))) & _M64

    def sipround():
        v[0] = (v[0] + v[1]) & _M64; v[1] = rotl(v[1], 13); v[1] ^= v[0]; v[0] = rotl(v[0], 32)  # noqa: E702
        v[2] = (v[2] + v[3]) & _M64; v[3] = rotl(v[3], 16); v[3] ^= v[2]  # noqa: E702
        v[0] = (v[0] + v[3]) & _M64; v[3] = rotl(v[3], 21); v[3] ^= v[0]  # noqa: E702
        v[2] = (v[2] + v[1]) & _M64; v[1] = rotl(v[1], 17); v[1] ^= v[2]; v[2] = rotl(v[2], 32)  # noqa: E702

    end = len(msg) - len(msg) % 8
    words = [int.from_bytes(msg[i:i + 8], "little") for i in range(0, end, 8)]
    words.append(((len(msg) & 0xFF) << 56) | int.from_bytes(msg[end:], "little"))
    for m in words:
        v[3] ^= m
        sipround()
        sipround()
        v[0] ^= m
    v[2] ^= 0xFF
    for _ in range(4):
        sipround()
    return v[0] ^ v[1] ^ v[2] ^ v[3]


def siphash_words(k0: int, k1: int, m0, m1) -> np.ndarray:
    """SipHash-2-4 of the 16-byte messages (m0, m1) (little-endian uint64 words).

    Written with in-place ufuncs and one scratch buffer: allocation, not
    arithmetic, dominates a naive numpy version.
    """
    m0, m1 = np.broadcast_arrays(np.asarray(m0, dtype=np.uint64), np.asarray(m1, dtype=np.uint64))
    shape = m0.shape
    v0 = np.full(shape, k0 ^ _SIP_C[0], dtype=np.uint64)
    v1 = np.full(shape, k1 ^ _SIP_C[1], dtype=np.uint64)
    v2 = np.full(shape, k0 ^ _SIP_C[2], dtype=np.uint64)
    v3 = np.full(shape, k1 ^ _SIP_C[3], dtype=np.uint64)
    tmp = np.empty(shape, dtype=np.uint64)
    shifts = {b: (np.uint64(b), np.uint64(64 - b)) for b in (13, 16, 17, 21, 32)}

    def rotl(x, b):
        left, right = shifts[b]
        np.right_shift(x, right, out=tmp)
        np.left_shift(x, left, out=x)
        np.bitwise_or(x, tmp, out=x)

    def sipround():
        np.add(v0, v1, out=v0); rotl(v1, 13); np.bitwise_xor(v1, v0, out=v1); rotl(v0, 32)  # noqa: E702
        np.add(v2, v3, out=v2); rotl(v3, 16); np.bitwise_xor(v3, v2, out=v3)  # noqa: E702
        np.add(v0, v3, out=v0); rotl(v3, 21); np.bitwise_xor(v3, v0, out=v3)  # noqa: E702
        np.add(v2, v1, out=v2); rotl(v1, 17); np.bitwise_xor(v1, v2, out=v1); rotl(v2, 32)  # noqa: E702

    for m in (m0, m1, np.uint64(16 << 56)):
        np.bitwise_xor(v3, m, out=v3)
        sipround()
        sipround()
        np.bitwise_xor(v0, m, out=v0)
    np.bitwise_xor(v2, np.uint64(0xFF), out=v2)
    for _ in range(4):
        sipround()
    np.bitwise_xor(v0, v1, out=v0)
    np.bitwise_xor(v0, v2, out=v0)
    np.bitwise_xor(v0, v3, out=v0)
    return v0


def _codepoints(values) -> np.ndarray:
    arr = np.asarray(values, dtype=str)
    width = max(arr.dtype.itemsize // 4, 1)
    return arr.astype(f"<U{width}").view(np.uint32).reshape(len(arr), width).astype(np.int64)


def _from_codepoints(cp: np.ndarray) -> np.ndarray:
    width = cp.shape[1]
    return np.ascontiguousarray(cp.astype(np.uint32)).view(f"<U{width}").ravel()


def _classify(cp: np.ndarray) -> np.ndarray:
    upper = (cp >= 65) & (cp <= 90)
    lower = (cp >= 97) & (cp <= 122)
    digit = (cp >= 48) & (cp <= 57)
    nonzero = digit & (cp != 48)
    prev_digit = np.zeros_like(digit)
    prev_digit[:, 1:] = digit[:, :-1]
    run_start = digit & ~prev_digit
    # Nonzero digits seen earlier within the same digit run.
    seen_excl = np.cumsum(nonzero, axis=1) - nonzero
    base = np.maximum.accumulate(np.where(run_start, seen_excl, -1), axis=1)
    seen_in_run = seen_excl - base
    cls = np.zeros(cp.shape, dtype=np.int8)
    cls[upper] = 1
    cls[lower] = 2
    cls[digit & nonzero & (seen_in_run == 0)] = 3
    cls[digit & (seen_in_run > 0)] = 4
    letters = upper | lower
    # Cell barcodes (AAACCTGAGAAGGCCT-1): letters stay DNA bases.
    dna_letter = np.isin(cp, [65, 67, 71, 84])
    dna_row = (letters.sum(axis=1) >= 8) & ~(letters & ~dna_letter).any(axis=1)
    cls[dna_row[:, None] & dna_letter] = 5
    # Accessions (GSM1480291, SRR123456): the letter prefix is part of the format, so keep it.
    n_letters = np.argmin(letters, axis=1)  # length of the leading letter run
    lead_upper = np.cumprod(upper, axis=1).sum(axis=1)
    rest_digit_or_pad = np.where(np.arange(cp.shape[1])[None, :] >= n_letters[:, None], digit | (cp == 0), True).all(axis=1)
    accession = (lead_upper == n_letters) & (n_letters >= 2) & (n_letters <= 6) & rest_digit_or_pad \
        & (digit.sum(axis=1) >= 3)
    cls[accession[:, None] & upper] = 0
    return cls


def _blocks(radices: list[int]) -> list[list[int]]:
    """Group variable positions into blocks whose domain fits comfortably in 64 bits."""
    blocks, current, size = [], [], 1
    for i, r in enumerate(radices):
        if current and size * r > MAX_BLOCK:
            blocks.append(current)
            current, size = [], 1
        current.append(i)
        size *= r
    blocks.append(current)
    if len(blocks) == 1 and len(radices) >= 2:  # Feistel needs at least two halves
        half = len(radices) // 2
        blocks = [list(range(half)), list(range(half, len(radices)))]
    return blocks


class Pseudonymizer:
    def __init__(self, key: bytes, namespace: str = ""):
        self.key = key
        self.namespace = namespace

    def _template_key(self, template: bytes) -> tuple[int, int]:
        d = hashlib.blake2b(self.namespace.encode() + b"\x1f" + template, key=self.key[:64],
                            digest_size=16).digest()
        return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little")

    def fake(self, value: str) -> str:
        return str(self.fake_many([value])[0])

    def reveal(self, fake: str) -> str:
        return str(self.reveal_many([fake])[0])

    def fake_many(self, values) -> np.ndarray:
        return self._apply(values, inverse=False)

    def reveal_many(self, values) -> np.ndarray:
        return self._apply(values, inverse=True)

    def _apply(self, values, inverse: bool) -> np.ndarray:
        values = np.asarray(values, dtype=object).astype(str)
        if len(values) == 0:
            return values
        starts = range(0, len(values), CHUNK)
        # numpy releases the GIL in ufuncs, so threads give a near-linear speedup.
        with ThreadPoolExecutor(max_workers=min(len(starts), os.cpu_count() or 1)) as pool:
            parts = pool.map(lambda i: self._apply_chunk(values[i:i + CHUNK], inverse), starts)
            return np.concatenate(list(parts))

    def _apply_chunk(self, values: np.ndarray, inverse: bool) -> np.ndarray:
        cp = _codepoints(values)
        cls = _classify(cp)
        # Template: the class code where variable, the literal codepoint otherwise.
        template = np.where(cls > 0, -cls.astype(np.int64), cp)
        row_view = np.ascontiguousarray(template).view(
            np.dtype((np.void, template.dtype.itemsize * template.shape[1]))).ravel()
        _, inv = np.unique(row_view, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.flatnonzero(np.diff(inv[order])) + 1
        lengths = np.char.str_len(values.astype(str))
        out = cp.copy()
        for rows in np.split(order, bounds):
            row = rows[0]
            pos = np.flatnonzero(cls[row] > 0)
            if len(pos) == 0:
                continue
            # Key on the unpadded template, so it does not depend on the batch's widest value.
            k0, k1 = self._template_key(template[row, :lengths[row]].tobytes())
            classes = cls[row, pos].astype(np.int64)
            digits = _TO_DIGIT[classes, np.minimum(cp[np.ix_(rows, pos)], 127)].astype(np.uint64)
            new = self._permute(digits, _RADIX[classes], k0, k1, inverse)
            out[np.ix_(rows, pos)] = _FROM_DIGIT[classes, new.astype(np.int64)]
        return _from_codepoints(out)

    @staticmethod
    def _permute(digits: np.ndarray, radices: np.ndarray, k0: int, k1: int, inverse: bool) -> np.ndarray:
        radix_list = [int(r) for r in radices]
        domain = int(np.prod([float(r) for r in radix_list]))
        if domain <= SMALL_DOMAIN:
            x = _encode(digits, radix_list)
            perm = np.argsort(siphash_words(k0, k1, np.arange(domain, dtype=np.uint64), np.uint64(_M64)),
                              kind="stable").astype(np.uint64)
            if inverse:
                inv_perm = np.empty_like(perm)
                inv_perm[perm] = np.arange(domain, dtype=np.uint64)
                perm = inv_perm
            return _decode(perm[x.astype(np.int64)], radix_list)

        blocks = _blocks(radix_list)
        sizes = [int(np.prod([radix_list[i] for i in b])) for b in blocks]
        vals = [_encode(digits[:, b], [radix_list[i] for i in b]) for b in blocks]
        steps = [(r, i) for r in range(ROUNDS) for i in range(len(blocks))]
        for r, i in (reversed(steps) if inverse else steps):
            h = np.full(len(digits), r * 1024 + i, dtype=np.uint64)
            for j, v in enumerate(vals):
                if j != i:
                    h = siphash_words(k0, k1, h, v)
            n_i = np.uint64(sizes[i])
            f = h % n_i
            vals[i] = (vals[i] + n_i - f) % n_i if inverse else (vals[i] + f) % n_i
        out = np.empty_like(digits)
        for b, v in zip(blocks, vals):
            out[:, b] = _decode(v, [radix_list[i] for i in b])
        return out


def _encode(digits: np.ndarray, radices: list[int]) -> np.ndarray:
    x = np.zeros(len(digits), dtype=np.uint64)
    for col, r in enumerate(radices):
        x = x * np.uint64(r) + digits[:, col].astype(np.uint64)
    return x


def _decode(x: np.ndarray, radices: list[int]) -> np.ndarray:
    x = x.astype(np.uint64).copy()
    out = np.empty((len(x), len(radices)), dtype=np.uint64)
    for col in range(len(radices) - 1, -1, -1):
        r = np.uint64(radices[col])
        out[:, col] = x % r
        x //= r
    return out


def fresh_ids(examples, n: int, rng: np.random.Generator) -> np.ndarray:
    """n distinct new IDs following the formats of `examples`, in proportion.

    Each format's slots are filled by encrypting a counter under a throwaway
    key, so the IDs are unique by construction (as long as the format has room)
    and unrelated to any real ID.
    """
    examples = np.asarray(examples, dtype=object).astype(str)
    cp = _codepoints(examples)
    cls = _classify(cp)
    template = np.where(cls > 0, -cls.astype(np.int64), cp)
    rows_view = np.ascontiguousarray(template).view(
        np.dtype((np.void, template.dtype.itemsize * template.shape[1]))).ravel()
    _, first, counts = np.unique(rows_view, return_index=True, return_counts=True)
    alloc = rng.multinomial(n, counts / counts.sum())
    p = Pseudonymizer(rng.bytes(32))
    parts = []
    for row, c in zip(first, alloc):
        if c == 0:
            continue
        base = np.repeat(cp[row][None, :], c, axis=0)
        pos = np.flatnonzero(cls[row] > 0)
        if len(pos):
            classes = cls[row, pos].astype(np.int64)
            radix_list = [int(r) for r in _RADIX[classes]]
            domain = int(np.prod([float(r) for r in radix_list]))
            idx = np.arange(c, dtype=np.uint64) % np.uint64(min(domain, _M64))
            digits = _decode(idx, radix_list)
            k0, k1 = p._template_key(template[row].tobytes())
            new = p._permute(digits, _RADIX[classes], k0, k1, inverse=False)
            base[:, pos] = _FROM_DIGIT[classes, new.astype(np.int64)]
        parts.append(_from_codepoints(base).astype(object))
    out = np.concatenate(parts) if parts else np.empty(0, dtype=object)
    rng.shuffle(out)
    return out
