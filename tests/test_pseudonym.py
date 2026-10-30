import re

import numpy as np

from sockpuppet.pseudonym import Pseudonymizer, fresh_ids, siphash24, siphash_words

KEY = b"k" * 32


def test_siphash_reference_vector():
    # From the SipHash paper (Aumasson & Bernstein), appendix A.
    assert siphash24(bytes(range(16)), bytes(range(15))) == 0xA129CA6149BE45E5


def test_vectorized_siphash_matches_reference():
    rng = np.random.default_rng(0)
    key = rng.bytes(16)
    k0, k1 = int.from_bytes(key[:8], "little"), int.from_bytes(key[8:], "little")
    m = rng.integers(0, 2**63, (200, 2), dtype=np.uint64)
    got = siphash_words(k0, k1, m[:, 0], m[:, 1])
    for g, (a, b) in zip(got, m):
        assert int(g) == siphash24(key, int(a).to_bytes(8, "little") + int(b).to_bytes(8, "little"))


def test_consistent_and_format_preserving():
    p = Pseudonymizer(KEY)
    a = p.fake("PT-00123")
    assert a == Pseudonymizer(KEY).fake("PT-00123")
    assert re.fullmatch(r"[A-Z]{2}-00[1-9]\d\d", a)
    assert a != "PT-00123"


def test_independent_of_batch():
    """A value's fake does not depend on what else is in the table."""
    p = Pseudonymizer(KEY)
    alone = p.fake("S025")
    batch = p.fake_many(["S025", "a-much-longer-value-123456", "x"])
    assert batch[0] == alone


def test_different_key_or_namespace_different_fake():
    assert Pseudonymizer(KEY).fake("PT-00123") != Pseudonymizer(b"x" * 32).fake("PT-00123")
    assert Pseudonymizer(KEY).fake("PT-00123") != Pseudonymizer(KEY, "visits").fake("PT-00123")


def test_case_and_separators_kept():
    fake = Pseudonymizer(KEY).fake("jane.doe@unibas.ch")
    assert re.fullmatch(r"[a-z]{4}\.[a-z]{3}@[a-z]{6}\.[a-z]{2}", fake)


def test_bijective_and_reversible():
    p = Pseudonymizer(KEY)
    # Small domains (explicit permutation), large ones (Feistel), long ones (many blocks).
    reals = ([chr(c) for c in range(65, 91)] + [f"S{i:03d}" for i in range(1000)]
             + [f"PT-{i:08d}" for i in range(0, 10**8, 99991)] + ["x" * 40 + "123", "José Müller"])
    fakes = p.fake_many(reals)
    assert len(set(fakes)) == len(reals)
    assert list(p.reveal_many(fakes)) == reals


def test_consistent_across_tables():
    p = Pseudonymizer(KEY)
    t1 = dict(zip(*[[f"S{i:03d}" for i in range(50)]] * 1, p.fake_many([f"S{i:03d}" for i in range(50)])))
    t2 = dict(zip([f"S{i:03d}" for i in range(25, 75)], p.fake_many([f"S{i:03d}" for i in range(25, 75)])))
    assert all(t1[k] == t2[k] for k in set(t1) & set(t2))


def test_fresh_ids_unique_and_formatted():
    rng = np.random.default_rng(1)
    ids = fresh_ids(["PT-00123", "PT-04567", "AB12"], 5000, rng)
    assert len(set(ids)) == 5000
    assert all(re.fullmatch(r"[A-Z]{2}-0[0-9]{4}|[A-Z]{2}[1-9]\d", i) for i in ids)
