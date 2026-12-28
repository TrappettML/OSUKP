"""The curricula B1–B6 (README, Part B): their items, ranks, the direction B3 leaves out, the sequences and the
ledger."""
import math

import numpy as np
import pytest

import curricula as CU


@pytest.mark.parametrize("name,m,s,rank", [("one", 8, 3, 1), ("blocks", 6, 3, 2), ("blocks", 8, 2, 4), ("tied", 8, 3, 7),
                                           ("tied", 6, 2, 5), ("minimal", 8, 3, 8), ("minimal", 10, 5, 10),
                                           ("chain", 8, 3, 8), ("chain", 6, 3, 4), ("chain", 9, 3, 7),
                                           ("random", 8, 3, 8)])
def test_rank(name, m, s, rank):
    """The rank of each curriculum's items: chain has rank m exactly when gcd(s, m) = 1 (m − gcd + 1 otherwise here)."""
    its = CU.items(name, m, s, seed=4)
    assert its.shape[1] == s and np.all(np.diff(its, axis=1) > 0)
    assert CU.rank(its, m) == rank
    if name == "chain":
        assert (rank == m) == (math.gcd(s, m) == 1)


def test_tied_leaves_out_e0_minus_e1():
    """B3: every item holds 0 and 1 both or neither, so the one direction left out is (e₀ − e₁)/√2, and every pool
    is trained."""
    m, s = 8, 3
    its = CU.items("tied", m, s)
    assert np.all((its == 0).any(1) == (its == 1).any(1))
    assert set(its.ravel()) == set(range(m))
    ns = CU.null_space(its, m)
    assert ns.shape == (1, m)
    np.testing.assert_allclose(np.abs(ns[0]), [1 / math.sqrt(2)] * 2 + [0] * (m - 2), atol=1e-12)
    assert ns[0][0] * ns[0][1] < 0
    assert "left out" in CU.describe("tied", m, s)


def test_sequences():
    m, s, T = 8, 3, 3000
    E = CU.sequence("random", m, s, T, 0)
    assert E.shape == (T, s) and np.all(np.diff(E, axis=1) > 0)
    np.testing.assert_array_equal(E[:700], CU.sequence("random", m, s, 700, 0))      # a prefix of a longer one
    assert not np.array_equal(E[:50], CU.sequence("random", m, s, 50, 1)[:50])
    freq = CU.membership(E, m).mean(0)
    assert np.all(np.abs(freq - s / m) < 4.5 * math.sqrt(s / m * (1 - s / m) / T))   # uniform s-subsets
    one = CU.sequence("one", m, s, 20, 3)
    assert np.all(one == np.arange(s))
    its = CU.items("minimal", m, s, 2)
    seq = CU.sequence("minimal", m, s, 3 * m + 1, 2)
    np.testing.assert_array_equal(seq[: m], its)
    np.testing.assert_array_equal(seq[m: 2 * m], its)                                 # cycled
    ch = CU.sequence("chain", m, s, m + 2, 0)
    np.testing.assert_array_equal(ch[1], [1, 2, 3])
    np.testing.assert_array_equal(ch[m - 1], [0, 1, 7])                               # wraps around
    bl = CU.sequence("blocks", 6, 3, 400, 0)
    assert {tuple(r) for r in bl} == {(0, 1, 2), (3, 4, 5)}
    tied = CU.sequence("tied", m, s, 400, 0)
    assert np.all((tied == 0).any(1) == (tied == 1).any(1))


def test_checks_and_names():
    with pytest.raises(ValueError):
        CU.check("blocks", 8, 3)                                                      # s must divide m
    with pytest.raises(ValueError):
        CU.check("tied", 8, 1)
    with pytest.raises(ValueError):
        CU.canonical("B7")
    assert [CU.canonical(c) for c in ("B1", "B2", "B3", "B4", "B5", "B6", "A")] == \
        ["one", "blocks", "tied", "minimal", "chain", "random", "random"]


def test_ledger():
    """Counts c_e(k), distinct combinations (all, and those containing e) and the rank after every task."""
    sets = np.array([[0, 1], [0, 1], [1, 2], [0, 2], [0, 1], [2, 3]])
    led = CU.ledger(sets, 4)
    np.testing.assert_array_equal(led["counts"][-1], [4, 4, 3, 1])
    np.testing.assert_array_equal(led["counts"][0], 0)
    np.testing.assert_array_equal(led["distinct"], [0, 1, 1, 2, 3, 3, 4])
    np.testing.assert_array_equal(led["distinct_e"][-1], [2, 2, 3, 1])
    np.testing.assert_array_equal(led["rank"], [0, 1, 1, 2, 3, 3, 4])
