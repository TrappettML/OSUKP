"""The item sequences of Parts A and B (README, "Parts"): which element sets are trained, in which order.

Every curriculum reads the ledger only (element sets), never the network.  A sequence of T tasks is the (T, s)
array of their element sets, each row sorted.  The rank of a curriculum is the rank of the membership vectors
ι_t ∈ {0, 1}^m of the items it can draw (README, "What the theory says", (a)): the pool maps are identified
exactly when it is m.

| name      | README | items                                                                   | rank            |
|-----------|--------|-------------------------------------------------------------------------|-----------------|
| ``one``     | B1 | the same item {0, …, s−1} every task                                    | 1               |
| ``blocks``  | B2 | the m/s disjoint blocks {0..s−1}, {s..2s−1}, …, one drawn per task (s | m) | m/s           |
| ``tied``    | B3 | every s-subset that holds elements 0 and 1 both or neither              | m − 1           |
| ``minimal`` | B4 | m items with independent membership vectors (drawn per seed), cycled    | m               |
| ``chain``   | B5 | the windows {k, …, k+s−1 mod m}, k = 0, 1, …, cyclically                | m iff gcd(s, m) = 1 |
| ``random``  | B6, A | a uniform s-subset per task                                           | m (0 < s < m)   |

B3.  The README's first idea (every s-subset of elements 1…m−1, and element m in one fixed item) has rank m: the
one item holding m adds the direction e_m.  Its note asks for an item set of rank exactly m − 1 in which every
pool is trained; ``tied`` is one.  Every item holds elements 0 and 1 both or neither, so every membership vector
is orthogonal to v = (e₀ − e₁)/√2 and no task moves the part of the pool error along v: under eq. (proj) the
difference Δ₀ − Δ₁ of the errors of pools 0 and 1 keeps its starting value and the rest goes to zero.  Pools 0 and
1 then hold the same map, (√b₀U₀ + √b₁U₁)/2 when they start empty.
"""
from __future__ import annotations

import itertools
import math
from typing import Optional

import numpy as np

CURRICULA = ("random", "one", "blocks", "tied", "minimal", "chain")
ALIASES = {"A": "random", "B1": "one", "B2": "blocks", "B3": "tied", "B4": "minimal", "B5": "chain", "B6": "random"}
CODE = {"one": "B1", "blocks": "B2", "tied": "B3", "minimal": "B4", "chain": "B5", "random": "B6"}
LABEL = {"one": "one item", "blocks": "disjoint blocks", "tied": "elements 0 and 1 always together",
         "minimal": "m independent items, cycled", "chain": "consecutive windows", "random": "uniform s-subsets"}
EXPECT = {"one": "the s pools share the sum equally; never settle",
          "blocks": "never settle",
          "tied": "pools 0 and 1 keep the error along e₀ − e₁; the others settle",
          "minimal": "settle; slowest full-rank case",
          "chain": "settle if gcd(s, m) = 1",
          "random": "settle"}
BLOCK = 1024            # tasks per RNG block of the random curriculum: a sequence is a prefix of a longer one
MAX_ENUM = 10 ** 6


def canonical(name: str) -> str:
    """A curriculum's name from its name or its code (B1 … B6, A)."""
    n = ALIASES.get(name, name)
    if n not in CURRICULA:
        raise ValueError(f"unknown curriculum {name!r}: {CURRICULA} or {tuple(ALIASES)}")
    return n


def check(name: str, m: int, s: int) -> None:
    """Raise ValueError when (m, s) does not fit the curriculum."""
    name = canonical(name)
    if not 0 < s < m:
        raise ValueError(f"need 0 < s < m, got m = {m}, s = {s}")
    if name == "blocks" and m % s:
        raise ValueError(f"'blocks' (B2) needs s to divide m (the README runs m = 6, s = 3); got m = {m}, s = {s}")
    if name == "tied" and not 2 <= s <= m - 2:
        raise ValueError(f"'tied' (B3) needs 2 ≤ s ≤ m − 2; got m = {m}, s = {s}")


def membership(sets: np.ndarray, m: int) -> np.ndarray:
    """(…, m) 0/1 membership vectors ι of the element sets ``sets`` (…, s)."""
    sets = np.asarray(sets, int)
    out = np.zeros(sets.shape[:-1] + (m,))
    np.put_along_axis(out, sets, 1.0, axis=-1)
    return out


def rank(sets: np.ndarray, m: int, tol: float = 1e-9) -> int:
    """Rank of the membership vectors of ``sets`` (README (a): m exactly when the pool maps are identified)."""
    M = membership(np.asarray(sets).reshape(-1, np.asarray(sets).shape[-1]), m)
    if not len(M):
        return 0
    sv = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(sv > tol * sv[0]))


def null_space(sets: np.ndarray, m: int, tol: float = 1e-9) -> np.ndarray:
    """(m − rank, m) orthonormal rows spanning the directions of pool space that no item of ``sets`` touches."""
    M = membership(np.asarray(sets).reshape(-1, np.asarray(sets).shape[-1]), m)
    _, sv, Vt = np.linalg.svd(M, full_matrices=True)
    r = int(np.sum(sv > tol * sv[0])) if len(sv) else 0
    return Vt[r:]


def all_sets(m: int, s: int) -> np.ndarray:
    """All C(m, s) element sets, sorted rows."""
    if math.comb(m, s) > MAX_ENUM:
        raise ValueError(f"C({m}, {s}) > {MAX_ENUM}")
    return np.array(list(itertools.combinations(range(m), s)), dtype=int).reshape(-1, s)


def _rng(name: str, seed: int, m: int, s: int, blk: int = 0) -> np.random.Generator:
    return np.random.default_rng([int(seed), 1, CURRICULA.index(name), int(m), int(s), int(blk)])


def minimal_items(m: int, s: int, seed: int) -> np.ndarray:
    """B4: m uniform s-subsets with independent membership vectors, in the order drawn (each one that raises the
    rank is kept)."""
    rng = _rng("minimal", seed, m, s)
    kept, basis = [], np.zeros((0, m))
    for _ in range(100000):
        E = np.sort(rng.choice(m, s, replace=False))
        v = membership(E[None], m)[0]
        res = v - basis.T @ (basis @ v)
        if np.linalg.norm(res) > 1e-9:
            kept.append(E)
            basis = np.vstack([basis, res / np.linalg.norm(res)])
            if len(kept) == m:
                return np.array(kept)
    raise RuntimeError(f"no {m} independent {s}-subsets of {m} elements found")


def items(name: str, m: int, s: int, seed: int = 0) -> np.ndarray:
    """(n_items, s): the distinct element sets the curriculum draws from (for ``minimal``, in their cyclic order)."""
    name = canonical(name)
    check(name, m, s)
    if name == "one":
        return np.arange(s)[None]
    if name == "blocks":
        return np.arange(m).reshape(m // s, s)
    if name == "tied":
        A = all_sets(m, s)
        has0, has1 = (A == 0).any(1), (A == 1).any(1)
        return A[has0 == has1]
    if name == "minimal":
        return minimal_items(m, s, seed)
    if name == "chain":
        return np.sort((np.arange(m)[:, None] + np.arange(s)[None, :]) % m, axis=1)
    return all_sets(m, s)


def sequence(name: str, m: int, s: int, T: int, seed: int) -> np.ndarray:
    """(T, s): the element sets of tasks 1 … T of a seed, each row sorted.

    ``random`` draws every task anew from its own generator in blocks of ``BLOCK`` tasks, so a sequence is a prefix
    of a longer one; ``blocks`` and ``tied`` draw uniformly from their items; ``one``, ``minimal`` and ``chain`` cycle
    through their items in order.
    """
    name = canonical(name)
    check(name, m, s)
    if name == "random":
        out = []
        for blk in range(-(-T // BLOCK)):
            r = _rng(name, seed, m, s, blk).random((BLOCK, m))
            out.append(np.sort(np.argsort(r, axis=1)[:, :s], axis=1))
        return np.concatenate(out)[:T] if T else np.zeros((0, s), int)
    its = items(name, m, s, seed)
    if name in ("blocks", "tied"):
        return its[_rng(name, seed, m, s).integers(0, len(its), T)]
    return its[np.arange(T) % len(its)]


def describe(name: str, m: int, s: int, seed: int = 0) -> str:
    """One line: code, label, number of items, rank, and the direction left out when the rank is below m."""
    name = canonical(name)
    its = items(name, m, s, seed)
    r = rank(its, m)
    out = f"{CODE[name]} {name} ({LABEL[name]}): {len(its)} item(s), rank {r} of m = {m}"
    if r < m:
        ns = null_space(its, m)
        if len(ns) == 1:
            v = ns[0] * np.sign(ns[0][np.argmax(np.abs(ns[0]))])
            out += "; left out: " + " ".join(f"{x:+.3g}" for x in v)
        else:
            out += f"; {len(ns)} directions left out"
    return out + f"; expected: {EXPECT[name]}"


def counts(sets: np.ndarray, m: int) -> np.ndarray:
    """(T + 1, m): c_e(k), the number of tasks 1 … k that contain e (row 0 is the start)."""
    M = membership(sets, m)
    return np.concatenate([np.zeros((1, m)), np.cumsum(M, 0)])


def ledger(sets: np.ndarray, m: int) -> dict:
    """What the ledger alone gives after every task k = 0 … T (README, "What is measured", last paragraph):
    ``counts`` c_e(k) (T + 1, m); ``distinct`` the number of distinct combinations trained (T + 1,);
    ``distinct_e`` those that contain e (T + 1, m); ``rank`` of the membership vectors trained so far (T + 1,)."""
    sets = np.asarray(sets, int)
    T = len(sets)
    seen, basis = set(), np.zeros((0, m))
    dist, dist_e, rk = np.zeros(T + 1, int), np.zeros((T + 1, m), int), np.zeros(T + 1, int)
    for k, E in enumerate(sets, start=1):
        key = tuple(E)
        dist[k], dist_e[k], rk[k] = dist[k - 1], dist_e[k - 1], rk[k - 1]
        if key not in seen:
            seen.add(key)
            dist[k] += 1
            dist_e[k, E] += 1
            v = membership(E[None], m)[0]
            res = v - basis.T @ (basis @ v)
            if np.linalg.norm(res) > 1e-9:
                basis = np.vstack([basis, res / np.linalg.norm(res)])
                rk[k] += 1
    return {"counts": counts(sets, m), "distinct": dist, "distinct_e": dist_e, "rank": rk}
