"""eq. cover against exact enumeration and against the simulation."""
import itertools

import numpy as np

import union_cover as CV


def test_cover_by_enumeration():
    """All item pairs at (m, s) = (5, 2): the mean union size after two items is eq. cover."""
    m, s = 5, 2
    items = list(itertools.combinations(range(m), s))
    mean = np.mean([len(set(a) | set(b)) for a in items for b in items])
    np.testing.assert_allclose(mean, CV.theory_covered(m, s, 2), rtol=1e-12)


def test_cover_limits():
    assert CV.theory_covered(8, 3, 1) == 3.0
    np.testing.assert_allclose(CV.theory_covered(8, 3, 10 ** 4), 8.0)
    assert np.all(np.diff(CV.theory_covered(8, 3, np.arange(1, 30))) > 0)


def test_simulation_matches_cover_within_noise():
    """Per seed, then the mean: 400 seeds, every checked age within 4 s.e. of the equation."""
    runs = [CV.Run(seed=k, m=8, s=3, T=12) for k in range(400)]
    cov = CV.stack([CV.simulate(r) for r in runs])["task"]["covered"]
    np.testing.assert_array_equal(cov[:, 0], 3.0)
    assert np.all(np.diff(cov, axis=1) >= 0) and cov.max() <= 8
    se = cov.std(0, ddof=1) / np.sqrt(len(cov))
    th = CV.theory_covered(8, 3, np.arange(1, 13))
    assert np.all(np.abs(cov.mean(0) - th)[1:] < 4 * se[1:])
