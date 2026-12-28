"""The kernel: the NumPy reference against the literal equations and against the JAX batch (the GPU path), the
projection, the setup, and the per-pool measurements of README "What is measured"."""
import math

import numpy as np
import pytest

import curricula as CU
import jax_kernel as JK
import pool_settling as PS


def small(**kw):
    base = dict(seed=0, curriculum="random", m=5, s=2, n0=4, D_factor=4.0, delta0=0.0, lam=3.0, T=40)
    base.update(kw)
    return PS.Run(**base)


def test_setup():
    """eq. be (mean 1/s), eq. planes (UᵀU/D = I), a⁽⁰⁾ balanced at δ₀, pools a partition of the N = m n₀ units."""
    for d0 in (0.0, 0.7):
        r = small(delta0=d0, m=6, s=3)
        su = PS.make_setup(r)
        assert abs(su.b.mean() - 1 / r.s) < 1e-12 and np.all(su.b > 0)
        np.testing.assert_allclose(su.U.T @ su.U / r.D, np.eye(r.m), atol=1e-12)
        np.testing.assert_allclose(su.a0 ** 2 - np.sum(su.theta0 ** 2, 1) / r.D, d0, atol=1e-12)
        assert su.pools.shape == (r.m, r.n0) and sorted(su.pools.ravel()) == list(range(r.N))
    # the same draws for every curriculum, δ₀ and λ of a seed
    a, b = PS.make_setup(small()), PS.make_setup(small(curriculum="tied", delta0=0.5, lam=1.0))
    np.testing.assert_array_equal(a.theta0, b.theta0)
    np.testing.assert_array_equal(a.pools, b.pools)


@pytest.mark.parametrize("delta0", [0.0, 0.5])
def test_gate_rows_equal_the_literal_step(delta0):
    """Fact (iii) of Section sec:dict: eq. pop with the gate as a mask over all N rows changes no row outside the gate,
    so training the gate's rows alone gives the same run."""
    r = small(delta0=delta0, T=25)
    lit, fast = PS.simulate(r, literal=True), PS.simulate(r)
    assert np.all(lit["task"]["dOm_out"] == 0.0)
    for k in PS.STATE_KEYS:
        np.testing.assert_allclose(lit["state"][k], fast["state"][k], atol=1e-11, rtol=0)
    for k in PS.TASK_KEYS:
        np.testing.assert_allclose(lit["task"][k], fast["task"][k], atol=1e-11, rtol=0)


@pytest.mark.parametrize("curriculum,delta0", [("random", 0.0), ("tied", 0.5), ("one", 0.0)])
def test_jax_batch_equals_numpy(curriculum, delta0):
    """The GPU path: the seeds of a cell as one vmap batch give every record of the NumPy reference, to rounding,
    also with chunks that do not divide the number of tasks."""
    runs = [small(seed=s, curriculum=curriculum, delta0=delta0, m=6, s=2, T=37) for s in range(3)]
    J = JK.simulate_batch(runs, chunk=10)
    N_ = PS.stack([PS.simulate(r) for r in runs])
    np.testing.assert_array_equal(J["E"], N_["E"])
    for k in PS.STATE_KEYS:
        np.testing.assert_allclose(J["state"][k], N_["state"][k], atol=1e-10, rtol=0, err_msg=k)
    for k in PS.TASK_KEYS:
        np.testing.assert_allclose(J["task"][k], N_["task"][k], atol=1e-10, rtol=1e-10, err_msg=k)


def test_run_job_backends_agree():
    """``run_job``, the job function of sscl_core.pool, with either backend."""
    runs = [small(seed=s, T=12) for s in (0, 1)]
    a = PS.run_job(runs, backend="numpy")
    b = PS.run_job(runs, backend="jax")
    for k in PS.STATE_KEYS:
        np.testing.assert_allclose(a["state"][k], b["state"][k], atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        PS.run_job(runs, backend="torch")


def test_pool_workers_match_in_process():
    """``pool.run_jobs`` in two CPU worker processes (the path ``--gpus`` takes, without the cards)."""
    from dataclasses import asdict
    from sscl_core import pool
    jobs = [((c,), {"runs": [asdict(small(seed=s, curriculum=c, T=10)) for s in (0, 1)], "backend": "jax"}, 1.0)
            for c in ("random", "chain")]
    res = pool.run_jobs("pool_settling:run_job", jobs, workers=2)
    for (_, kw, _), r in zip(jobs, res):
        ref = PS.run_job(kw["runs"], backend="numpy")
        for k in PS.STATE_KEYS:
            np.testing.assert_allclose(r["state"][k], ref["state"][k], atol=1e-10, rtol=0)


@pytest.mark.parametrize("delta0", [0.0, 0.3, -0.2])
def test_projection(delta0):
    """The balance projection restores a_i² − |θ_i|²/D = δ₀ on the active units, keeps Ω (fact (ii)) and the signs,
    and leaves the other units alone."""
    rng = np.random.default_rng(1)
    N, D = 10, 30
    theta, a = rng.standard_normal((N, D)), 2 * rng.standard_normal(N)
    g = (np.arange(N) < 6).astype(float)
    th2, a2 = PS.project(theta, a, g, delta0)
    act = g > 0
    np.testing.assert_allclose(a2[act] ** 2 - np.sum(th2[act] ** 2, 1) / D, delta0, atol=1e-12)
    np.testing.assert_allclose(a2[:, None] * th2, a[:, None] * theta, atol=1e-12)
    np.testing.assert_array_equal(np.sign(a2), np.sign(a))
    np.testing.assert_array_equal(th2[~act], theta[~act])
    np.testing.assert_array_equal(a2[~act], a[~act])


def test_measurements_against_their_definitions():
    """README "What is measured": every record from the pool maps û_e = Ωᵀp_e/n̄ directly, and the decomposition
    𝒫_e = (1 − Y_ee)² + cross-talk + off-dictionary part."""
    import analysis as AN
    r = small(T=15, m=4, s=2)
    sim = PS.simulate(r)
    su = PS.make_setup(r)
    # rebuild the state after the last task and measure it by the definitions
    theta, a = su.theta0.copy(), su.a0.copy()
    E = CU.sequence(r.curriculum, r.m, r.s, r.T, r.seed)
    for t in range(r.T):
        gidx = PS.gate_index(su.pools, E[t : t + 1])[0]
        Theta = su.U @ PS.targets(su.b, E[t : t + 1])["psi"][0]
        th, ag = PS.train_task(theta[gidx], a[gidx], np.ones(len(gidx)), Theta, r.lam, r.n_s, r.delta0, r.nbar)
        theta[gidx], a[gidx] = th, ag
    D, b = r.D, su.b
    Om = a[:, None] * theta
    uh = np.stack([Om[su.pools[e]].sum(0) / r.nbar for e in range(r.m)])
    Y = np.array([[uh[ep] @ su.U[:, e] / (D * math.sqrt(b[e])) for e in range(r.m)] for ep in range(r.m)])
    Pdef = np.array([np.sum((uh[e] - math.sqrt(b[e]) * su.U[:, e]) ** 2) / (D * b[e]) for e in range(r.m)])
    res = {"b": su.b[None], "state": {k: v[None] for k, v in sim["state"].items()}}
    pp = AN.per_pool(res)
    np.testing.assert_allclose(pp["Y"][0, -1], Y, atol=1e-12)
    np.testing.assert_allclose(pp["P"][0, -1], Pdef, atol=1e-12)
    np.testing.assert_allclose(pp["P"], (1 - pp["own"]) ** 2 + pp["cross"] + pp["offd"], atol=1e-12)
    cos_al = np.array([uh[e] @ su.U[:, e] / (np.linalg.norm(uh[e]) * math.sqrt(D)) for e in range(r.m)])
    np.testing.assert_allclose(pp["align"][0, -1], cos_al, atol=1e-12)
    i = su.pools[2, 1]
    np.testing.assert_allclose(sim["state"]["cos"][-1, 2, 1],
                               Om[i] @ su.U[:, 2] / (np.linalg.norm(Om[i]) * np.linalg.norm(su.U[:, 2])), atol=1e-12)
    np.testing.assert_allclose(sim["state"]["A"][-1], [np.sum(a[su.pools[e]] ** 2) for e in range(r.m)], atol=1e-12)


def test_settled_pools_read_the_identity():
    """eq. settled: with û_e = √b_e U_e for every e, Y = I and every 𝒫_e, cross-talk and off-dictionary part is 0."""
    import analysis as AN
    r = small(m=4, s=2, n0=3)
    su = PS.make_setup(r)
    theta = np.zeros((r.N, r.D))
    a = np.ones(r.N)
    for e in range(r.m):
        theta[su.pools[e]] = r.nbar * math.sqrt(su.b[e]) * su.U[:, e] / r.n0
    meas = PS.measure(theta, a, su.U, su.b, su.pools, r.nbar)
    res = {"b": su.b[None], "state": {k: meas[k][None, None] for k in PS.STATE_KEYS}}
    pp = AN.per_pool(res)
    np.testing.assert_allclose(pp["Y"][0, 0], np.eye(r.m), atol=1e-12)
    for k in ("P", "cross", "offd"):
        np.testing.assert_allclose(pp[k], 0.0, atol=1e-24)
    np.testing.assert_allclose(meas["cos"], 1.0, atol=1e-12)
