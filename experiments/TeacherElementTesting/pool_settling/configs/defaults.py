"""Defaults of pool_settling (README, "Setting"): the setting of Section sec:check of
online_set_union_knapsack.tex (December 15), every element held from the start, every task trained.
"""

CONFIG = {
    "name": "settling",
    "curriculum": ["random"],    # random (A, B6) | one (B1) | blocks (B2) | tied (B3) | minimal (B4) | chain (B5)
    "m": 8,                      # elements = pools
    "s": 3,                      # elements per item
    "n0": [25],                  # units per pool; N = m n0 = 200, nbar = s n0 = 75
    "D_factor": 4,               # D = 4N (explicit weights)
    "sigma_b": 0.5,              # log-normal spread of the squared amplitudes b_e (mean 1/s)
    "sigma0": [1.0],             # initial scale of the hidden weights
    "delta0": [0.0],             # imbalance a_i^2 - Q_ii kept by the projection (0: balanced)
    "lam": [4.0],                # alpha = 1 - (1 - lam/n_s)^n_s = 0.9852 with n_s = 40
    "pop_contraction": 0.1,      # h eta abar_t = lam/n_s, n_s = ceil(lam/0.1)
    "tasks": 400,                # trained tasks per run (Parts A, B: the same in every curriculum)
    "seeds": 20,
    "snapshots": [1, 5, 10, 20, 50, 100, 400],   # tasks at which Y is drawn (make_figures.py)
    "eps": [0.1, 0.01, 0.001],                   # settling levels of T_e(eps)
    "scaling": {                 # run_scaling.py (Part C): one sweep at a time around the defaults
        "ms": [[8, 3], [10, 5], [16, 3], [16, 8], [32, 4]],    # at n0 = 25, N = m n0
        "n0": [1, 5, 25, 100],                                 # at (m, s) = (8, 3)
        "delta0": [0, 1, 10, 100],
        "lam": [1, 2, 4, 8],
        "sigma0": [0.3, 1.0],    # 0.1 diverges under clock (ii) at delta0 = 0 (README, "Choices")
    },
}
