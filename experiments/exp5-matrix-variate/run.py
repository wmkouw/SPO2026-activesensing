"""Experiment: Matrix-variate extension of Mechanism I.

Member of the class: ``cpv.MatrixNormalIW``.
Baselines (in ``baselines/``): nested-MC expected information gain, which is what a
practitioner uses when no analytic predictive is available, and maximum-entropy
sampling, which costs the same as the exact criterion but optimises a different one.

Writes to ``results/``. Figures are produced separately by ``visualize.py``.

Run: python experiments/exp5-matrix-variate/run.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import MatrixNormalIW, self_check                                      # noqa: E402
from experiments.common import (N_ENVS, POLICIES, accuracy_cost_study,  # noqa: E402
                                data_dir, report_paired, results_dir, save_csv,
                                save_environments, sequential_study)

FAMILY = MatrixNormalIW(d=3, n_designs=9, n_channels=3)
SEED = 0


def main():
    rd, dd = results_dir(__file__), data_dir(__file__)

    print("Correctness gate: {}".format(FAMILY.label))
    ok, _ = self_check(FAMILY, rng=np.random.default_rng(SEED), nmc_bias_allow=0.05)
    if not ok:
        print("\nABORT: the family failed its correctness gate; results would be noise.")
        return 1

    prior = FAMILY.channels(np.random.default_rng(SEED))[0][0]

    print("\nQuestion 1: exact acquisition vs nested Monte Carlo over the design grid")
    exact_rows, mc_rows = accuracy_cost_study(FAMILY, prior, seed=SEED)
    save_csv(os.path.join(rd, "exact.csv"),
             ["design", "eig", "pred_entropy", "aleatoric_entropy", "seconds"],
             exact_rows)
    save_csv(os.path.join(rd, "nested_mc.csv"),
             ["design", "n", "repeat", "eig_mc", "abs_err", "seconds"], mc_rows)

    t_exact = float(np.median([r[4] for r in exact_rows]))
    a_within = max(r[3] for r in exact_rows) - min(r[3] for r in exact_rows)
    # The sequential study ranks over (channel, design) pairs, so the quantity that
    # decides whether MaxEnt and EIG can differ is the range of A over THAT set.
    all_a = [FAMILY.aleatoric_entropy(pr, u)
             for pr, _ in FAMILY.channels(np.random.default_rng(SEED))
             for u in FAMILY.designs()]
    a_across = max(all_a) - min(all_a)
    print("    median exact evaluation: {:.3g} s".format(t_exact))
    print("    range of A: within-channel {:.4f} nats, across-channel {:.4f} nats"
          .format(a_within, a_across))
    print("    (MaxEnt and EIG can only differ where this range is nonzero)")

    print("\nQuestion 2: greedy sequential design, {} environments".format(N_ENVS))
    save_environments(FAMILY, os.path.join(dd, "environments.csv"), seed=SEED,
                      n_envs=N_ENVS)
    seq = sequential_study(FAMILY, seed=SEED, n_envs=N_ENVS,
                           trace_path=os.path.join(dd, "traces.csv"))
    save_csv(os.path.join(rd, "sequential.csv"),
             ["policy", "env", "round", "channel", "design", "spent", "nlpd",
              "pred_rmse", "param_error", "total_info", "seconds"], seq)

    last = {}
    for policy, env, rnd, ch, u, spent, nlpd, prmse, err, info, sec in seq:
        last.setdefault(policy, {})[env] = (nlpd, prmse, err, info, sec)
    print("    held-out predictive scores are primary; param error needs the true")
    print("    parameter and info gain is the criteria's own objective")
    print("    {:<22} {:>9} {:>10} {:>10} {:>9} {:>10}".format(
        "policy", "NLPD", "pred RMSE", "param err", "info", "decide s"))
    for policy in POLICIES:
        if policy not in last:
            continue
        vals = list(last[policy].values())
        print("    {:<22} {:9.4f} {:10.4f} {:10.4f} {:9.3f} {:10.4g}".format(
            policy, *[float(np.mean([v[j] for v in vals])) for j in range(5)]))

    report_paired(seq, os.path.join(rd, "paired.csv"), order=POLICIES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
