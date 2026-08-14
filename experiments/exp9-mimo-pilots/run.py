"""Experiment: MIMO pilot design under an energy budget.

Member of the class: ``cpv.MimoPilots``, the complex Mechanism~I member of
``cpv.complexmv`` instantiated with channel realisations and a spatial covariance taken
from Sionna's implementation of the 3GPP TR 38.901 clustered delay line models (see
``tools/sionna_generate.py`` and ``data/``). Nothing is fitted to the simulator; its
channel ensemble is used as the data generating process and its transmit-side covariance
sets the prior.

This is the second study in which the design variable and the cost are physical, and it is
the only one on the complex side of Mechanism~I, a member the paper elsewhere asserts is in
the class without demonstrating it. Two features make it a sharp test. The aleatoric term is
free of the design, so Proposition~2 predicts that maximum entropy sampling and expected
information gain rank the candidate set identically whenever a single posterior is being
scored, and any separation must come from the heterogeneity across users of
Corollary~1. And pilot energy is the budget, so the cost-normalisation question arises for
the reason it arises in a real link: pilots are overhead.

Writes to ``results/``. Figures are produced separately by ``visualize.py``.

Run: python experiments/exp9-mimo-pilots/run.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import MimoPilots, self_check                                  # noqa: E402
from cpv.base import entropy_check                                     # noqa: E402
from experiments.common import (N_ENVS, POLICIES, accuracy_cost_study,  # noqa: E402
                                data_dir, report_paired, results_dir, save_csv,
                                save_environments, sequential_study)

FAMILY = MimoPilots()
BUDGET = 96.0     # total pilot energy; the cheapest design costs 1 and the dearest 16
SEED = 0
POLS = list(POLICIES) + ["eig-per-cost", "maxent-per-cost"]

#: Largest expected information gain at which the nested-Monte-Carlo reference is usable.
#: Its inner estimator carries a bias of order ``exp(EIG) / M``, so with the gate's inner
#: budget of ``M = 3200`` a design at four nats leaves an expected residual of
#: ``exp(4) / 3200 = 0.017`` nats, comparable to the standard error and therefore testable.
#: The strongest designs here carry over six nats, where ``exp(EIG) = 535`` makes the
#: reference wrong by nats rather than merely noisy; those are checked by ``entropy_check``
#: instead, which has no nesting and no such bias.
MAX_EIG_FOR_NMC = 4.0


def main():
    rd, dd = results_dir(__file__), data_dir(__file__)

    print("Correctness gate: {}".format(FAMILY.label))
    print("\n1. Direct entropy check. Unbiased at every design, including the strong ones")
    print("   where a nested estimator is not, so this is the primary test here.")
    ok_ent, _ = entropy_check(FAMILY, rng=np.random.default_rng(SEED), n_mc=30000)
    print("\n2. Nested-Monte-Carlo cross-check, restricted to designs in its regime.")
    ok_nmc, _ = self_check(FAMILY, rng=np.random.default_rng(SEED),
                           max_eig_for_nmc=MAX_EIG_FOR_NMC)
    if not (ok_ent and ok_nmc):
        print("\nABORT: the family failed its correctness gate; results would be noise.")
        return 1

    print("\nChannel ensemble, from Sionna ({})".format(
        " ".join("{}={}".format(k, FAMILY.meta[k]) for k in
                 ("model", "tx", "rx", "carrier_hz", "delay_spread_s", "realisations"))))
    w = np.linalg.eigvalsh(FAMILY.R)[::-1]
    print("    spatial covariance eigenvalues: {}".format(
        " ".join("{:.4g}".format(v) for v in w)))
    print("    condition number {:.4g}, so the beam choice is a decision".format(
        w[0] / w[-1]))

    prior = FAMILY.channels(np.random.default_rng(SEED))[0][0]
    lev = np.array([FAMILY.leverage(prior, u) for u in FAMILY.designs()])
    print("    leverage over the grid: {:.4f} to {:.4f}, a factor of {:.0f}".format(
        lev.min(), lev.max(), lev.max() / lev.min()))
    a_vals = set(round(FAMILY.aleatoric_entropy(prior, u), 12) for u in FAMILY.designs())
    print("    aleatoric term constant along the grid: {} (Mechanism I)".format(
        len(a_vals) == 1))

    print("\nQuestion 1: exact acquisition vs nested Monte Carlo over the design grid")
    exact_rows, mc_rows = accuracy_cost_study(FAMILY, prior, seed=SEED)
    save_csv(os.path.join(rd, "exact.csv"),
             ["design", "eig", "pred_entropy", "aleatoric_entropy", "seconds"],
             exact_rows)
    save_csv(os.path.join(rd, "nested_mc.csv"),
             ["design", "n", "repeat", "eig_mc", "abs_err", "seconds"], mc_rows)

    eig = np.array([r[1] for r in exact_rows])
    cost = np.array([FAMILY.cost(u) for u in FAMILY.designs()])
    i_abs, i_per = int(np.argmax(eig)), int(np.argmax(eig / cost))
    print("    best EIG          : beam {}, energy {:g}, at {:.4f} nats".format(
        *(FAMILY.decode(i_abs) + (eig[i_abs],))))
    print("    best EIG per cost : beam {}, energy {:g}, at {:.4f} nats/unit".format(
        *(FAMILY.decode(i_per) + ((eig / cost)[i_per],))))
    print("    median exact evaluation: {:.3g} s".format(
        float(np.median([r[4] for r in exact_rows]))))

    print("\nQuestion 2: greedy sequential design, {} environments, energy budget {:g}"
          .format(N_ENVS, BUDGET))
    save_environments(FAMILY, os.path.join(dd, "environments.csv"), seed=SEED,
                      n_envs=N_ENVS)
    seq = sequential_study(FAMILY, seed=SEED, n_rounds=400, n_envs=N_ENVS,
                           budget=BUDGET, policies=POLS,
                           trace_path=os.path.join(dd, "traces.csv"))
    save_csv(os.path.join(rd, "sequential.csv"),
             ["policy", "env", "round", "channel", "design", "spent", "nlpd",
              "pred_rmse", "param_error", "total_info", "seconds"], seq)

    report_paired(seq, os.path.join(rd, "paired.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
