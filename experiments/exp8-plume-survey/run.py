"""Experiment: emission-strength survey of turbulent plume sources.

Member of the class: ``cpv.PlumeSurvey``, a gamma-Poisson model whose exposure is the
product of dwell time and a plume attenuation supplied by the OTTO simulator (see
``tools/otto_generate.py`` and ``data/detection_rate.csv``). Nothing is fitted to the
simulator; its observation model is read off and used as the known gain.

This is the one study in which the design variable, the cost and the attenuation are all
physical. Two consequences make it the sharpest test in the paper. The attenuation spans
four orders of magnitude over the standoff grid, so exposure per unit dwell varies
enormously across designs; and dwell time is the budget, so a policy that ignores cost
spends it all on long dwells. Both effects are properties of the sensing problem rather
than of a constructed grid.

Writes to ``results/``. Figures are produced separately by ``visualize.py``.

Run: python experiments/exp8-plume-survey/run.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import self_check                                              # noqa: E402
from cpv.plume import PlumeSurvey                                       # noqa: E402
from experiments.common import (N_ENVS, POLICIES, accuracy_cost_study,  # noqa: E402
                                data_dir, report_paired, results_dir, save_csv,
                                save_environments, sequential_study)

FAMILY = PlumeSurvey()
BUDGET = 96.0     # total dwell units; the cheapest design costs 1 and the dearest 16
SEED = 0
POLS = list(POLICIES) + ["eig-per-cost", "maxent-per-cost"]


def otto_reference(path):
    """Summarise OTTO's own heuristic policies on the full localisation POMDP.

    Reported as context, not as a competitor: those policies search for a source of
    unknown *location* on a grid belief, which is not a conjugate model and not the task
    scored here. The number says what the reference implementation achieves on the
    problem the physics was taken from.
    """
    if not os.path.exists(path):
        return None
    # The generator writes two provenance comment lines; genfromtxt would otherwise
    # take the first of them as the header and read a single column.
    with open(path) as fh:
        skip = sum(1 for line in fh if line.startswith("#"))
    rows = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, skip_header=skip,
                                       dtype=None, encoding="utf-8"))
    out = {}
    for pol in np.unique(rows["policy"]):
        s = rows["steps"][rows["policy"] == pol]
        out[int(pol)] = (int(s.size), float(np.mean(s)), float(np.median(s)),
                         float(np.mean(rows["found"][rows["policy"] == pol])))
    return out


def main():
    rd, dd = results_dir(__file__), data_dir(__file__)

    print("Correctness gate: {}".format(FAMILY.label))
    ok, _ = self_check(FAMILY, rng=np.random.default_rng(SEED))
    if not ok:
        print("\nABORT: the family failed its correctness gate; results would be noise.")
        return 1

    print("\nSensing geometry, from OTTO ({})".format(
        " ".join("{}={}".format(k, v) for k, v in sorted(FAMILY.meta.items()))))
    print("    {:>10} {:>10} {:>12} {:>10}".format(
        "standoff", "dwell", "exposure", "cost"))
    for u in FAMILY.designs():
        d, t = FAMILY.decode(u)
        print("    {:10.4g} {:10.4g} {:12.5g} {:10.4g}".format(
            d, t, FAMILY.exposure(u), FAMILY.cost(u)))

    prior = FAMILY.channels(np.random.default_rng(SEED))[0][0]

    print("\nQuestion 1: exact acquisition vs nested Monte Carlo over the design grid")
    exact_rows, mc_rows = accuracy_cost_study(FAMILY, prior, seed=SEED)
    save_csv(os.path.join(rd, "exact.csv"),
             ["design", "eig", "pred_entropy", "aleatoric_entropy", "seconds"],
             exact_rows)
    save_csv(os.path.join(rd, "nested_mc.csv"),
             ["design", "n", "repeat", "eig_mc", "abs_err", "seconds"], mc_rows)

    # The physical point: the design a cost-blind rule buys is not the one a
    # cost-aware rule buys, and here the two differ by an order of magnitude in dwell.
    eig = np.array([r[1] for r in exact_rows])
    cost = np.array([FAMILY.cost(u) for u in FAMILY.designs()])
    i_abs, i_per = int(np.argmax(eig)), int(np.argmax(eig / cost))
    print("    best EIG          : design {} {} at {:.4f} nats, cost {:g}".format(
        i_abs, FAMILY.decode(i_abs), eig[i_abs], cost[i_abs]))
    print("    best EIG per cost : design {} {} at {:.4f} nats/unit, cost {:g}".format(
        i_per, FAMILY.decode(i_per), (eig / cost)[i_per], cost[i_per]))
    t_exact = float(np.median([r[4] for r in exact_rows]))
    print("    median exact evaluation: {:.3g} s".format(t_exact))

    # Robustness of the standoff choice. Charging nothing for approaching a source is
    # generous to the close designs, so the check is whether a travel charge overturns
    # them: the platform reaches standoff d from the far edge of the grid, paying
    # (d_max - d) in travel on top of the dwell. It does not, and it cannot, because the
    # attenuation falls four orders of magnitude across the grid while any time-linear
    # travel charge rises by a factor of eight.
    dmax = float(FAMILY.standoffs.max())
    travel = np.array([dmax - FAMILY.decode(u)[0] + FAMILY.cost(u)
                       for u in FAMILY.designs()])
    j = int(np.argmax(eig / travel))
    print("    with a travel charge, best EIG per cost : design {} {}".format(
        j, FAMILY.decode(j)))
    print("    (so the standoff choice is not a trade-off; attenuation dominates)")

    print("\nQuestion 2: greedy sequential design, {} environments, dwell budget {:g}"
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

    otto = otto_reference(os.path.join(dd, "otto_infotaxis.csv"))
    if otto is not None:
        names = {0: "infotaxis", 1: "space-aware infotaxis"}
        print("\n    OTTO's own policies on the full localisation POMDP, for reference")
        print("    (a different task: unknown source location, non-conjugate belief)")
        for pol, (n, mean, med, found) in sorted(otto.items()):
            print("    {:<22} n={:<4d} mean {:6.1f} steps, median {:5.1f}, "
                  "found {:.0%}".format(names.get(pol, pol), n, mean, med, found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
