"""Negative control: the same two criteria on a posterior with no analytic marginal.

Every expensive arm elsewhere in the paper is nested Monte Carlo applied to a model that
does have an analytic marginal, so the cost comparison is internal to the class. This study
supplies the missing arm: expected information gain and predictive entropy, that is
infotaxis and entrotaxis, scored on OTTO's source-tracking problem, where the belief is a
grid over source position.

There is no correctness gate here and none is possible in the form the other studies use,
because the quantity being scored has no closed form to check against. What is checked
instead, in ``tools/otto_criteria.py``, is that the expected-information-gain criterion
implemented there reproduces OTTO's own infotaxis bit for bit and selects the same action at
every step, so the entrotaxis arm differs from the published policy only in the reduction it
applies to a shared belief propagation.

Reads the tables written by ``tools/otto_criteria.py`` and summarises them into
``results/``. Figures are produced separately by ``visualize.py``.

Run: python experiments/exp10-otto-control/run.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from experiments.common import data_dir, results_dir, save_csv   # noqa: E402

#: Range of per-design exact-acquisition costs in the analytic members, from Table 5 of the
#: paper, for reading the grid-belief cost against. Lower and upper ends of its exact column.
ANALYTIC_EXACT_S = (7.1e-6, 1.3e-4)
#: Range of its nested-Monte-Carlo column at N = 2000, the same table.
ANALYTIC_NMC_S = (8.7e-2, 1.6e0)


def load(path, skip):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                       skip_header=skip, dtype=None, encoding="utf-8"))


def main():
    dd, rd = data_dir(__file__), results_dir(__file__)
    for name in ("otto_cost.csv", "otto_agreement.csv", "otto_scaling.csv",
                 "otto_episodes.csv"):
        if not os.path.exists(os.path.join(dd, name)):
            print("missing {}. Generate the tables first with\n"
                  "    <otto-venv>/python tools/otto_criteria.py --out {}"
                  .format(name, dd))
            return 1

    cost = load(os.path.join(dd, "otto_cost.csv"), 3)
    agree = load(os.path.join(dd, "otto_agreement.csv"), 2)
    scal = load(os.path.join(dd, "otto_scaling.csv"), 3)
    eps = load(os.path.join(dd, "otto_episodes.csv"), 3)

    print("Question 1: what does a criterion cost when the marginal is not analytic?")
    print("    {:<12} {:>11} {:>11} {:>11} {:>13}".format(
        "policy", "belief (s)", "reduce (s)", "total (s)", "per decision"))
    rows = []
    for r in cost:
        own = float(r["eig_s"] if str(r["criterion"]) == "eig" else r["pent_s"])
        print("    {:<12} {:11.4g} {:11.4g} {:11.4g} {:13.4g}".format(
            str(r["policy"]), float(r["belief_s"]), own, float(r["total_s"]),
            float(r["per_decision_s"])))
        rows.append((str(r["policy"]), float(r["belief_s"]), own, float(r["total_s"]),
                     float(r["per_decision_s"]), int(r["n_decisions"]),
                     int(r["n_candidates"])))
    save_csv(os.path.join(rd, "cost.csv"),
             ["policy", "belief_s", "reduction_s", "total_s", "per_decision_s",
              "n_decisions", "n_candidates"], rows)

    lo, hi = min(float(r["total_s"]) for r in cost), max(float(r["total_s"]) for r in cost)
    print("\n    Read against Table 5, this is the result that needs stating carefully.")
    print("    grid belief, per candidate      : {:.2g} to {:.2g} s".format(lo, hi))
    print("    analytic members, per design    : {:.2g} to {:.2g} s".format(*ANALYTIC_EXACT_S))
    print("    nested Monte Carlo, per design  : {:.2g} to {:.2g} s".format(*ANALYTIC_NMC_S))
    print("    So at this problem size the non-conjugate belief costs what an analytic")
    print("    predictive costs, not what nested Monte Carlo costs. The absence of a")
    print("    closed form is not by itself expensive; what it removes is the")
    print("    independence of the cost from the size of the belief.")

    print("\n    Cost against the size of the belief, scored at the initial belief")
    print("    {:>5} {:>7} {:>9} {:>7} {:>12} {:>12}".format(
        "ndim", "N", "cells", "hits", "infotaxis", "entrotaxis"))
    for r in scal:
        print("    {:5d} {:7d} {:9d} {:7d} {:12.4g} {:12.4g}".format(
            int(r["ndim"]), int(r["n_per_dim"]), int(r["cells"]), int(r["n_hits"]),
            float(r["infotaxis_s"]), float(r["entrotaxis_s"])))
    save_csv(os.path.join(rd, "scaling.csv"),
             ["ndim", "n_per_dim", "cells", "n_hits", "n_actions", "belief_s", "eig_s",
              "pent_s", "infotaxis_s", "entrotaxis_s"],
             [tuple(float(r[c]) for c in ("ndim", "n_per_dim", "cells", "n_hits",
                                          "n_actions", "belief_s", "eig_s", "pent_s",
                                          "infotaxis_s", "entrotaxis_s")) for r in scal])

    cells = np.array([float(r["cells"]) for r in scal])
    tinf = np.array([float(r["infotaxis_s"]) for r in scal])
    slope_all = float(np.polyfit(np.log(cells), np.log(tinf), 1)[0])
    # Below a few thousand cells the per-candidate cost is dominated by fixed overhead, the
    # array allocations and the Python loop over hit values, so a fit over the whole range
    # understates the asymptotic exponent. Both are reported rather than only the flattering
    # one.
    big = cells >= 2000
    slope_big = float(np.polyfit(np.log(cells[big]), np.log(tinf[big]), 1)[0])
    print("    log-log slope of infotaxis cost against cell count:"
          " {:.2f} over the whole range, {:.2f} above 2000 cells".format(
              slope_all, slope_big))
    print("    the small configurations are dominated by fixed overhead; the large ones are")
    print("    linear in the belief, whereas the analytic cost is flat in it")
    worst = float(np.max(tinf))
    print("    largest belief here ({:.0f} cells) costs {:.2g} s per candidate,"
          " {:.0f}x the dearest analytic member".format(
              float(cells[int(np.argmax(tinf))]), worst, worst / ANALYTIC_EXACT_S[1]))

    print("\nQuestion 2: does the permitted disagreement between the criteria appear?")
    print("    {:<22} {:>9} {:>9} {:>12} {:>12}".format(
        "trajectory", "decisions", "same", "EIG regret", "as % of EIG"))
    arows = []
    for acting, label in (("eig", "infotaxis"), ("pent", "entrotaxis")):
        m = agree["acting"] == acting
        if not np.any(m):
            continue
        same = float(np.mean(agree["same"][m]))
        reg = agree["eig_regret"][m]
        frac = float(np.mean(reg / np.maximum(agree["eig_at_eig"][m], 1e-12)))
        print("    {:<22} {:9d} {:8.1f}% {:12.4f} {:11.1f}%".format(
            label, int(m.sum()), 100 * same, float(np.mean(reg)), 100 * frac))
        arows.append((label, int(m.sum()), same, float(np.mean(reg)),
                      float(np.median(reg)), float(np.percentile(reg, 90)),
                      float(np.max(reg)), frac,
                      float(np.mean(agree["pent_regret"][m]))))
    save_csv(os.path.join(rd, "agreement.csv"),
             ["trajectory", "n_decisions", "same_action_frac", "eig_regret_mean",
              "eig_regret_median", "eig_regret_p90", "eig_regret_max",
              "eig_regret_frac_of_best", "pent_regret_mean"], arows)

    print("\n    Consequence along the trajectory each criterion actually induces")
    print("    {:<22} {:>12} {:>12} {:>8}".format("policy", "mean steps", "median", "found"))
    erows = []
    for acting, label in (("eig", "infotaxis"), ("pent", "entrotaxis")):
        m = eps["acting"] == acting
        if not np.any(m):
            continue
        st = eps["steps"][m].astype(float)
        fnd = float(np.mean(eps["found"][m]))
        print("    {:<22} {:12.1f} {:12.1f} {:7.0f}%".format(
            label, float(np.mean(st)), float(np.median(st)), 100 * fnd))
        erows.append((label, int(m.sum()), float(np.mean(st)), float(np.median(st)), fnd))
    save_csv(os.path.join(rd, "episodes.csv"),
             ["policy", "n_episodes", "steps_mean", "steps_median", "found_frac"], erows)
    print("\n    This is a comparison of two criteria on one problem with one belief")
    print("    representation, not a comparison against the plume study of Section 5.2,")
    print("    which estimates the strength of sources at known positions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
