"""Figures for the negative control.

Two panels, one per question. (a) per-candidate cost against the size of the belief, with
the analytic band from Table 5 drawn behind it, so the claim being made is visible: the
analytic cost is flat in the belief and the grid cost is linear in it, and at the standard
two-dimensional setting the two coincide. (b) the distribution of what following predictive
entropy costs in information gain, along each criterion's own trajectory, which answers
whether the permitted disagreement materialises.

Run: python experiments/exp10-otto-control/visualize.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import viz                                              # noqa: E402
from experiments.common import figures_dir, results_dir          # noqa: E402

import matplotlib.pyplot as plt                                  # noqa: E402

viz.apply_style()

#: Exact-acquisition and nested-Monte-Carlo cost ranges from Table 5, for the backdrop.
ANALYTIC_EXACT_S = (7.1e-6, 1.3e-4)
ANALYTIC_NMC_S = (8.7e-2, 1.6e0)


def load(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                       dtype=None, encoding="utf-8"))


def main():
    rd, fd = results_dir(__file__), figures_dir(__file__)
    scal = load(os.path.join(rd, "scaling.csv"))
    dd = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    agree = np.atleast_1d(np.genfromtxt(os.path.join(dd, "otto_agreement.csv"),
                                        delimiter=",", names=True, skip_header=2,
                                        dtype=None, encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))

    # (a) cost against belief size, against the analytic bands
    ax = axes[0]
    ax.axhspan(*ANALYTIC_NMC_S, color=viz.INK["muted"], alpha=0.16, lw=0)
    ax.axhspan(*ANALYTIC_EXACT_S, color=viz.CAT[2], alpha=0.16, lw=0)
    order = np.argsort(scal["cells"])
    cells = scal["cells"][order]
    for key, col, lab in (("infotaxis_s", viz.CAT[0], "infotaxis"),
                          ("entrotaxis_s", viz.CAT[1], "entrotaxis")):
        ax.plot(cells, scal[key][order], "o-", color=col, lw=1.8)
        viz.label_line(ax, cells[-1], scal[key][order][-1], lab, col, dx=0.12 * cells[-1])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(right=cells[-1] * 4.5)
    ax.set_xlabel("cells in the belief over source position")
    ax.set_ylabel("seconds per scored candidate")
    ax.set_title("(a) cost is linear in the belief", loc="left")
    # Band labels sit on the band edges rather than their midlines, which the series
    # occupy at the left-hand end of the axis.
    viz.label_line(ax, cells[0] * 0.85, ANALYTIC_EXACT_S[0] * 1.15,
                   "analytic members", viz.CAT[2], va="bottom")
    viz.label_line(ax, cells[0] * 0.85, ANALYTIC_NMC_S[1] * 0.75,
                   "nested Monte Carlo", viz.INK["secondary"], va="top")

    # (b) how much information gain is given up by following predictive entropy
    ax = axes[1]
    bins = np.linspace(0.0, 1.1, 34)
    for acting, col, lab in (("eig", viz.CAT[0], "along infotaxis"),
                             ("pent", viz.CAT[1], "along entrotaxis")):
        m = agree["acting"] == acting
        if not np.any(m):
            continue
        r = agree["eig_regret"][m]
        ax.hist(np.clip(r, bins[0], bins[-1]), bins=bins, color=col, alpha=0.55,
                label="{} ({} decisions)".format(lab, int(m.sum())),
                weights=np.full(r.size, 1.0 / r.size))
        ax.axvline(float(np.mean(r)), color=col, lw=1.6, ls=(0, (4, 2)))
    ax.set_xlabel("information gain given up by maximising predictive entropy (nats)")
    ax.set_ylabel("fraction of decisions")
    ax.set_title("(b) the disagreement materialises", loc="left")
    ax.legend(loc="upper right", fontsize=7.5)

    viz.savefig(fig, os.path.join(fd, "summary.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
