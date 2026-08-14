"""Figures for the MIMO pilot-design study.

Three panels. (a) the design geometry: leverage against beam index, one line per pilot
energy, which is what the simulated spatial covariance supplies and what makes the beam
choice a decision. (b) held-out loss against cumulative pilot energy, the budget the
policies spend. (c) paired terminal differences against the reference, with intervals.

Run: python experiments/exp9-mimo-pilots/visualize.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import MimoPilots                                       # noqa: E402
from cpv import viz                                              # noqa: E402
from experiments.common import (REFERENCE, figures_dir,           # noqa: E402
                                results_dir)

import matplotlib.pyplot as plt                                  # noqa: E402

FAMILY = MimoPilots()
viz.apply_style()

#: Shown in panel (b), direct-labelled so identity never rests on colour alone. Both
#: criteria appear in both variants, because the finding here is that the cost-aware and
#: cost-blind pairs separate further from each other than the two criteria do.
SHOWN = ["eig-per-cost", "maxent-per-cost", "exact-eig", "maxent", "random"]
STYLES = {"eig-per-cost": (viz.CAT[2], "-", 2.0),
          "exact-eig": (viz.CAT[2], (0, (4, 2)), 1.5),
          "maxent": (viz.CAT[0], "-", 1.5),
          "maxent-per-cost": (viz.CAT[0], (0, (4, 2)), 1.4),
          "d-optimality": (viz.CAT[1], "-", 1.5),
          "random": (viz.INK["muted"], (0, (1, 2)), 1.4)}
#: Vertical nudges, in nats, for direct labels that would otherwise overprint. The
#: cost-blind reference and random selection finish 0.1 nats apart, below label height.
LABEL_DY = {"exact-eig": 0.13, "random": -0.13}


def load(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                       dtype=None, encoding="utf-8"))


def main():
    rd, fd = results_dir(__file__), figures_dir(__file__)
    seq = load(os.path.join(rd, "sequential.csv"))
    paired = load(os.path.join(rd, "paired.csv"))

    prior = FAMILY.channels(np.random.default_rng(0))[0][0]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5))

    # (a) leverage across the codebook, one line per pilot energy
    ax = axes[0]
    for j, e in enumerate(FAMILY.energies):
        us = [u for u in FAMILY.designs() if FAMILY.decode(u)[1] == e]
        beams = [FAMILY.decode(u)[0] for u in us]
        g = [FAMILY.leverage(prior, u) for u in us]
        col = viz.CAT[j % len(viz.CAT)]
        ax.plot(beams, g, "o-", color=col, lw=1.8)
        viz.label_line(ax, beams[-1], g[-1], "$E={:g}$".format(e), col, dx=0.18)
    ax.set_yscale("log")
    ax.set_xlim(right=FAMILY.n_beams - 0.2 + 0.25 * FAMILY.n_beams)
    ax.set_xlabel("codebook beam index")
    ax.set_ylabel("leverage $g(u)$")
    ax.set_title("(a) design geometry, from Sionna", loc="left")

    # (b) held-out loss against cumulative pilot energy
    ax = axes[1]
    grid = np.linspace(1.0, float(seq["spent"].max()), 60)
    for policy in SHOWN:
        sel = seq["policy"] == policy
        if not np.any(sel):
            continue
        curves = []
        for env in np.unique(seq["env"][sel]):
            m = sel & (seq["env"] == env)
            sp, nl = seq["spent"][m], seq["nlpd"][m]
            o = np.argsort(sp)
            curves.append(np.interp(grid, sp[o], nl[o], left=np.nan,
                                    right=float(nl[o][-1])))
        stack = np.vstack(curves)
        seen = np.any(np.isfinite(stack), axis=0)
        mean = np.full(grid.shape, np.nan)
        mean[seen] = np.nanmean(stack[:, seen], axis=0)
        col, ls, lw = STYLES[policy]
        ax.plot(grid, mean, color=col, ls=ls, lw=lw)
        viz.label_line(ax, grid[-1], mean[-1], policy, col, dx=1.5,
                       dy=LABEL_DY.get(policy, 0.0))
    ax.set_xlim(right=float(grid[-1]) * 1.42)
    ax.set_xlabel("pilot energy spent")
    ax.set_ylabel("held-out NLPD (nats/obs.)")
    ax.set_title("(b) equal energy budget", loc="left")

    # (c) paired terminal differences with intervals
    ax = axes[2]
    o = np.argsort(paired["mean_diff"])
    names = [str(v) for v in paired["policy"][o]]
    mean, half = paired["mean_diff"][o], paired["half_width"][o]
    sig = paired["significant"][o] > 0.5
    y = np.arange(len(names))
    cols = [viz.CAT[1] if s else viz.INK["muted"] for s in sig]
    ax.barh(y, mean, height=0.62, color=cols, edgecolor=viz.INK["surface"], lw=1.0)
    ax.errorbar(mean, y, xerr=half, fmt="none", ecolor=viz.INK["secondary"],
                elinewidth=1.0, capsize=2.5)
    ax.axvline(0.0, color=viz.INK["primary"], lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_ylim(-0.7, len(names) - 0.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("terminal NLPD $-$ {} (nats/obs.)".format(REFERENCE))
    ax.set_title("(c) paired, Holm-corrected", loc="left")
    # Placed on the positive side, where the bottom row leaves space: the longest bar
    # here runs left, so the usual corner is occupied.
    viz.label_line(ax, float(mean.max()) * 0.28, -0.55, "filled: significant at 0.05",
                   viz.CAT[1], va="center")

    viz.savefig(fig, os.path.join(fd, "summary.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
