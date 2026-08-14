"""Figures for the plume-survey study.

Three panels, one physical claim each. (a) the sensing geometry: exposure per unit dwell
falls four orders of magnitude with standoff, which is what makes the cost question real.
(b) held-out loss against cumulative dwell, the budget the policies actually spend.
(c) paired terminal differences against the cost-aware reference, with intervals, so the
ranking in the text is not read off means alone.

Run: python experiments/exp8-plume-survey/visualize.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import viz                                             # noqa: E402
from cpv.plume import PlumeSurvey                               # noqa: E402
from experiments.common import REFERENCE, figures_dir, results_dir   # noqa: E402

import matplotlib.pyplot as plt                                 # noqa: E402

FAMILY = PlumeSurvey()
viz.apply_style()

#: Shown in panel (b): the reference, the criterion that separates from it, the
#: criterion that fails outright and its repair in the stabilised coordinate. Each is
#: direct-labelled and the legend is dropped there, so identity is never carried by
#: colour alone. Hue tracks the criterion and dash tracks the variant of it.
SHOWN = ["exact-eig", "maxent", "d-optimality", "d-optimality-stabilised"]
STYLES = {"exact-eig": (viz.CAT[2], "-", 2.0),
          "eig-per-cost": (viz.CAT[2], (0, (4, 2)), 1.4),
          "maxent": (viz.CAT[0], "-", 1.5),
          "maxent-per-cost": (viz.CAT[0], (0, (4, 2)), 1.4),
          "d-optimality": (viz.CAT[1], "-", 1.6),
          "d-optimality-stabilised": (viz.CAT[1], (0, (4, 2)), 1.6),
          "random": (viz.INK["muted"], (0, (1, 2)), 1.4)}

#: Vertical nudges, in nats, for direct labels that would otherwise overprint. The
#: reference and its stabilised-coordinate twin finish within 0.0001 nats of each other.
LABEL_DY = {"exact-eig": -0.014, "d-optimality-stabilised": 0.012}


def load(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                       dtype=None, encoding="utf-8"))


def main():
    rd, fd = results_dir(__file__), figures_dir(__file__)
    exact = load(os.path.join(rd, "exact.csv"))
    seq = load(os.path.join(rd, "sequential.csv"))
    paired = load(os.path.join(rd, "paired.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5))

    # (a) the geometry: one line per dwell, exposure against standoff
    ax = axes[0]
    for j, t in enumerate(FAMILY.dwells):
        us = [u for u in FAMILY.designs() if FAMILY.decode(u)[1] == t]
        d = [FAMILY.decode(u)[0] for u in us]
        e = [FAMILY.exposure(u) for u in us]
        col = viz.CAT[j % len(viz.CAT)]
        ax.plot(d, e, "o-", color=col, lw=1.8)
        viz.label_line(ax, d[-1], e[-1], "dwell {:g}".format(t), col, dx=0.25)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(right=26.0)
    ax.set_xlabel("standoff (correlation lengths)")
    ax.set_ylabel("exposure $f(u)$")
    ax.set_title("(a) sensing geometry, from OTTO", loc="left")

    # (b) held-out loss against cumulative dwell, not round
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
            # Hold the last score beyond a policy's final spend: a policy that
            # exhausts the budget early has stopped, it has not improved.
            curves.append(np.interp(grid, sp[o], nl[o], left=np.nan,
                                    right=float(nl[o][-1])))
        col, ls, lw = STYLES[policy]
        stack = np.vstack(curves)
        seen = np.any(np.isfinite(stack), axis=0)   # a policy costing 16 has no score below 16
        mean = np.full(grid.shape, np.nan)
        mean[seen] = np.nanmean(stack[:, seen], axis=0)
        ax.plot(grid, mean, color=col, ls=ls, lw=lw)
        # The two green curves finish 0.006 nats apart, which is below label height, so
        # they are pushed apart vertically rather than left to overprint each other.
        viz.label_line(ax, grid[-1], mean[-1], policy, col, dx=1.5,
                       dy=LABEL_DY.get(policy, 0.0))
    ax.set_xlim(right=float(grid[-1]) * 1.42)
    ax.set_xlabel("dwell time spent")
    ax.set_ylabel("held-out NLPD (nats/obs.)")
    ax.set_title("(b) equal dwell budget", loc="left")

    # (c) paired terminal differences with intervals, reference at zero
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
    # Orange marks the differences that survive the correction, so the coding is stated
    # rather than left to the caption alone.
    viz.label_line(ax, float(mean.max()) * 0.55, -0.55, "filled: significant at 0.05",
                   viz.CAT[1], va="center")

    viz.savefig(fig, os.path.join(fd, "summary.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
