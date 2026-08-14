"""Figures for experiment: Matrix-variate extension of Mechanism I.

Reads ``results/`` and writes ``figures/``. Run after ``run.py``.

Run: python experiments/exp5-matrix-variate/visualize.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import MatrixNormalIW            # noqa: E402
from cpv import viz            # noqa: E402
from experiments.common import figures_dir, results_dir   # noqa: E402

import matplotlib.pyplot as plt   # noqa: E402

FAMILY = MatrixNormalIW(d=3, n_designs=9, n_channels=3)
viz.apply_style()


def load(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True,
                                       dtype=None, encoding="utf-8"))


def main():
    rd, fd = results_dir(__file__), figures_dir(__file__)
    exact = load(os.path.join(rd, "exact.csv"))
    mc = load(os.path.join(rd, "nested_mc.csv"))
    seq = load(os.path.join(rd, "sequential.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.4))

    # (a) the criteria across the design grid
    ax = axes[0]
    ax.plot(exact["design"], exact["pred_entropy"], color=viz.CAT[0],
            label="$H[y|u]$ (MaxEnt)")
    ax.plot(exact["design"], exact["aleatoric_entropy"], color=viz.CAT[1],
            label="$A(u)$ (aleatoric)")
    ax.plot(exact["design"], exact["eig"], color=viz.CAT[2], label="EIG (exact)")
    ax.set_xlabel(FAMILY.design_label)
    ax.set_ylabel("nats")
    ax.set_title("(a) criteria over the design grid", loc="left")
    ax.legend(loc="best", fontsize=7.5)

    # (b) accuracy against wall-clock: what the closed form is worth
    ax = axes[1]
    ns = np.unique(mc["n"])
    err = np.array([np.mean(mc["abs_err"][mc["n"] == n]) for n in ns])
    sec = np.array([np.mean(mc["seconds"][mc["n"] == n]) for n in ns])
    ax.plot(sec, err, "o-", color=viz.CAT[0], label="nested MC")
    for n, s, e in zip(ns, sec, err):
        ax.annotate("$N{=}%d$" % n, xy=(s, e), xytext=(3, 4),
                    textcoords="offset points", fontsize=7,
                    color=viz.INK["secondary"])
    t_exact = float(np.median(exact["seconds"]))
    ax.axvline(t_exact, color=viz.CAT[2], lw=1.6)
    ax.annotate("exact\n(error 0)", xy=(t_exact, err.max()), xytext=(5, -12),
                textcoords="offset points", fontsize=8, color=viz.CAT[2],
                fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("wall-clock per evaluation (s)")
    ax.set_ylabel("mean $|$EIG error$|$ (nats)")
    ax.set_title("(b) price of no closed form", loc="left")

    # (c) decision quality
    ax = axes[2]
    named = {"exact-eig": viz.CAT[2], "maxent": viz.CAT[0],
             "predictive-variance": viz.CAT[1]}
    for policy in ["exact-eig", "maxent", "predictive-variance", "nested-mc-eig",
                   "random"]:
        sel = seq["policy"] == policy
        if not np.any(sel):
            continue
        rounds = np.unique(seq["round"][sel])
        vals = [seq["nlpd"][sel & (seq["round"] == r)] for r in rounds]
        curve = np.array([np.mean(v) for v in vals])
        # Standard error across environments. The band is the unpaired scatter, so it
        # overlaps where the paired difference of Table 2 is still resolved: the
        # environments are shared, and it is the difference that carries the interval.
        sem = np.array([float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
                        for v in vals])
        col = named.get(policy, viz.INK["muted"])
        ax.fill_between(rounds, curve - sem, curve + sem, color=col, alpha=0.15, lw=0)
        if policy in named:
            ax.plot(rounds, curve, color=col, label=policy)
        else:
            ax.plot(rounds, curve, color=col, lw=1.2,
                    ls=(0, (4, 2)) if policy == "random" else (0, (1, 2)),
                    label=policy)
    ax.set_xlabel("measurement round")
    ax.set_ylabel("held-out NLPD (nats/obs.)")
    ax.set_title("(c) held-out predictive loss", loc="left")
    ax.legend(loc="best", fontsize=7)

    viz.savefig(fig, os.path.join(fd, "summary.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
