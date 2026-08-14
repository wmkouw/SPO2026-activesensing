"""Time nested Monte Carlo needs to reach a fixed accuracy, rather than its error at fixed N.

Table 5 of the paper reports the nested-Monte-Carlo error at a fixed budget of ``N = 2000``.
Because the Monte Carlo cost is set by that choice, the speed ratio in the table reports the
choice as much as it reports a property of the member. This script replaces that with the
matched-accuracy statement: the wall clock the estimator needs to reach a target accuracy
against the exact value.

**Target.** Root mean square error of ``1e-3`` nats against the exact acquisition, an order
of magnitude below the smallest effect the paper resolves.

**Why not Richardson extrapolation.** ``notes/TODO-experiments.md`` suggests judging the
target with the bias-corrected estimate the correctness gate uses. That was tried first and
rejected on evidence. Richardson amplifies variance, since
``Var[(4 m_hi - m_lo)/3] = (16 Var_hi + Var_lo)/9``, so at affordable sample sizes the
corrected estimate is noisier than the plain one and its error is not a monotone function of
``N``. A pilot on the gamma member gave corrected errors of 0.0177, 0.0044, 0.0110 and
0.0090 nats at ``N`` of 125, 250, 500 and 1000: the first rung to meet any target would have
been luck. What is done instead is stronger and immune to that objection: bias and standard
deviation are estimated *separately* at each rung, so the two error sources are identified
rather than confounded, and neither can hide inside the other.

**Method.** For each member, at each rung of a geometric ladder in ``N = M``:

    bias(N)  = mean over repeats of (estimate - exact), averaged over designs
    sd(N)    = standard deviation across repeats, averaged over designs
    rmse(N)  = sqrt(bias^2 + sd^2)

Then ``log|bias|``, ``log sd`` and ``log time`` are regressed on ``log N``. Theory predicts
slopes of ``-1``, ``-1/2`` and ``2``: the bias decays as ``1/M``, the variance as ``1/N``,
and the cost is ``N M`` \\citep{rainforth2018nesting}. The fitted slopes are reported so the
reader can see whether the member is in that regime; a member whose strongest designs carry
several nats is not, because the inner estimator needs of order ``exp(EIG)`` samples first.

Solving ``rmse(N) = target`` with the fitted constants gives ``N*``, and the fitted time law
gives the wall clock there. Where ``N*`` exceeds the ladder it is an extrapolation and is
labelled as such; the accompanying note records the validation run that checks one.

**Timing discipline.** Single machine, single thread, one member at a time, matching the
caption of Table 5.

Run: python experiments/matched_accuracy.py [--members a,b] [--target 1e-3]
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from baselines.nested_mc import eig_nested_mc          # noqa: E402
from cpv import FAMILIES                               # noqa: E402
from experiments.common import save_csv                # noqa: E402

#: Members in the order Table 5 lists them, with the labels it uses.
#: Labels carry no comma: they are written into CSV unquoted, and save_csv now refuses a
#: value containing one because it would shift every later column.
TABLE_ORDER = [
    ("unbounded-continuous", "Gaussian location"),
    ("bounded-continuous", "gamma shape"),
    ("unbounded-discrete", "Poisson exposure"),
    ("bounded-discrete", "binomial trials"),
    ("matrix-variate", "matrix-variate"),
    ("multivariate-discrete", "multinomial trials"),
    ("plume-survey", "plume survey"),
    ("mimo-pilots", "MIMO pilots"),
]
LADDER = (250, 500, 1000, 2000, 4000, 8000)
N_DESIGNS = 6        # designs sampled across the grid; the full grid is unaffordable here
N_REPS = 12          # repeats per rung, enough for a usable standard deviation
SEED = 0
#: Stop climbing when one estimate at a rung costs more than this, so a member that is
#: hopeless does not consume the whole run. Recorded, so the stopping point is visible.
MAX_SECONDS_PER_ESTIMATE = 1.5


def pick_designs(family, k):
    """A spread of designs across the grid, including both ends."""
    d = np.asarray(family.designs())
    if d.size <= k:
        return d
    idx = np.unique(np.linspace(0, d.size - 1, k).round().astype(int))
    return d[idx]


def measure(family, prior, designs, n, n_reps, seed):
    """Bias, its standard error, the standard deviation, and per-estimate wall clock.

    The standard error of the bias matters as much as the bias. With a finite number of
    repeats the sample mean of the estimates is itself uncertain by ``sd / sqrt(reps)``, and
    for the cheaper members at affordable ``N`` that uncertainty exceeds the bias, so a
    fitted bias law would be a fit to noise. Returning the standard error lets the caller
    detect that rather than fit through it.
    """
    bias, sd, secs = [], [], []
    for u in designs:
        exact = family.eig(prior, u)
        est = np.empty(n_reps)
        t0 = time.perf_counter()
        for r in range(n_reps):
            est[r] = eig_nested_mc(family, prior, u, n, n,
                                   np.random.default_rng(seed + 7919 * r))
        secs.append((time.perf_counter() - t0) / n_reps)
        bias.append(float(np.mean(est) - exact))
        sd.append(float(np.std(est, ddof=1)))
    sd_mean = float(np.mean(sd))
    return (float(np.mean(bias)), sd_mean / np.sqrt(n_reps), sd_mean,
            float(np.mean(secs)))


def fit_power(x, y):
    """Slope and intercept of ``log y = a log x + b``, plus the fit's R squared."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    a, b = np.polyfit(lx, ly, 1)
    pred = a * lx + b
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(a), float(b), r2


#: Exponent used to extrapolate wall clock beyond the measured ladder. The nested estimator
#: performs ``N * M`` likelihood evaluations, so with ``M = N`` the asymptotic cost is
#: quadratic and this is a property of the algorithm rather than of the fit. The *measured*
#: slope is below two in members whose per-sample work is heavy in Python, the matrix-variate
#: and complex ones, where drawing the parameter and factorising a covariance cost ``O(N)``
#: with a large constant and dominate the quadratic term over the affordable range. Fitting
#: those slopes and extrapolating them four orders of magnitude would understate the cost by
#: orders of magnitude, so the extrapolation uses the exponent the algorithm guarantees and
#: reports the fitted one alongside for the reader to see the overhead.
TIME_EXPONENT = 2.0


def extrapolate_time(n_star, n_ref, t_ref):
    """Wall clock at ``n_star``, anchored at the largest measured rung."""
    return float(t_ref * (float(n_star) / float(n_ref)) ** TIME_EXPONENT)


def solve_n_star(bias_fit, sd_fit, target, n_hi):
    """Smallest ``N`` on the fitted laws with ``sqrt(bias^2 + sd^2) <= target``.

    Solved by bisection on a grid rather than in closed form, because the two components
    have different exponents and the crossing has no tidy expression.
    """
    a_b, b_b, _ = bias_fit
    a_s, b_s, _ = sd_fit

    def rmse(n):
        bias = np.exp(b_b) * n ** a_b
        sd = np.exp(b_s) * n ** a_s
        return float(np.sqrt(bias ** 2 + sd ** 2))

    if rmse(n_hi) <= target:
        lo, hi = 1.0, float(n_hi)
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if rmse(mid) <= target:
                hi = mid
            else:
                lo = mid
        return float(hi), False
    n = float(n_hi)
    for _ in range(400):
        n *= 1.15
        if rmse(n) <= target:
            return n, True
        if n > 1e18:
            return float("inf"), True
    return float("inf"), True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=1e-3, help="RMSE target in nats")
    ap.add_argument("--members", default=None, help="comma-separated subset")
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--designs", type=int, default=N_DESIGNS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    wanted = None if a.members is None else set(a.members.split(","))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "results-matched-accuracy")
    os.makedirs(out, exist_ok=True)

    print("target RMSE {:.1e} nats, {} designs per member, {} repeats per rung".format(
        a.target, a.designs, a.reps))
    ladder_rows, summary_rows = [], []

    for key, label in TABLE_ORDER:
        if wanted is not None and key not in wanted:
            continue
        family = FAMILIES[key]()
        prior = family.channels(np.random.default_rng(SEED))[0][0]
        designs = pick_designs(family, a.designs)
        eig_max = max(family.eig(prior, u) for u in designs)
        print("\n{} ({}), {} designs, max EIG {:.2f} nats".format(
            label, key, len(designs), eig_max))
        print("  {:>7} {:>11} {:>9} {:>11} {:>11} {:>11} {:>5}".format(
            "N", "bias", "bias se", "sd", "rmse", "s/estimate", "res?"))
        ns, biases, bses, sds, times, t2000 = [], [], [], [], [], float("nan")
        for n in LADDER:
            mb, bse, sd, secs = measure(family, prior, designs, n, a.reps, SEED)
            rmse = float(np.sqrt(mb ** 2 + sd ** 2))
            resolved = abs(mb) > 2.0 * bse
            print("  {:7d} {:+11.5f} {:9.5f} {:11.5f} {:11.5f} {:11.4g} {:>5}".format(
                n, mb, bse, sd, rmse, secs, "yes" if resolved else ""))
            ladder_rows.append((label, key, n, mb, bse, sd, rmse, secs,
                                1.0 if resolved else 0.0))
            ns.append(n); biases.append(abs(mb)); bses.append(bse)
            sds.append(sd); times.append(secs)
            if n == 2000:
                t2000 = secs
            if secs > MAX_SECONDS_PER_ESTIMATE:
                print("  stopping the ladder: one estimate now costs {:.2g} s".format(secs))
                break

        sd_fit = fit_power(ns, sds)
        time_fit = fit_power(ns, times)
        # Fit the bias law only on rungs where the bias is resolved against its own standard
        # error. Fewer than three such rungs and there is nothing to fit, in which case the
        # error is taken to be the standard deviation alone. That understates the true error,
        # so the resulting N* and time are lower bounds, which is the conservative direction
        # for the paper's claim.
        res = [i for i in range(len(ns)) if biases[i] > 2.0 * bses[i]]
        bias_resolved = len(res) >= 3
        if bias_resolved:
            bias_fit = fit_power([ns[i] for i in res], [biases[i] for i in res])
        else:
            bias_fit = (0.0, -np.inf, float("nan"))   # contributes nothing to the RMSE
        print("  fitted slopes: sd {:+.2f} (R2 {:.3f}), time {:+.2f} (R2 {:.3f})".format(
            sd_fit[0], sd_fit[2], time_fit[0], time_fit[2]))
        if bias_resolved:
            print("  bias resolved at {} of {} rungs, slope {:+.2f} (R2 {:.3f})".format(
                len(res), len(ns), bias_fit[0], bias_fit[2]))
        else:
            print("  bias not resolved above its standard error at {} of {} rungs, so the "
                  "error is taken as the standard deviation alone and N* is a lower bound"
                  .format(len(res), len(ns)))
        print("  theory says sd -0.5, bias -1, time +2")

        # Held-out check on the extrapolation: refit without the top rung and predict it.
        if len(ns) >= 4:
            sd_cv = fit_power(ns[:-1], sds[:-1])
            t_cv = fit_power(ns[:-1], times[:-1])
            sd_pred = float(np.exp(sd_cv[1]) * ns[-1] ** sd_cv[0])
            t_pred = float(np.exp(t_cv[1]) * ns[-1] ** t_cv[0])
            print("  held-out check at N={}: sd predicted {:.5f} vs measured {:.5f} "
                  "({:+.0f}%), time predicted {:.3g} vs measured {:.3g} ({:+.0f}%)".format(
                      ns[-1], sd_pred, sds[-1], 100 * (sd_pred / sds[-1] - 1.0),
                      t_pred, times[-1], 100 * (t_pred / times[-1] - 1.0)))
            cv_sd_err = float(sd_pred / sds[-1] - 1.0)
        else:
            cv_sd_err = float("nan")

        if abs(time_fit[0] - TIME_EXPONENT) > 0.25:
            print("  measured time slope {:+.2f} is below the guaranteed {:+.1f}: the"
                  " affordable range is dominated by per-sample overhead, so the"
                  " extrapolation uses {:+.1f}".format(
                      time_fit[0], TIME_EXPONENT, TIME_EXPONENT))

        n_star, extrapolated = solve_n_star(bias_fit, sd_fit, a.target, ns[-1])
        if np.isfinite(n_star):
            t_star = extrapolate_time(n_star, ns[-1], times[-1])
            print("  N* = {:.3g}{}, time there {:.4g} s per design{}".format(
                n_star, " (extrapolated)" if extrapolated else "", t_star,
                "; {:.0f}x the N=2000 cost".format(t_star / t2000)
                if np.isfinite(t2000) and t2000 > 0 else ""))
        else:
            t_star = float("inf")
            print("  N* not reachable on the fitted laws; report a lower bound")
        summary_rows.append((label, key, eig_max, ns[-1], times[-1], t2000,
                             bias_fit[0] if bias_resolved else float("nan"),
                             sd_fit[0], time_fit[0],
                             n_star, t_star, 1.0 if extrapolated else 0.0,
                             1.0 if bias_resolved else 0.0, cv_sd_err))

    save_csv(os.path.join(out, "ladder.csv"),
             ["member", "key", "n", "bias_mean", "bias_se", "sd", "rmse",
              "seconds_per_estimate", "bias_resolved"], ladder_rows)
    save_csv(os.path.join(out, "summary.csv"),
             ["member", "key", "max_eig", "n_max_run", "seconds_at_n_max",
              "seconds_at_n_2000", "bias_slope", "sd_slope", "time_slope", "n_star",
              "seconds_at_n_star", "extrapolated", "bias_resolved", "cv_sd_rel_err"],
             summary_rows)

    print("\n{:<22} {:>10} {:>12} {:>12} {:>10}".format(
        "member", "N*", "s/design", "x N=2000 cost", "bound"))
    for r in summary_rows:
        ratio = r[10] / r[5] if np.isfinite(r[5]) and r[5] > 0 else float("nan")
        print("{:<22} {:>10.3g} {:>12.4g} {:>12.0f} {:>10}".format(
            r[0], r[9], r[10], ratio,
            "lower" if r[12] < 0.5 else "est."))
    print("\n'lower' means the bias was not resolved at this sample size, so the error was")
    print("taken as the standard deviation alone and the figure understates the true cost.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
