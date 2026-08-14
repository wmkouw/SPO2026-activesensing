"""Re-derive the matched-accuracy summary from a saved ladder, without re-measuring.

``matched_accuracy.py`` writes ``ladder.csv``, which holds every measurement: bias, its
standard error, the standard deviation and the wall clock at each rung. Everything after
that is arithmetic, so this script recomputes the fits, the target-meeting sample size and
the extrapolated wall clock from that file. It exists so that a change to how the
extrapolation is done, of which there has been one, does not require repeating hours of
Monte Carlo.

Run: python experiments/matched_accuracy_report.py [--target 1e-3]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from experiments.common import save_csv                                     # noqa: E402
from experiments.matched_accuracy import (TABLE_ORDER, TIME_EXPONENT,        # noqa: E402
                                         extrapolate_time, fit_power,
                                         solve_n_star)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=1e-3)
    ap.add_argument("--dir", default=None)
    a = ap.parse_args(argv)
    d = a.dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                              "results-matched-accuracy")

    lad = np.genfromtxt(os.path.join(d, "ladder.csv"), delimiter=",", names=True,
                        dtype=None, encoding="utf-8")
    rows = []
    print("target RMSE {:.1e} nats; time extrapolated with exponent {:+.1f}".format(
        a.target, TIME_EXPONENT))
    print("\n{:<22} {:>8} {:>7} {:>7} {:>10} {:>7} {:>11} {:>11} {:>9}".format(
        "member", "Nmax", "sd sl.", "b sl.", "N*", "reach", "s/design", "x N=2000",
        "kind"))

    for key, label in TABLE_ORDER:
        m = lad["key"] == key
        if not np.any(m):
            continue
        ns = lad["n"][m].astype(float)
        o = np.argsort(ns)
        ns = ns[o]
        bias = np.abs(lad["bias_mean"][m][o])
        bse = lad["bias_se"][m][o]
        sd = lad["sd"][m][o]
        secs = lad["seconds_per_estimate"][m][o]

        sd_fit = fit_power(ns, sd)
        time_fit = fit_power(ns, secs)
        res = [i for i in range(ns.size) if bias[i] > 2.0 * bse[i]]
        bias_resolved = len(res) >= 3
        if bias_resolved:
            bias_fit = fit_power(ns[res], bias[res])
        else:
            bias_fit = (0.0, -np.inf, float("nan"))

        n_star, extrap = solve_n_star(bias_fit, sd_fit, a.target, ns[-1])
        t_star = extrapolate_time(n_star, ns[-1], secs[-1]) if np.isfinite(n_star) \
            else float("inf")
        i2000 = np.argmin(np.abs(ns - 2000.0))
        t2000 = float(secs[i2000]) if abs(ns[i2000] - 2000.0) < 1 else float("nan")
        ratio = t_star / t2000 if np.isfinite(t2000) and t2000 > 0 else float("nan")
        # How far beyond the measured ladder the answer sits. The held-out checks validate
        # the laws over the measured decade; a reach of many hundreds is a different kind of
        # claim from a reach of twenty and is labelled so.
        reach = float(n_star) / float(ns[-1]) if np.isfinite(n_star) else float("inf")
        if not bias_resolved:
            kind = "lower bd"
        elif reach > 500.0:
            kind = "unreached"
        else:
            kind = "estimate"
        print("{:<22} {:>8.0f} {:>7.2f} {:>7} {:>10.3g} {:>7.0f} {:>11.4g} {:>11.3g} "
              "{:>9}".format(
                  label, ns[-1], sd_fit[0],
                  "{:+.2f}".format(bias_fit[0]) if bias_resolved else "n/r",
                  n_star, reach, t_star, ratio, kind))
        rows.append((label, key, float(ns[-1]), float(secs[-1]), t2000,
                     sd_fit[0], bias_fit[0] if bias_resolved else float("nan"),
                     time_fit[0], TIME_EXPONENT, n_star, t_star, ratio,
                     1.0 if extrap else 0.0, 1.0 if bias_resolved else 0.0,
                     float(sd[-1]), float(bias[-1]),
                     float(np.sqrt(bias[-1] ** 2 + sd[-1] ** 2)), reach, kind))

    save_csv(os.path.join(d, "summary.csv"),
             ["member", "key", "n_max_run", "seconds_at_n_max", "seconds_at_n_2000",
              "sd_slope", "bias_slope", "time_slope_fitted", "time_slope_used",
              "n_star", "seconds_at_n_star", "ratio_to_n2000", "extrapolated",
              "bias_resolved", "sd_at_n_max", "bias_at_n_max", "rmse_at_n_max",
              "extrapolation_reach", "kind"], rows)

    print("\n'lower bd': the bias was not resolved above its standard error, so the error")
    print("was taken as the standard deviation alone and the figure understates the cost.")
    print("Hours per design at N*: " + ", ".join(
        "{} {:.1f}".format(r[0].split(",")[0], r[10] / 3600.0) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
