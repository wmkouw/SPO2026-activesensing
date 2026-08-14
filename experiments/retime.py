"""Re-measure the acquisition timings for every member, one member at a time.

The sequential studies are run in parallel across members, which is harmless for every
reported quantity except wall-clock: eight processes competing for cores inflate the
timings and, because they inflate them unevenly, distort the ratios that
Table~\\ref{tab:cost} rests on. This script recomputes only Question~1, sequentially, so
the timing column is measured on an otherwise idle machine. Nothing else is touched.

Run: python experiments/retime.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cpv import FAMILIES                                       # noqa: E402
from experiments.common import accuracy_cost_study, save_csv   # noqa: E402

#: Member name to experiment directory.
WHERE = {
    "unbounded-continuous": "exp1-unbounded-continuous",
    "bounded-continuous": "exp2-bounded-continuous",
    "unbounded-discrete": "exp3-unbounded-discrete",
    "bounded-discrete": "exp4-bounded-discrete",
    "matrix-variate": "exp5-matrix-variate",
    "multivariate-discrete": "exp6-multivariate-discrete",
    "plume-survey": "exp8-plume-survey",
    "mimo-pilots": "exp9-mimo-pilots",
}
SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    print("%-24s %12s %12s %12s" % ("member", "exact (s)", "nested MC (s)", "MC error"))
    for name, sub in WHERE.items():
        family = FAMILIES[name]()
        prior = family.channels(np.random.default_rng(SEED))[0][0]
        exact_rows, mc_rows = accuracy_cost_study(family, prior, seed=SEED)
        rd = os.path.join(HERE, sub, "results")
        save_csv(os.path.join(rd, "exact.csv"),
                 ["design", "eig", "pred_entropy", "aleatoric_entropy", "seconds"],
                 exact_rows)
        save_csv(os.path.join(rd, "nested_mc.csv"),
                 ["design", "n", "repeat", "eig_mc", "abs_err", "seconds"], mc_rows)
        n_max = max(r[1] for r in mc_rows)
        hi = [r for r in mc_rows if r[1] == n_max]
        print("%-24s %12.3g %12.3g %12.4f" % (
            name,
            float(np.median([r[4] for r in exact_rows])),
            float(np.mean([r[5] for r in hi])),
            float(np.mean([r[4] for r in hi]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
