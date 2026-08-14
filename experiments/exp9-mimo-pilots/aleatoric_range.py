"""The range of the aleatoric term over the candidate set, for the MIMO pilot study.

``A(u)`` is the expected conditional entropy, and its range over the candidate set is the
quantity Proposition 2 turns on: where ``A`` is constant on the set being ranked, predictive
entropy and expected information gain induce the same order. The paper reports that range for
every synthetic member and for the plume study, but for the pilot study it asserts only that
the users differ in prior confidence and noise level. This script supplies the number.

Two ranges are wanted and they answer different questions.

    within a user   ``A`` across the twenty-four (beam, energy) actions at fixed user. A
                    chi-action leaves the dispersion of the conditional law alone, so this
                    should be zero, and here it is zero *identically* rather than numerically:
                    the conditional law is ``CN(B^H phi(u), Sigma)``, whose dispersion is
                    ``Sigma`` whatever ``phi(u)`` is, so ``u`` does not appear in ``A`` at all.

    across users    ``A`` between the users of one environment. This is what Corollary 1 says
                    can break the coincidence even where the action leaves ``A`` alone, and it
                    is therefore the whole explanation for the separation the study measures.

The candidate set a policy actually ranks at a decision is the users of *one* environment
crossed with the action grid, so the across-user range is reported per environment and
summarised over the thirty. The single-seed value is also given, because that is how the
corresponding row of the paper's decision table was computed for the other members and it is
the comparable figure.

Finally the mechanism is tested rather than assumed. The paper states that predictive entropy
over-selects the noisier users. The recorded traces say which user each policy chose at each
round, so the selection share of a user can be regressed against its ``A``.

Run: python experiments/exp9-mimo-pilots/aleatoric_range.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from cpv import MimoPilots                                            # noqa: E402
from experiments.common import N_ENVS, data_dir, results_dir, save_csv  # noqa: E402

SEED = 0


def main():
    rd, dd = results_dir(__file__), data_dir(__file__)
    family = MimoPilots()
    designs = family.designs()

    # -- within a user, across the action grid -------------------------------
    print("Range of A within a user, across the {} (beam, energy) actions".format(
        len(designs)))
    worst = 0.0
    for env in range(N_ENVS):
        for k, (prior, _) in enumerate(family.channels(np.random.default_rng(SEED + env))):
            vals = np.array([family.aleatoric_entropy(prior, u) for u in designs])
            worst = max(worst, float(vals.max() - vals.min()))
    print("    largest range over all {} users of all {} environments: {:.3e} nats".format(
        family.n_channels * N_ENVS, N_ENVS, worst))
    print("    identically zero, not merely small: u does not enter A for a chi-action")

    # -- across users, within an environment --------------------------------
    per_env, rows = [], []
    a_by_env = {}
    for env in range(N_ENVS):
        chans = family.channels(np.random.default_rng(SEED + env))
        a_vals = np.array([family.aleatoric_entropy(pr, designs[0]) for pr, _ in chans])
        a_by_env[env] = a_vals
        per_env.append(float(a_vals.max() - a_vals.min()))
        for k in range(a_vals.size):
            rows.append((env, k, float(a_vals[k]), float(a_vals.max() - a_vals.min())))
    per_env = np.array(per_env)
    print("\nRange of A across the {} users of one environment".format(family.n_channels))
    print("    seed 0 environment    : {:.4f} nats   (comparable with the decision table)"
          .format(per_env[0]))
    print("    mean over {} environments: {:.4f} nats".format(N_ENVS, per_env.mean()))
    print("    median / min / max     : {:.4f} / {:.4f} / {:.4f}".format(
        float(np.median(per_env)), per_env.min(), per_env.max()))
    pooled = np.concatenate([a_by_env[e] for e in range(N_ENVS)])
    print("    pooled over all {} users: {:.4f} nats".format(pooled.size,
                                                            pooled.max() - pooled.min()))
    print("    A itself runs from {:.4f} to {:.4f} nats".format(pooled.min(), pooled.max()))

    save_csv(os.path.join(rd, "aleatoric_range.csv"),
             ["env", "user", "aleatoric_nats", "env_range_nats"], rows)

    # -- does predictive entropy over-select the noisier users? --------------
    tp = os.path.join(dd, "traces.csv")
    if not os.path.exists(tp):
        print("\ntraces.csv absent; run run.py to test the over-selection mechanism")
        return 0
    tr = np.genfromtxt(tp, delimiter=",", names=True, dtype=None, encoding="utf-8")
    print("\nDoes predictive entropy over-select the noisier users?")
    print("    {:<22} {:>14} {:>14} {:>10}".format(
        "policy", "mean A chosen", "share-A corr.", "rounds"))
    mrows = []
    for policy in ("exact-eig", "maxent", "predictive-variance", "eig-per-cost",
                   "maxent-per-cost", "random"):
        m = tr["policy"] == policy
        if not np.any(m):
            continue
        chosen_a, shares, aa = [], [], []
        for env in np.unique(tr["env"][m]):
            s = m & (tr["env"] == env)
            ch = tr["channel"][s].astype(int)
            a_vals = a_by_env[int(env)]
            chosen_a.extend(a_vals[ch])
            # Selection share of each user in this environment, against that user's A.
            for k in range(a_vals.size):
                shares.append(float(np.mean(ch == k)))
                aa.append(float(a_vals[k]))
        # Correlation between a user's aleatoric entropy and how often it is chosen. A
        # positive value is the over-selection the paper claims.
        corr = float(np.corrcoef(aa, shares)[0, 1]) if len(set(aa)) > 1 else float("nan")
        print("    {:<22} {:14.4f} {:14.3f} {:10d}".format(
            policy, float(np.mean(chosen_a)), corr, int(m.sum())))
        mrows.append((policy, float(np.mean(chosen_a)), corr, int(m.sum())))
    print("    mean A over all users, unweighted: {:.4f} nats".format(float(pooled.mean())))
    print("    a policy indifferent to noise level sits at that value with zero correlation")
    save_csv(os.path.join(rd, "aleatoric_selection.csv"),
             ["policy", "mean_A_chosen", "share_A_correlation", "n_rounds"], mrows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
