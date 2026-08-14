"""Negative control: the two criteria of the paper on a posterior with no analytic marginal.

Every expensive arm elsewhere in this work is nested Monte Carlo applied to a model that
*does* have an analytic marginal, so the cost comparison is internal to the class. This
script supplies the missing arm. It scores the same two criteria, expected information gain
and predictive entropy, on the OTTO source-tracking problem, where the belief is a grid over
source position and no analytic marginal exists.

    infotaxis   expected information gain, Vergassola, Villermaux and Shraiman (2007).
                Shipped by OTTO as policy 0.
    entrotaxis  predictive entropy, Hutchinson et al. (2018). Not shipped by OTTO, so it is
                implemented here on OTTO's own belief machinery.

Implementing entrotaxis this way is deliberate and is what makes the cost figures
comparable. OTTO's infotaxis already forms, for each candidate move, the predictive
distribution ``p_hit`` over the number of hits the move would return; it then averages the
posterior entropy over source position against it. Entrotaxis is the Shannon entropy of that
same ``p_hit``. So the two criteria share every expensive step, the per-action belief
propagation, and differ only in a final reduction. Timing them inside one loop therefore
isolates the criterion from the belief representation, which is the comparison the paper
needs: the representation is what costs, not the choice of criterion.

Three quantities are written.

    otto_cost.csv       wall clock per scored candidate and per decision, split into the
                        shared belief propagation and each criterion's own reduction, so the
                        numbers can be read against the analytic members of the paper's
                        cost table.

    otto_agreement.csv  per decision, whether the two criteria choose the same action and
                        what following the other one costs in nats, so the question of
                        whether the permitted disagreement materialises is answered with a
                        distribution rather than an anecdote.

    otto_episodes.csv   per episode, the outcome under each policy. Recorded for
                        completeness; this problem is source *localisation* and is not the
                        paper's plume study, so these are not a sensing-performance
                        comparison against it.

Run in a virtual environment that has OTTO installed, from the repository root:

    <otto-venv>/python tools/otto_criteria.py --out experiments/exp10-otto-control/data
"""

import argparse
import os
import sys
import time
from copy import deepcopy

import numpy as np

EPS = 1e-10

#: Tie-break tolerance. OTTO does not take a plain argmax: it selects the first action
#: within ``EPSILON_CHOICE`` of the best value, which matters because the criterion is
#: exactly tied between symmetric moves on the first steps of an episode. The same rule is
#: applied to both criteria here, so that neither is advantaged by how ties are resolved.
EPS_CHOICE = 1e-10


def _argbest(score, admissible):
    """First admissible action within ``EPS_CHOICE`` of the best score, as OTTO does."""
    masked = np.where(admissible, score, -np.inf)
    best = np.max(masked)
    return int(np.argwhere(np.abs(masked - best) < EPS_CHOICE).flatten()[0])


def _both_criteria(env, timers):
    """Score every admissible action by both criteria, sharing the belief propagation.

    Returns ``(eig, pent, admissible)``: expected information gain in nats, predictive
    entropy in nats, and a boolean mask. ``timers`` accumulates seconds under the keys
    ``belief``, ``eig`` and ``pent``, and counts scored candidates under ``n``.

    The body follows OTTO's ``HeuristicPolicy._infotaxis`` so that the shared work is
    literally the same work, with the two reductions separated and timed apart.
    """
    n_act = env.Nactions
    eig = np.full(n_act, -np.inf)
    pent = np.full(n_act, -np.inf)
    admissible = np.zeros(n_act, dtype=bool)

    for a in range(n_act):
        agent_, move_possible = env._move(a, env.agent)
        if not move_possible:
            continue
        admissible[a] = True

        t0 = time.perf_counter()
        p_source_ = deepcopy(env.p_source)
        p_end = p_source_[tuple(agent_)]
        p_source_[tuple(agent_)] = 0.0
        s = np.sum(p_source_)
        if s > EPS:
            p_source_ /= s
        p_evidence = env._extract_N_from_2N(input=env.p_Poisson, origin=agent_)
        p_source_ = p_source_ * p_evidence
        # Predictive distribution over the number of hits this move would return. Both
        # criteria are functions of this array and of the posteriors it normalises.
        p_hit = np.sum(p_source_, axis=tuple(range(1, p_source_.ndim)))
        for h in range(env.Nhits):
            if p_hit[h] > EPS:
                p_source_[h] /= p_hit[h]
        timers["belief"] += time.perf_counter() - t0
        timers["n"] += 1

        # Expected information gain: current entropy less the expected posterior entropy.
        t0 = time.perf_counter()
        ent_post = env._entropy(p_source_, axes=tuple(range(1, p_source_.ndim)))
        expected_S = (1.0 - p_end) * np.sum(p_hit * ent_post)
        eig[a] = env.entropy - expected_S
        timers["eig"] += time.perf_counter() - t0

        # Predictive entropy of the same p_hit: the entrotaxis criterion.
        t0 = time.perf_counter()
        q = p_hit[p_hit > EPS]
        pent[a] = float(-np.sum(q * np.log(q)))
        timers["pent"] += time.perf_counter() - t0

    return eig, pent, admissible


def run_episodes(ndim, lam_over_dx, r_dt, n_episodes, max_steps, seed, follow):
    """Run episodes, scoring both criteria at every decision and acting on ``follow``.

    ``follow`` is ``"eig"`` for infotaxis or ``"pent"`` for entrotaxis. Both criteria are
    computed at every step whichever is followed, so the agreement statistics are collected
    along the trajectory the acting policy actually visits.
    """
    from otto.classes.sourcetracking import SourceTracking as ST

    timers = {"belief": 0.0, "eig": 0.0, "pent": 0.0, "n": 0}
    decisions, episodes = [], []
    n_decisions = 0

    for ep in range(n_episodes):
        np.random.seed(seed + 1000 * (0 if follow == "eig" else 1) + ep)
        env = ST(Ndim=ndim, lambda_over_dx=lam_over_dx, R_dt=r_dt, draw_source=True)
        env.restart()
        done, steps = False, 0
        while not done and steps < max_steps:
            eig, pent, ok = _both_criteria(env, timers)
            if not ok.any():
                break
            a_eig = _argbest(eig, ok)
            a_pent = _argbest(pent, ok)
            # What does following the other criterion cost, measured in the units of each?
            decisions.append((
                follow, ep, steps, int(ok.sum()), a_eig, a_pent,
                int(a_eig == a_pent),
                float(eig[a_eig]), float(eig[a_pent]),
                float(eig[a_eig] - eig[a_pent]),
                float(pent[a_pent]), float(pent[a_eig]),
                float(pent[a_pent] - pent[a_eig]),
                float(env.entropy), int(env.Nactions)))
            n_decisions += 1
            action = a_eig if follow == "eig" else a_pent
            _, done, _ = env.step(action, quiet=True)
            steps += 1
        episodes.append((follow, ep, steps, int(done), float(env.entropy)))

    return timers, decisions, episodes, n_decisions


def scaling_sweep(configs, n_rep, seed):
    """Per-candidate criterion cost against the size of the belief representation.

    The single-configuration figures answer the question the paper's cost table asks, but
    they answer it at one problem size, and at the standard two-dimensional OTTO setting a
    grid belief turns out to cost about what an analytic predictive costs. That is worth
    reporting and it is also why this sweep exists: the analytic cost is independent of any
    belief representation, whereas this one is linear in the number of cells, so the
    comparison at a single size understates the difference by however much the belief is
    later refined. Scoring is done at the initial belief, which removes any dependence on
    where a trajectory happened to wander.
    """
    from otto.classes.sourcetracking import SourceTracking as ST

    rows = []
    for ndim, ngrid in configs:
        np.random.seed(seed)
        env = ST(Ndim=ndim, lambda_over_dx=3.0, R_dt=2.0, Ngrid=ngrid, draw_source=True)
        env.restart()
        timers = {"belief": 0.0, "eig": 0.0, "pent": 0.0, "n": 0}
        for _ in range(n_rep):
            _both_criteria(env, timers)
        n = max(timers["n"], 1)
        rows.append((ndim, env.N, int(env.p_source.size), int(env.Nhits),
                     int(env.Nactions), timers["belief"] / n, timers["eig"] / n,
                     timers["pent"] / n,
                     (timers["belief"] + timers["eig"]) / n,
                     (timers["belief"] + timers["pent"]) / n))
        print("   Ndim={} N={} cells={:>8d} Nhits={}  infotaxis {:.3g} s  "
              "entrotaxis {:.3g} s per candidate".format(
                  ndim, env.N, env.p_source.size, env.Nhits,
                  rows[-1][8], rows[-1][9]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ndim", type=int, default=2)
    ap.add_argument("--lambda-over-dx", type=float, default=3.0)
    ap.add_argument("--r-dt", type=float, default=2.0)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scaling-reps", type=int, default=40,
                    help="criterion evaluations per configuration in the scaling sweep")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    meta = ("# generated by tools/otto_criteria.py using the OTTO package\n"
            "# Ndim={} lambda_over_dx={} R_dt={} episodes={} max_steps={} seed={}\n"
            .format(a.ndim, a.lambda_over_dx, a.r_dt, a.episodes, a.max_steps, a.seed))

    all_cost, all_dec, all_ep = [], [], []
    for follow, name in (("eig", "infotaxis"), ("pent", "entrotaxis")):
        print("running {} ({} episodes)".format(name, a.episodes))
        timers, dec, ep, n_dec = run_episodes(
            a.ndim, a.lambda_over_dx, a.r_dt, a.episodes, a.max_steps, a.seed, follow)
        n = max(timers["n"], 1)
        own = timers["eig"] if follow == "eig" else timers["pent"]
        total = timers["belief"] + own
        all_cost.append((
            name, follow, n_dec, timers["n"],
            timers["belief"] / n, timers["eig"] / n, timers["pent"] / n,
            total / n, total / max(n_dec, 1)))
        all_dec.extend(dec)
        all_ep.extend(ep)
        print("   {:.4g} s per scored candidate, {:.4g} s per decision, "
              "{} decisions".format(total / n, total / max(n_dec, 1), n_dec))

    p = os.path.join(a.out, "otto_cost.csv")
    with open(p, "w") as fh:
        fh.write(meta)
        fh.write("# seconds are per scored candidate unless the column says per_decision\n")
        fh.write("policy,criterion,n_decisions,n_candidates,belief_s,eig_s,pent_s,"
                 "total_s,per_decision_s\n")
        for r in all_cost:
            fh.write(",".join(str(v) if isinstance(v, str) else "{:.10g}".format(v)
                              for v in r) + "\n")
    print("wrote", p)

    p = os.path.join(a.out, "otto_agreement.csv")
    with open(p, "w") as fh:
        fh.write(meta)
        fh.write("acting,episode,step,n_admissible,a_eig,a_pent,same,"
                 "eig_at_eig,eig_at_pent,eig_regret,"
                 "pent_at_pent,pent_at_eig,pent_regret,belief_entropy,n_actions\n")
        for r in all_dec:
            fh.write(",".join(str(v) if isinstance(v, str) else "{:.10g}".format(v)
                              for v in r) + "\n")
    print("wrote", p)

    print("scaling sweep over the size of the belief")
    configs = [(1, 201), (1, 501), (2, 21), (2, 53), (2, 101), (2, 151), (3, 21), (3, 41)]
    scal = scaling_sweep(configs, a.scaling_reps, a.seed)
    p = os.path.join(a.out, "otto_scaling.csv")
    with open(p, "w") as fh:
        fh.write(meta)
        fh.write("# per-candidate seconds against belief size; scored at the initial belief\n")
        fh.write("ndim,n_per_dim,cells,n_hits,n_actions,belief_s,eig_s,pent_s,"
                 "infotaxis_s,entrotaxis_s\n")
        for r in scal:
            fh.write(",".join("{:.10g}".format(v) for v in r) + "\n")
    print("wrote", p)

    p = os.path.join(a.out, "otto_episodes.csv")
    with open(p, "w") as fh:
        fh.write(meta)
        fh.write("# source localisation, not the paper's plume study: not a sensing"
                 " comparison\n")
        fh.write("acting,episode,steps,found,final_entropy\n")
        for r in all_ep:
            fh.write(",".join(str(v) if isinstance(v, str) else "{:.10g}".format(v)
                              for v in r) + "\n")
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
