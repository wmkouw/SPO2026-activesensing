"""Shared driver for the four active-sensing experiments.

Each experiment answers the same two questions for one member of the class, so the
protocol lives here and the per-experiment scripts only supply the family and the
environment.

Question 1 (cost of accuracy). Across a grid of designs, how closely does the
model-agnostic nested-MC estimator match the exact acquisition, and what does it cost
to get there? The exact value is the reference, so this measures the *price of not
having a closed form* rather than the accuracy of the closed form.

Question 2 (decisions). In a greedy sequential design loop under a fixed budget, do
the policies pick the same designs, and how well is the parameter recovered? Here
maximum-entropy sampling is the substantive competitor: it costs the same as the exact
EIG but optimises a different criterion, so any gap is attributable to the criterion
rather than to the estimator.
"""

import os
import time

import numpy as np

__all__ = ["accuracy_cost_study", "sequential_study", "save_csv", "save_environments",
           "results_dir", "figures_dir", "data_dir", "POLICIES", "N_ENVS",
           "REFERENCE", "final_scores", "paired_summary", "report_paired"]

#: Environments per study. Five, used in an earlier version, is too few: a paired
#: difference of a few hundredths of a nat cannot be resolved once the comparisons are
#: corrected for multiplicity. The count is fixed here from a power calculation rather
#: than raised until something turns significant. The smallest difference the paper
#: needs to establish is maximum-entropy sampling against expected information gain,
#: whose paired standard deviation measured 0.0625 nats for an effect of 0.046; eighty
#: per cent power at the worst-case Holm threshold over ten comparisons, 0.005, then
#: needs twenty-five environments, and fifteen at a nominal 0.05.
N_ENVS = 30

#: The policy every other policy is compared against. Fixed in advance and identical in
#: every study: it is the criterion the paper is about, and choosing the reference after
#: seeing which policy came out best would bias every interval computed against it.
REFERENCE = "exact-eig"


def _here(script_file):
    return os.path.dirname(os.path.abspath(script_file))


def results_dir(script_file):
    d = os.path.join(_here(script_file), "results")
    os.makedirs(d, exist_ok=True)
    return d


def data_dir(script_file):
    """Where the input/output traces of a run are stored."""
    d = os.path.join(_here(script_file), "data")
    os.makedirs(d, exist_ok=True)
    return d


def figures_dir(script_file):
    d = os.path.join(_here(script_file), "figures")
    os.makedirs(d, exist_ok=True)
    return d


def save_csv(path, header, rows):
    """Plain CSV. Strings are written bare: quoting them would make numpy read the
    quotes back as part of the value, silently breaking every downstream filter.

    Because nothing is quoted, a string containing a comma would add a field and shift
    every column after it, which a reader discovers only as a column-count error at best
    and as silently transposed data at worst. Such a value is refused here rather than
    written, since the alternative is a file that looks fine until something depends on it.
    """
    for r in rows:
        for v in r:
            if isinstance(v, str) and "," in v:
                raise ValueError(
                    "refusing to write {!r} to {}: an unquoted comma would shift every "
                    "later column. Sanitise the label before saving.".format(v, path))
    with open(path, "w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(v if isinstance(v, str) else "{:.10g}".format(v)
                              for v in r) + "\n")
    print("  wrote {}".format(path))


# ---------------------------------------------------------------- question 1 ---

def accuracy_cost_study(family, prior, mc_sizes=(50, 100, 200, 500, 1000, 2000),
                        n_repeats=5, seed=0, time_reps=20):
    """Exact acquisition vs nested MC across the design grid.

    Returns ``(exact_rows, mc_rows)``.
    ``exact_rows``: design, eig, predictive entropy, aleatoric entropy, seconds.
    ``mc_rows``:    design, n, repeat, eig_mc, abs error, seconds.
    """
    from baselines.nested_mc import eig_nested_mc

    designs = family.designs()
    exact_rows = []
    for u in designs:
        t0 = time.perf_counter()
        for _ in range(time_reps):
            e = family.eig(prior, u)
        dt = (time.perf_counter() - t0) / time_reps
        h = family.predictive_entropy(prior, u)
        a = family.aleatoric_entropy(prior, u)
        exact_rows.append((float(u), e, h, a, dt))

    mc_rows = []
    for u in designs:
        e_ref = family.eig(prior, u)
        for n in mc_sizes:
            for r in range(n_repeats):
                rng = np.random.default_rng(seed + 1000 * r + n)
                t0 = time.perf_counter()
                e_mc = eig_nested_mc(family, prior, u, n_outer=n, n_inner=n, rng=rng)
                dt = time.perf_counter() - t0
                mc_rows.append((float(u), n, r, e_mc, abs(e_mc - e_ref), dt))
    return exact_rows, mc_rows


# ---------------------------------------------------------------- question 2 ---

def _pick(family, priors, designs, score, budget_used, budget):
    """Greedy argmax of ``score`` over (channel, design) pairs within budget."""
    best, best_val = None, -np.inf
    for k, prior in enumerate(priors):
        for u in designs:
            if budget_used + float(u) > budget + 1e-12:
                continue
            v = score(family, prior, u)
            if v > best_val:
                best_val, best = v, (k, u)
    return best


def _score_exact_eig(family, prior, u):
    return family.eig(prior, u)


def _score_maxent(family, prior, u):
    return family.predictive_entropy(prior, u)


def _score_variance(family, prior, u):
    alea, epi = family.variance_decomposition(prior, u)
    return alea + epi


def _make_score_mc(n, rng):
    from baselines.nested_mc import eig_nested_mc

    def score(family, prior, u):
        return eig_nested_mc(family, prior, u, n_outer=n, n_inner=n, rng=rng)
    return score


#: Every acquisition criterion the survey names that is comparable on an estimation
#: task. Expected improvement and UCB are excluded on purpose; see baselines/criteria.
POLICIES = ("exact-eig", "maxent", "predictive-variance", "epistemic-only",
            "d-optimality", "d-optimality-stabilised", "epig", "nested-mc-eig",
            "thompson", "random")


def _score_epistemic(family, prior, u):
    from baselines.criteria import epistemic
    return epistemic(family, prior, u)


def _score_dopt(family, prior, u):
    from baselines.criteria import dopt
    return dopt(family, prior, u)


def _score_dopt_stabilised(family, prior, u):
    from baselines.criteria import dopt_stabilised
    return dopt_stabilised(family, prior, u)


def _score_epig(family, prior, u):
    from baselines.criteria import epig
    return epig(family, prior, u)


def _score_eig_per_cost(family, prior, u):
    """Expected information gain per unit measurement cost.

    Where designs cost the same this is exact EIG rescaled and induces the identical
    ranking. Where they do not, the un-normalised rule buys the most informative design
    rather than the most informative design per unit spent, which is a different and
    generally worse policy under a fixed budget.
    """
    return family.eig(prior, u) / max(family.cost(u), 1e-12)


def _score_maxent_per_cost(family, prior, u):
    return family.predictive_entropy(prior, u) / max(family.cost(u), 1e-12)


def _make_holdout(family, channels, designs, rng, n_eval):
    """Fresh observations at every design of every channel, from the true parameter.

    This is the evaluation set. It is generated from the same data-generating process
    the policies are measuring, but independently of what they measured, so it plays
    the role of held-out data.
    """
    out = []
    for k, (_, truth) in enumerate(channels):
        for u in designs:
            ys = [np.ravel(np.asarray(family.sample_y(truth, u, rng), dtype=float))
                  for _ in range(n_eval)]
            out.append((k, u, ys))
    return out


def _score_holdout(family, priors, holdout):
    """Held-out negative log predictive density and predictive RMSE.

    The log score is a strictly proper scoring rule and needs no ground-truth
    parameter, only future observations, so it is measurable in an application and
    not merely in a simulation. It is also not the objective any of the compared
    criteria optimises, which is what makes it a fair external yardstick.
    """
    nlpd, sq, n_obs, n_sq = 0.0, 0.0, 0, 0
    for k, u, ys in holdout:
        mu = family.predictive_mean(priors[k], u)
        for y in ys:
            nlpd -= family.predictive_logpdf(priors[k], u, y)
            n_obs += 1
            d = np.ravel(np.asarray(mu, dtype=float)) - np.ravel(y)[:np.size(mu)]
            sq += float(np.sum(d * d))
            n_sq += d.size
    return nlpd / max(n_obs, 1), float(np.sqrt(sq / max(n_sq, 1)))


def sequential_study(family, seed=0, n_rounds=25, mc_size=200, n_envs=N_ENVS,
                     trace_path=None, n_eval=20, budget=None, policies=None):
    """Greedy sequential design over several environments, several policies.

    Every policy sees the same environments and the same observation noise stream,
    so differences are attributable to the decisions and not to luck. Each round
    costs one measurement, which puts every policy on an equal footing and isolates
    decision quality from budget accounting.

    Returns rows: policy, env, round, channel, design, nlpd, pred_rmse, param_error,
    total_info, seconds. The first two are held-out predictive scores and are the
    metrics to report; ``param_error`` requires the true parameter and so exists only
    in simulation, and ``total_info`` is the objective the information criteria
    maximise, so ranking them by it would be circular.
    """
    from baselines.criteria import thompson_pick

    designs = family.designs()
    rows, traces = [], []
    for env in range(n_envs):
        channels = family.channels(np.random.default_rng(seed + env))
        # One held-out set per environment, drawn once and shared by every policy, so
        # the predictive score is comparable across policies and independent of the
        # measurements any of them happened to take.
        holdout = _make_holdout(family, channels, designs,
                               np.random.default_rng(seed + 5000 + env), n_eval)
        scorers = {
            "exact-eig": _score_exact_eig,
            "maxent": _score_maxent,
            "predictive-variance": _score_variance,
            "epistemic-only": _score_epistemic,
            "d-optimality": _score_dopt,
            "d-optimality-stabilised": _score_dopt_stabilised,
            "epig": _score_epig,
            "nested-mc-eig": _make_score_mc(mc_size,
                                            np.random.default_rng(seed + 7 + env)),
            "eig-per-cost": _score_eig_per_cost,
            "maxent-per-cost": _score_maxent_per_cost,
            "thompson": "thompson",
            "random": None,
        }
        for name in (POLICIES if policies is None else policies):
            score = scorers[name]
            rng = np.random.default_rng(seed + 991 + env)   # shared noise stream
            priors = [dict(p) for p, _ in channels]
            elapsed, spent = 0.0, 0.0
            for t in range(n_rounds):
                if budget is not None and spent >= budget:
                    break
                t0 = time.perf_counter()
                if score is None:
                    k = int(rng.integers(len(priors)))
                    u = designs[int(rng.integers(len(designs)))]
                elif score == "thompson":
                    k, u = thompson_pick(family, priors, designs, rng)
                else:
                    k, u = _pick(family, priors, designs, score, 0.0, np.inf)
                elapsed += time.perf_counter() - t0

                # Pass the observation through whole. Collapsing it to a scalar here
                # silently corrupted the multi-output families, whose posteriors then
                # replicated that scalar across every component.
                if budget is not None:
                    c = family.cost(u)
                    if spent + c > budget + 1e-12:
                        break
                    spent += c
                else:
                    spent += 1.0

                y = np.ravel(np.asarray(
                    family.sample_y(channels[k][1], u, rng), dtype=float))
                priors[k] = family.posterior(priors[k], y, u)

                nlpd, prmse = _score_holdout(family, priors, holdout)
                err = float(np.sqrt(np.mean([
                    family.param_error(priors[i], channels[i][1]) ** 2
                    for i in range(len(priors))])))
                info = float(sum(family.realised_info(channels[i][0], priors[i])
                                 for i in range(len(priors))))
                rows.append((name, env, t + 1, k, float(u), spent, nlpd, prmse, err,
                             info, elapsed))
                traces.append((name, env, t + 1, k, float(u),
                               ";".join("{:.10g}".format(v) for v in y)))

    if trace_path is not None:
        save_csv(trace_path, ["policy", "env", "round", "channel", "design",
                              "observation"], traces)
    return rows


# ------------------------------------------------------------------ reporting ---

def final_scores(rows, column=6):
    """Terminal score per policy per environment, keyed ``policy -> env -> value``.

    The terminal round differs between policies once designs have unequal cost, since
    a policy buying expensive designs exhausts the budget in fewer rounds. The last
    row for a policy in an environment is its score at full spend, which is the
    comparable point.
    """
    out = {}
    for r in rows:
        out.setdefault(r[0], {})[r[1]] = float(r[column])
    return out


def paired_summary(scores, reference, alpha=0.05):
    """Paired differences against a reference policy, Holm-corrected across policies.

    Every policy sees the same environments, so the environment-wise difference is
    paired and its across-environment scatter is the relevant uncertainty; an unpaired
    interval would be dominated by how hard the environments happen to be. Comparing
    many policies to one reference is a multiple-comparison problem, so the p-values
    carry a Holm correction, which controls the family-wise error rate without assuming
    the comparisons are independent (they are not: they share the reference).

    Returns rows: policy, n, mean difference, half-width of the 95% interval,
    raw p, Holm-adjusted p, significant. A positive difference means the policy scores
    higher than the reference, which for a loss means it is worse.
    """
    from scipy import stats

    envs = sorted(set(scores[reference]))
    raw = []
    for name, per_env in scores.items():
        if name == reference:
            continue
        common = [e for e in envs if e in per_env]
        d = np.array([per_env[e] - scores[reference][e] for e in common])
        n = d.size
        if n < 2 or np.allclose(d, 0.0):
            raw.append((name, n, float(np.mean(d)) if n else 0.0, 0.0, 1.0))
            continue
        sem = float(np.std(d, ddof=1) / np.sqrt(n))
        half = float(stats.t.ppf(1 - alpha / 2, n - 1)) * sem
        p = float(stats.ttest_1samp(d, 0.0).pvalue)
        raw.append((name, n, float(np.mean(d)), half, p))

    # Holm: sort ascending by p, multiply the k-th by (m - k), enforce monotonicity.
    order = sorted(range(len(raw)), key=lambda i: raw[i][4])
    m = len(raw)
    running, adj = 0.0, [1.0] * m
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * raw[i][4]))
        adj[i] = running
    return [(r[0], r[1], r[2], r[3], r[4], adj[i], adj[i] < alpha)
            for i, r in enumerate(raw)]


def report_paired(seq, path, reference=REFERENCE, order=None):
    """Print and save the terminal held-out scores and the paired comparison.

    Shared by every study so the reported statistics are computed one way. Returns the
    ``paired_summary`` rows.
    """
    nlpd = final_scores(seq, column=6)
    rmse, rounds, secs = (final_scores(seq, c) for c in (7, 2, 10))
    n_envs = len(set(r[1] for r in seq))
    print("\n    terminal held-out score, mean over {} environments".format(n_envs))
    print("    {:<22} {:>9} {:>10} {:>8} {:>10}".format(
        "policy", "NLPD", "pred RMSE", "rounds", "decide s"))
    names = order if order is not None else sorted(
        nlpd, key=lambda q: np.mean(list(nlpd[q].values())))
    for p in names:
        if p not in nlpd:
            continue
        print("    {:<22} {:9.4f} {:10.4f} {:8.1f} {:10.4g}".format(
            p, float(np.mean(list(nlpd[p].values()))),
            float(np.mean(list(rmse[p].values()))),
            float(np.mean(list(rounds[p].values()))),
            float(np.mean(list(secs[p].values())))))

    rows = paired_summary(nlpd, reference)
    print("\n    paired difference in NLPD against {}, Holm-corrected".format(reference))
    print("    positive means worse than the reference")
    print("    {:<22} {:>9} {:>9} {:>10} {:>10} {:>5}".format(
        "policy", "mean", "half-w", "p", "p (Holm)", "sig"))
    for name, n, mean, half, p, padj, sig in sorted(rows, key=lambda r: r[2]):
        print("    {:<22} {:+9.4f} {:9.4f} {:10.3g} {:10.3g} {:>5}".format(
            name, mean, half, p, padj, "yes" if sig else ""))
    save_csv(path, ["policy", "n_env", "mean_diff", "half_width", "p_raw", "p_holm",
                    "significant"],
             [(r[0], r[1], r[2], r[3], r[4], r[5], 1.0 if r[6] else 0.0) for r in rows])
    return rows


def _summarise(vv):
    """One real number summarising a hyperparameter, for the audit record.

    A scalar is written as itself, a matrix or vector as a single magnitude. Complex
    entries are reduced by modulus rather than cast, because casting a complex array to
    float raises and casting only the real part would silently discard the phase that the
    complex members carry.
    """
    arr = np.atleast_1d(np.asarray(vv)).ravel()
    if np.iscomplexobj(arr):
        return float(np.abs(arr[0])) if arr.size == 1 else float(
            np.sqrt(np.mean(np.abs(arr) ** 2)))
    arr = arr.astype(float)
    return float(arr[0]) if arr.size == 1 else float(np.sqrt(np.mean(arr ** 2)))


def save_environments(family, path, seed=0, n_envs=N_ENVS):
    """Record the simulated environments so a run can be audited or replayed.

    One row per channel per environment: the prior hyperparameters and the true
    parameter that generated the observations. Matrix-valued and complex hyperparameters
    are reduced to one magnitude each; the record identifies an environment, it does not
    reconstruct it, which the fixed seeds already do.
    """
    rows, keys = [], None
    for env in range(n_envs):
        for k, (prior, truth) in enumerate(family.channels(
                np.random.default_rng(seed + env))):
            flat = {}
            for kk, vv in prior.items():
                arr = np.atleast_1d(np.asarray(vv)).ravel()
                if arr.size == 1:
                    flat["prior_" + kk] = _summarise(vv)
                elif np.ndim(vv) == 2:
                    flat["prior_" + kk + "_trace"] = float(
                        np.real(np.sum(np.diag(np.atleast_2d(vv)))))
                else:
                    flat["prior_" + kk + "_trace"] = _summarise(arr[0])
            for kk, vv in truth.items():
                flat["true_" + kk] = _summarise(vv)
            if keys is None:
                keys = sorted(flat)
            rows.append([env, k] + [flat[q] for q in keys])
    save_csv(path, ["env", "channel"] + keys, rows)
