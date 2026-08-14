"""Common interface for members of the controllable-predictive-variance class.

Each family in this package is a conjugacy-preserving design map (Definition 1 of
the paper). A *channel* is one independent copy of the parameter with its own prior;
a *design* is a pair ``(channel index, design value)``. That is enough structure to
express every experiment in the paper uniformly: choosing where to point, how long
to dwell, and how much of a budget to spend are all choices of a design value on
some channel.

Every family must supply, for a single channel prior and design value:

    eig                  exact expected information gain  (the proposed method)
    predictive_entropy   H[y|u]                           (maximum entropy sampling)
    aleatoric_entropy    A(u) = E_theta H[y|theta,u]
    variance_decomposition   (aleatoric, epistemic) predictive variance

and, for the Monte-Carlo baselines to be able to treat it as a black box:

    sample_theta, sample_y, log_lik, posterior, theta_mean
"""

import numpy as np
from scipy.special import digamma, gammaln

__all__ = ["Family", "kl_gamma", "kl_beta", "self_check"]


def kl_gamma(a1, b1, a0, b0):
    """KL( Gamma(a1, rate b1) || Gamma(a0, rate b0) ), elementwise."""
    return ((a1 - a0) * digamma(a1) - gammaln(a1) + gammaln(a0)
            + a0 * (np.log(b1) - np.log(b0)) + a1 * (b0 - b1) / b1)


def kl_beta(a1, b1, a0, b0):
    """KL( Beta(a1,b1) || Beta(a0,b0) ), elementwise."""
    lb = (gammaln(a0) + gammaln(b0) - gammaln(a0 + b0)
          - gammaln(a1) - gammaln(b1) + gammaln(a1 + b1))
    return (lb + (a1 - a0) * digamma(a1) + (b1 - b0) * digamma(b1)
            - (a1 - a0 + b1 - b0) * digamma(a1 + b1))


class Family(object):
    """Base class. Subclasses set the metadata and implement the methods below."""

    name = "family"
    label = "family"
    design_label = "design"
    #: what the design physically is, for figure captions
    design_units = ""

    # -- required interface -------------------------------------------------

    def designs(self):
        """Grid of admissible design values."""
        raise NotImplementedError

    def channels(self, rng):
        """List of ``(prior, theta_true)`` pairs defining a simulation environment."""
        raise NotImplementedError

    def eig(self, prior, u):
        raise NotImplementedError

    def predictive_entropy(self, prior, u):
        raise NotImplementedError

    def aleatoric_entropy(self, prior, u):
        raise NotImplementedError

    def variance_decomposition(self, prior, u):
        raise NotImplementedError

    def sample_theta(self, prior, n, rng):
        raise NotImplementedError

    def sample_y(self, theta, u, rng):
        raise NotImplementedError

    def log_lik(self, y, theta, u):
        """``log p(y | theta, u)``, broadcasting over a theta sample."""
        raise NotImplementedError

    def posterior(self, prior, y, u):
        raise NotImplementedError

    def theta_mean(self, prior):
        """Posterior mean of the quantity whose recovery is scored."""
        raise NotImplementedError

    def param_error(self, prior, theta_true):
        """Scalar recovery error of ``theta_true`` under ``prior``. Lower is better."""
        raise NotImplementedError

    def realised_info(self, prior0, prior_t):
        """KL from the initial prior to the current posterior: information acquired."""
        raise NotImplementedError

    # -- provided ----------------------------------------------------------

    def eig_via_decomposition(self, prior, u):
        """``H - A``. Independent route, used only as a correctness cross-check."""
        return self.predictive_entropy(prior, u) - self.aleatoric_entropy(prior, u)

    def cost(self, u):
        """Measurement cost of one design. Unity unless a member overrides it.

        A member whose design sets how much data a single measurement returns must
        override this, or a budget counted in rounds would silently hand more data to
        whichever criterion prefers the larger design.
        """
        return 1.0

    def fisher_dopt_stabilised(self, prior, u):
        """D-optimality computed in the coordinate where the variance function is flat.

        Local D-optimality is not invariant under reparameterisation: the Fisher
        information transforms by the square of the Jacobian, so the value that gets
        plugged in at the prior mean carries the coordinate's variance function with it.
        In a family whose variance function is constant the choice does not arise, which
        is exactly the Mechanism~I case; elsewhere it does, and the default here is the
        variance-stabilising coordinate, in which the information about the parameter no
        longer depends on the parameter and the criterion weights channels only by how
        much has already been learned about them.

        The base implementation returns the ordinary value, which is correct for any
        member whose variance function is already constant. Members with a non-constant
        variance function override it.
        """
        return self.fisher_dopt(prior, u)

    def cost_label(self):
        return "{} ({})".format(self.design_label, self.design_units)


def entropy_check(family, rng=None, n_mc=40000, designs=None, tol_sigma=4.0,
                  verbose=True):
    """Validate the two entropies directly, with unbiased estimators.

    The nested-Monte-Carlo comparison in :func:`self_check` is a biased reference: its
    inner estimator needs on the order of ``exp(EIG)`` samples before it enters the
    ``1/M`` regime \\citep{rainforth2018nesting}, so at a design carrying six nats it is
    useless at any affordable sample size. This check has no such problem because nothing
    is nested:

        ``A(u)``, by averaging the exact conditional entropy over prior draws of the
        noise parameter, which is an average of a closed form and so unbiased;

        ``H[y|u] = -E[ln p(y|u)]``, by drawing ``y`` from the model through the family's
        own sampler and averaging the closed-form predictive log density.

    The second is the sharper of the two. It fails if the entropy expression is wrong, if
    the predictive density is wrong, or if the sampler and the density disagree, and it is
    accurate at high information content where nested Monte Carlo is not. Combined with a
    numerical check that the density integrates to one, it pins down the closed forms
    without reference to any nested estimator.

    Returns ``(ok, rows)`` with rows ``(u, A_exact, A_mc, A_sem, H_exact, H_mc, H_sem)``.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    prior, _ = family.channels(rng)[0]
    if designs is None:
        designs = family.designs()

    # One parameter sample, shared by every design. The prior does not depend on the
    # design, so drawing per design would only add cost and noise; sharing it is the
    # common-random-numbers choice and makes the comparison across designs paired.
    theta = family.sample_theta(prior, n_mc, rng)

    rows, bad = [], 0
    for u in designs:
        # A(u): average the exact conditional entropy over the sampled noise parameter.
        a_mc, a_sem = _mc_aleatoric(family, theta, prior, u, n_mc)
        # H[y|u]: average the closed-form predictive log density at model draws.
        ys = np.atleast_2d(family.sample_y(theta, u, rng))
        step = max(1, ys.shape[0] // 4000)
        lp = np.array([family.predictive_logpdf(prior, u, ys[i])
                       for i in range(0, ys.shape[0], step)])
        h_mc = -float(np.mean(lp))
        h_sem = float(np.std(lp, ddof=1) / np.sqrt(lp.size))
        a_ex = family.aleatoric_entropy(prior, u)
        h_ex = family.predictive_entropy(prior, u)
        rows.append((u, a_ex, a_mc, a_sem, h_ex, h_mc, h_sem))
        if a_sem > 0 and abs(a_ex - a_mc) > tol_sigma * a_sem:
            bad += 1
        if abs(h_ex - h_mc) > tol_sigma * h_sem:
            bad += 1

    ok = bad == 0
    if verbose:
        print("  direct entropy check, {} draws per design, {} sigma".format(
            n_mc, tol_sigma))
        print("  {:>11} {:>10} {:>10} {:>7} {:>10} {:>10} {:>7}".format(
            family.design_label, "A exact", "A mc", "z", "H exact", "H mc", "z"))
        for u, a_ex, a_mc, a_sem, h_ex, h_mc, h_sem in rows:
            za = (a_ex - a_mc) / a_sem if a_sem > 0 else 0.0
            zh = (h_ex - h_mc) / h_sem if h_sem > 0 else 0.0
            print("  {:11.4g} {:10.5f} {:10.5f} {:+7.2f} {:10.5f} {:10.5f} {:+7.2f}"
                  .format(u, a_ex, a_mc, za, h_ex, h_mc, zh))
        print("  ->  {} ({} of {} comparisons outside {} sigma)".format(
            "PASS" if ok else "FAIL", bad, 2 * len(rows), tol_sigma))
    return ok, rows


def _mc_aleatoric(family, theta, prior, u, n_mc):
    """Monte-Carlo ``A(u)`` from the family's own conditional entropy, if it exposes one.

    Falls back to the closed form when a family does not, in which case the column is
    uninformative and reports a zero standard error rather than a false agreement.
    """
    fn = getattr(family, "conditional_entropy", None)
    if fn is None:
        return family.aleatoric_entropy(prior, u), 0.0
    vals = np.asarray([float(v) for v in fn(theta, u)], dtype=float)
    return float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(vals.size))


def self_check(family, rng=None, n_mc=800, n_rep=4, nmc_bias_allow=0.0,
               max_eig_for_nmc=None, verbose=True):
    """Verify a family's exact EIG against ``H - A`` and against nested Monte Carlo.

    The ``H - A`` route must agree to machine precision, since it is an algebraic
    identity.

    The nested-MC route needs more care. That estimator carries an upward bias of
    order ``1/M`` whose constant grows with the observation dimension
    \\citep{rainforth2018nesting}, so no fixed tolerance works across the class: one
    loose enough for a matrix-variate family at ``d = 3`` would wave through a broken
    univariate one. Instead the estimator is run at ``M`` and ``4M`` and the bias is
    removed by Richardson extrapolation, ``bias(M) = (4/3) (E[M] - E[4M])``, before
    the residual is compared against ``4 * SEM``. This tests that nested MC
    *converges to our number*, which is the claim that matters, rather than that it
    happens to land nearby.

    ``nmc_bias_allow`` widens the tolerance for families where nested MC has not
    reached its asymptotic ``1/M`` regime at the sample size used, so that Richardson
    extrapolation cannot remove the bias. That happens for multi-output observations,
    where the likelihood-ratio variance grows with the dimension. Setting it is only
    legitimate when the closed forms have been validated another way; for the
    matrix-variate family they are checked directly against their own densities (see
    that module's docstring for the numbers).

    Returns ``(ok, rows)``. This is the gate: an experiment whose family fails here
    is not worth running.
    """
    from baselines.nested_mc import eig_nested_mc

    if rng is None:
        rng = np.random.default_rng(0)
    rows, skipped = [], []
    prior, _ = family.channels(rng)[0]
    designs = family.designs()
    for u in designs:
        e_exact = family.eig(prior, u)
        e_decomp = family.eig_via_decomposition(prior, u)

        # The inner estimator needs of order exp(EIG) samples before its bias enters the
        # 1/M regime, so above that the reference is not merely noisy but wrong in a known
        # direction, and Richardson extrapolation cannot remove it. Such designs are
        # excluded from the aggregate and listed, never silently dropped. The identity and
        # the direct entropy check of entropy_check still cover them.
        if max_eig_for_nmc is not None and e_exact > max_eig_for_nmc:
            skipped.append((u, e_exact))
            rows.append((u, e_exact, e_decomp, np.nan, np.nan, np.nan,
                         abs(e_exact - e_decomp), np.nan, 0.0))
            continue

        lo = [eig_nested_mc(family, prior, u, n_mc, n_mc, rng) for _ in range(n_rep)]
        hi = [eig_nested_mc(family, prior, u, 4 * n_mc, 4 * n_mc, rng)
              for _ in range(n_rep)]
        m_lo, m_hi = float(np.mean(lo)), float(np.mean(hi))
        s_lo = float(np.std(lo, ddof=1) / np.sqrt(n_rep))
        s_hi = float(np.std(hi, ddof=1) / np.sqrt(n_rep))
        # corrected = (4/3) m_hi - (1/3) m_lo, so both variances propagate
        corrected = (4.0 * m_hi - m_lo) / 3.0
        sem = float(np.sqrt((16.0 * s_hi ** 2 + s_lo ** 2) / 9.0))
        z = (e_exact - corrected) / max(sem + nmc_bias_allow / 4.0, 1e-15)
        rows.append((u, e_exact, e_decomp, m_hi, corrected, sem,
                     abs(e_exact - e_decomp), abs(e_exact - corrected), z))

    # The identity must hold exactly; the Monte-Carlo comparison is judged in
    # aggregate, since a per-design 4-sigma test over a large grid fails on multiple
    # comparisons alone. Pooled: the mean z-score must be consistent with zero. Plus
    # a per-design 6-sigma outlier guard to catch a design-localised error.
    ident_ok = max(r[6] for r in rows) <= 1e-8
    nonneg_ok = min(r[1] for r in rows) >= -1e-12
    zs = np.array([r[8] for r in rows if np.isfinite(r[5])])
    if zs.size == 0:
        raise ValueError(
            "every design was excluded from the nested-Monte-Carlo comparison, so it "
            "tests nothing. Raise max_eig_for_nmc or widen the design grid.")
    pooled_z = float(np.mean(zs) * np.sqrt(zs.size))
    pooled_ok = abs(pooled_z) <= 4.0
    outlier_ok = float(np.max(np.abs(zs))) <= 6.0
    ok = ident_ok and nonneg_ok and pooled_ok and outlier_ok

    if verbose:
        print("  {:>11} {:>11} {:>11} {:>11} {:>9} {:>9} {:>7}".format(
            family.design_label, "eig exact", "nested MC", "bias-corr.", "sem",
            "residual", "z"))
        for u, e, d, m, c, sem, dd, dr, z in rows:
            if not np.isfinite(m):
                print("  {:11.4g} {:11.6f} {:>11} {:>11} {:>9} {:>9} {:>7}".format(
                    u, e, "skipped", "-", "-", "-", "-"))
                continue
            print("  {:11.6g} {:11.6f} {:11.6f} {:11.6f} {:9.2e} {:9.2e} {:+7.2f}"
                  .format(u, e, m, c, sem, dr, z))
        if skipped:
            print("  {} of {} designs excluded from the MC aggregate, EIG above {:.2f} "
                  "nats where exp(EIG) exceeds the inner sample budget".format(
                      len(skipped), len(rows), max_eig_for_nmc))
        print("  identity max|eig-(H-A)| = {:.2e} [{}]".format(
            max(r[6] for r in rows), "ok" if ident_ok else "FAIL"))
        print("  pooled z = {:+.2f} (|z|<=4) [{}]   max |z| = {:.2f} (<=6) [{}]"
              .format(pooled_z, "ok" if pooled_ok else "FAIL",
                      float(np.max(np.abs(zs))), "ok" if outlier_ok else "FAIL"))
        print("  ->  {}".format("PASS" if ok else "FAIL"))
    return ok, rows
