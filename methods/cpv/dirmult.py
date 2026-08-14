"""Multivariate bounded discrete data: multinomial likelihood, Dirichlet prior.

Mechanism II in ``K`` categories. The design sets the number of trials ``n(u)``, so

    y | p, u  ~  Multinomial(n(u), p),      p ~ Dirichlet(alpha),

and the predictive is Dirichlet-multinomial. The design multiplies the mean vector,
so the aleatoric term is design-dependent and the criteria diverge, exactly as in the
univariate count case.

Everything is a finite sum over the compositions of ``n`` into ``K`` parts, so the
acquisition is exact with no truncation. The cost is the binomial coefficient
``C(n+K-1, K-1)``, which is the honest price of the multivariate case: the closed form
remains exact but stops being cheap as ``K`` and ``n`` grow together. This is the one
member of the class where the analytic route has a genuine scaling limit, and the
experiment records where it bites.
"""

import numpy as np
from scipy.special import gammaln

from .base import Family

__all__ = ["DirichletMultinomial"]


def _compositions(n, k):
    """All non-negative integer vectors of length ``k`` summing to ``n``."""
    if k == 1:
        return np.array([[n]], dtype=np.int64)
    out = []
    for first in range(n + 1):
        rest = _compositions(n - first, k - 1)
        out.append(np.column_stack([np.full(len(rest), first, dtype=np.int64), rest]))
    return np.vstack(out)


def _kl_dirichlet(a1, a0):
    """KL( Dirichlet(a1) || Dirichlet(a0) )."""
    from scipy.special import digamma
    s1, s0 = a1.sum(-1), a0.sum(-1)
    return (gammaln(s1) - np.sum(gammaln(a1), axis=-1)
            - gammaln(s0) + np.sum(gammaln(a0), axis=-1)
            + np.sum((a1 - a0) * (digamma(a1) - digamma(s1)[..., None]), axis=-1))


class DirichletMultinomial(Family):
    name = "dirichlet-multinomial"
    label = "multinomial / Dirichlet"
    design_label = "trials n"
    design_units = "counts"

    def __init__(self, K=3, n_values=None, n_channels=4):
        self.K = K
        self.n_values = (np.array([1, 2, 4, 8, 16, 24, 32])
                         if n_values is None else np.asarray(n_values, dtype=int))
        self.n_channels = n_channels
        self._cache = {}

    def designs(self):
        return self.n_values

    def _comps(self, n):
        if n not in self._cache:
            self._cache[n] = _compositions(int(n), self.K)
        return self._cache[n]

    def channels(self, rng):
        out = []
        for _ in range(self.n_channels):
            conc = float(np.exp(rng.uniform(np.log(0.8), np.log(30.0))))
            w = rng.dirichlet(np.ones(self.K) * 2.0)
            prior = {"alpha": conc * w * self.K}
            out.append((prior, {"p": rng.dirichlet(prior["alpha"])}))
        return out

    # -- exact quantities ---------------------------------------------------

    def _logpmf(self, prior, u):
        n, al = int(u), prior["alpha"]
        y = self._comps(n)
        s = al.sum()
        return (gammaln(n + 1.0) - np.sum(gammaln(y + 1.0), axis=1)
                + gammaln(s) - gammaln(s + n)
                + np.sum(gammaln(al[None, :] + y) - gammaln(al)[None, :], axis=1))

    def predictive_entropy(self, prior, u):
        lp = self._logpmf(prior, u)
        return -float(np.sum(np.exp(lp) * lp))

    def aleatoric_entropy(self, prior, u):
        """``E_p H[Multinomial(n,p)]`` via the tower property on the log-coefficient."""
        from scipy.special import digamma
        n, al = int(u), prior["alpha"]
        y = self._comps(n)
        log_coef = gammaln(n + 1.0) - np.sum(gammaln(y + 1.0), axis=1)
        e_log_coef = float(np.sum(np.exp(self._logpmf(prior, u)) * log_coef))
        s = al.sum()
        # E[p_j log p_j] = (a_j/s) (psi(a_j+1) - psi(s+1))
        e_plogp = float(np.sum((al / s) * (digamma(al + 1.0) - digamma(s + 1.0))))
        return float(-e_log_coef - n * e_plogp)

    def eig(self, prior, u):
        n, al = int(u), prior["alpha"]
        y = self._comps(n)
        kl = _kl_dirichlet(al[None, :] + y, np.broadcast_to(al, y.shape))
        return float(np.sum(np.exp(self._logpmf(prior, u)) * kl))

    def variance_decomposition(self, prior, u):
        """Trace of the aleatoric and epistemic parts of the predictive covariance."""
        n, al = int(u), prior["alpha"]
        s = al.sum()
        m = al / s
        var_p = m * (1.0 - m) / (s + 1.0)
        return float(n * np.sum(m * (1.0 - m))), float(n * n * np.sum(var_p))

    def predictive_mean(self, prior, u):
        return np.asarray(int(u) * self.theta_mean(prior), dtype=float)

    def predictive_logpdf(self, prior, u, y):
        """Dirichlet-multinomial log mass at a single count vector."""
        n, al = int(u), prior["alpha"]
        y = np.ravel(np.asarray(y, dtype=float))[:self.K]
        s = al.sum()
        return float(gammaln(n + 1.0) - np.sum(gammaln(y + 1.0))
                     + gammaln(s) - gammaln(s + n)
                     + np.sum(gammaln(al + y) - gammaln(al)))

    def fisher_dopt(self, prior, u):
        n, al = int(u), prior["alpha"]
        m = al / al.sum()
        return float(np.sum(np.log1p(n / np.maximum(m, 1e-12))))

    def fisher_dopt_stabilised(self, prior, u):
        """D-optimality in the variance-stabilising coordinate for the multinomial.

        The componentwise square-root map removes the dependence on the cell
        probabilities in the same way ``arcsin sqrt(p)`` does for the binomial, leaving
        the trial count against the Dirichlet prior's total concentration. The score is
        ``d log(1 + n / (alpha_0 + 1))``, monotone in the same quantity for every
        channel, so the factor of ``d`` does not affect any ranking within a family.
        """
        n, al = int(u), prior["alpha"]
        return float(al.size * np.log1p(n / (float(al.sum()) + 1.0)))

    def predictive_quadrature(self, prior, u, n=None):
        """Nodes are the compositions themselves; weights are the exact pmf.

        A cap is honoured because criteria that integrate over the predictive and then
        evaluate another predictive entropy per node, such as EPIG, would otherwise
        cost ``O(compositions^2)``. Capping keeps the highest-probability compositions
        and renormalises, which makes those criteria affordable at the price of being
        approximate. The exact acquisitions never use this path.
        """
        y = self._comps(int(u)).astype(float)
        w = np.exp(self._logpmf(prior, u))
        if n is not None and len(y) > n:
            keep = np.argsort(w)[-n:]
            y, w = y[keep], w[keep] / w[keep].sum()
        return y, w

    # -- black-box interface ------------------------------------------------

    def sample_theta(self, prior, n, rng):
        return {"p": rng.dirichlet(prior["alpha"], size=n)}

    def sample_y(self, theta, u, rng):
        p = theta["p"]
        if p.ndim == 1:
            return rng.multinomial(int(u), p)
        return np.stack([rng.multinomial(int(u), pi) for pi in p])

    def log_lik(self, y, theta, u):
        n, p = int(u), theta["p"]
        y = np.atleast_2d(np.asarray(y, dtype=float))
        log_coef = gammaln(n + 1.0) - np.sum(gammaln(y + 1.0), axis=1)
        return log_coef[:, None] + y @ np.log(p).T

    def posterior(self, prior, y, u):
        y = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
        if y.size != self.K:
            raise ValueError(
                "Dirichlet-multinomial posterior needs a {}-vector of counts, got size "
                "{}. Silently padding it fabricates data.".format(self.K, y.size))
        return {"alpha": prior["alpha"] + y}

    def theta_mean(self, prior):
        return prior["alpha"] / prior["alpha"].sum()

    def param_error(self, prior, theta_true):
        d = self.theta_mean(prior) - theta_true["p"]
        return float(np.sqrt(np.mean(d * d)))

    def realised_info(self, prior0, prior_t):
        return float(_kl_dirichlet(prior_t["alpha"], prior0["alpha"]))
