"""Bounded discrete data: binomial likelihood with a beta prior.

Mechanism II with the design setting the number of trials ``n(u)``, so the predictive
is beta-binomial and the aleatoric term is design-dependent. Every quantity reduces
to a finite sum of ``n+1`` terms, which makes this the cheapest member of the class:
no truncation decision is needed at all.

The expected conditional entropy uses the tower property to avoid a double sum,

    A(u) = -E_{y~BetaBin}[ln C(n,y)] - n E[theta ln theta] - n E[(1-theta) ln(1-theta)],

with the two beta expectations available in closed form.
"""

import numpy as np
from scipy.special import betaln, digamma, gammaln

from .base import Family, kl_beta

__all__ = ["BetaBinomial"]


class BetaBinomial(Family):
    name = "beta-binomial"
    label = "binomial / beta"
    design_label = "trials n"
    design_units = "counts"

    def __init__(self, n_values=None, n_channels=6):
        self.n_values = (np.array([1, 2, 4, 8, 16, 32, 64, 128])
                         if n_values is None else np.asarray(n_values, dtype=int))
        self.n_channels = n_channels

    def designs(self):
        return self.n_values

    def channels(self, rng):
        out = []
        for _ in range(self.n_channels):
            # Heterogeneous in prior mass (alpha+beta, i.e. confidence) and in the
            # prior mean, so that trials are not interchangeable across channels.
            conc = float(np.exp(rng.uniform(np.log(1.0), np.log(60.0))))
            mean = float(rng.uniform(0.05, 0.95))
            prior = {"alpha": conc * mean, "beta": conc * (1.0 - mean)}
            out.append((prior, {"p": float(rng.beta(prior["alpha"], prior["beta"]))}))
        return out

    # -- support ------------------------------------------------------------

    def _logpmf(self, y, prior, u):
        n = int(u)
        al, be = prior["alpha"], prior["beta"]
        return (gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
                + betaln(al + y, be + n - y) - betaln(al, be))

    # -- exact quantities ---------------------------------------------------

    def predictive_entropy(self, prior, u):
        n = int(u)
        y = np.arange(n + 1, dtype=float)
        lp = self._logpmf(y, prior, u)
        return -float(np.sum(np.exp(lp) * lp))

    def aleatoric_entropy(self, prior, u):
        n = int(u)
        al, be = prior["alpha"], prior["beta"]
        y = np.arange(n + 1, dtype=float)
        log_binom = gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
        e_log_binom = float(np.sum(np.exp(self._logpmf(y, prior, u)) * log_binom))
        s = al + be
        e_p_logp = (al / s) * (digamma(al + 1.0) - digamma(s + 1.0))
        e_q_logq = (be / s) * (digamma(be + 1.0) - digamma(s + 1.0))
        return float(-e_log_binom - n * e_p_logp - n * e_q_logq)

    def eig(self, prior, u):
        n = int(u)
        al, be = prior["alpha"], prior["beta"]
        y = np.arange(n + 1, dtype=float)
        kl = kl_beta(al + y, be + n - y, al, be)
        return float(np.sum(np.exp(self._logpmf(y, prior, u)) * kl))

    def predictive_mean(self, prior, u):
        return float(int(u) * self.theta_mean(prior))

    def predictive_logpdf(self, prior, u, y):
        """Beta-binomial log mass of the posterior predictive."""
        return float(self._logpmf(np.ravel(np.asarray(y, dtype=float))[0], prior, u))

    def variance_decomposition(self, prior, u):
        n = int(u)
        al, be = prior["alpha"], prior["beta"]
        s = al + be
        m = al / s
        var_p = al * be / (s * s * (s + 1.0))
        e_p2 = var_p + m * m
        return n * (m - e_p2), n * n * var_p

    # -- black-box interface ------------------------------------------------

    def sample_theta(self, prior, n, rng):
        return {"p": rng.beta(prior["alpha"], prior["beta"], size=n)}

    def sample_y(self, theta, u, rng):
        return rng.binomial(int(u), theta["p"])

    def log_lik(self, y, theta, u):
        n, p = int(u), theta["p"]
        y = np.atleast_1d(np.asarray(y, dtype=float))
        log_binom = gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
        return (log_binom[:, None] + y[:, None] * np.log(p)[None, :]
                + (n - y)[:, None] * np.log1p(-p)[None, :])

    def posterior(self, prior, y, u):
        return {"alpha": prior["alpha"] + float(y),
                "beta": prior["beta"] + int(u) - float(y)}

    def theta_mean(self, prior):
        return prior["alpha"] / (prior["alpha"] + prior["beta"])

    def param_error(self, prior, theta_true):
        return float(abs(self.theta_mean(prior) - theta_true["p"]))

    def fisher_dopt(self, prior, u):
        """Local D-optimality: ``I(p) = n / (p(1-p))`` at the prior mean."""
        m = self.theta_mean(prior)
        return float(np.log1p(int(u) / (m * (1.0 - m))))

    def fisher_dopt_stabilised(self, prior, u):
        """D-optimality under ``arcsin sqrt(p)``, the variance-stabilising map.

        There ``I = 4n`` with no dependence on ``p``, and the prior precision of the
        transformed parameter under a beta prior is ``4(alpha + beta + 1)``, so the score
        is ``log(1 + n / (alpha + beta + 1))``: the trial count relative to the beta
        prior's total count. The probability-coordinate value instead rewards channels
        whose mean sits near zero or one, where ``1 / (p(1-p))`` is large.
        """
        return float(np.log1p(int(u) / (prior["alpha"] + prior["beta"] + 1.0)))

    def predictive_quadrature(self, prior, u, n=None):
        y = np.arange(int(u) + 1, dtype=float)
        return y, np.exp(self._logpmf(y, prior, u))

    def realised_info(self, prior0, prior_t):
        return float(kl_beta(prior_t["alpha"], prior_t["beta"],
                             prior0["alpha"], prior0["beta"]))
