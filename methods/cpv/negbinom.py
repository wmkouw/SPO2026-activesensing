"""Unbounded discrete data: Poisson likelihood with a gamma prior on the rate.

Mechanism II. The design is a multiplicative exposure ``f(u)`` on the mean, so the
predictive is negative binomial and the aleatoric term is design-dependent. This is
the family in which predictive-entropy and information-based criteria genuinely
disagree.

Numerics follow the paper's remark that a closed form is not an evaluation recipe:
``eig`` accumulates the KL term by term over the predictive support, which keeps each
cancellation inside one summand. The algebraically equivalent closed form is provided
as ``eig_closed_form`` and loses roughly five significant digits once the predictive
mean reaches 1e5.
"""

import numpy as np
from scipy.special import digamma, gammaln
from scipy.stats import nbinom

from .base import Family, kl_gamma

__all__ = ["GammaPoisson"]

TAIL_TOL = 1e-15
POISSON_SERIES_FROM = 400.0


def poisson_entropy(mu):
    """``H[Poisson(mu)]``; direct sum below the crossover, series above it."""
    mu = np.asarray(mu, dtype=float)
    scalar = mu.ndim == 0
    mu = np.atleast_1d(mu)
    out = np.empty_like(mu)
    small = mu < POISSON_SERIES_FROM
    for i in np.flatnonzero(small):
        m = mu[i]
        if m <= 0:
            out[i] = 0.0
            continue
        y = np.arange(int(m + 12.0 * np.sqrt(m) + 40.0) + 1, dtype=float)
        lp = -m + y * np.log(m) - gammaln(y + 1.0)
        out[i] = -float(np.sum(np.exp(lp) * lp))
    if np.any(~small):
        m = mu[~small]
        out[~small] = (0.5 * np.log(2.0 * np.pi * np.e * m) - 1.0 / (12.0 * m)
                       - 1.0 / (24.0 * m ** 2) - 19.0 / (360.0 * m ** 3))
    return float(out[0]) if scalar else out


class GammaPoisson(Family):
    name = "gamma-poisson"
    label = "Poisson / gamma"
    design_label = "exposure f"
    design_units = "arbitrary"

    def __init__(self, f_values=None, n_channels=6):
        self.f_values = (np.geomspace(0.1, 30.0, 8) if f_values is None
                         else np.asarray(f_values, dtype=float))
        self.n_channels = n_channels

    def designs(self):
        return self.f_values

    def exposure(self, u):
        """Exposure delivered by design ``u``.

        Identity by default, so the design value *is* the exposure. A subclass whose
        exposure follows from physics overrides this and inherits every closed form
        below unchanged, which is the practical content of the classification.
        """
        return float(u)

    def channels(self, rng):
        out = []
        for _ in range(self.n_channels):
            # Heterogeneous in both brightness (a/b) and confidence (a), which is
            # what makes maximum-entropy sampling brightness-locked.
            a = float(np.exp(rng.uniform(np.log(0.6), np.log(40.0))))
            m = float(np.exp(rng.uniform(np.log(0.2), np.log(15.0))))
            prior = {"a": a, "b": a / m}
            out.append((prior, {"lam": float(rng.gamma(a, m / a))}))
        return out

    # -- support ------------------------------------------------------------

    def _support(self, prior, u):
        a, s = prior["a"], self.exposure(u) / prior["b"]
        if s <= 0:
            return np.zeros(1, dtype=np.int64)
        ymax = int(nbinom.isf(TAIL_TOL, a, 1.0 / (1.0 + s))) + 16
        return np.arange(min(ymax, 4_000_000) + 1, dtype=np.int64)

    def _logpmf(self, y, prior, u):
        a, s = prior["a"], self.exposure(u) / prior["b"]
        l1 = np.log1p(s)
        return (gammaln(a + y) - gammaln(a) - gammaln(y + 1.0)
                - a * l1 + y * (np.log(s) - l1))

    # -- exact quantities ---------------------------------------------------

    def predictive_entropy(self, prior, u):
        y = self._support(prior, u)
        lp = self._logpmf(y, prior, u)
        return -float(np.sum(np.exp(lp) * lp))

    def aleatoric_entropy(self, prior, u):
        """Quadrature over the prior, independent of the predictive."""
        from scipy.integrate import quad
        a, b, f = prior["a"], prior["b"], self.exposure(u)
        sd = np.sqrt(a)
        lo, hi = max(0.0, a - 14.0 * sd - 14.0), a + 14.0 * sd + 14.0
        log_norm = gammaln(a)

        def integrand(lam):
            if lam <= 0.0:
                return 0.0
            return np.exp((a - 1.0) * np.log(lam) - lam - log_norm) * poisson_entropy(
                f * lam / b)

        val, _ = quad(integrand, lo, hi, limit=400, epsabs=1e-13, epsrel=1e-12)
        return float(val)

    def eig(self, prior, u):
        """Stable per-term route. This is the estimator the paper should quote."""
        a, b, f = prior["a"], prior["b"], self.exposure(u)
        y = self._support(prior, u)
        kl = kl_gamma(a + y, b + f, a, b)
        return float(np.sum(np.exp(self._logpmf(y, prior, u)) * kl))

    def eig_closed_form(self, prior, u):
        """Algebraically exact, numerically poor once ``a*s`` is large."""
        a, s = prior["a"], self.exposure(u) / prior["b"]
        y = self._support(prior, u)
        t2 = float(np.sum(np.exp(self._logpmf(y, prior, u)) * gammaln(a + y)))
        l1 = np.log1p(s)
        return float(a * l1 - a * s + a * s * (digamma(a + 1.0) + l1)
                     + gammaln(a) - t2)

    def predictive_mean(self, prior, u):
        return float(self.exposure(u) * prior["a"] / prior["b"])

    def predictive_logpdf(self, prior, u, y):
        """Negative-binomial log mass of the posterior predictive."""
        return float(self._logpmf(np.ravel(np.asarray(y, dtype=float))[0], prior, u))

    def variance_decomposition(self, prior, u):
        a, s = prior["a"], self.exposure(u) / prior["b"]
        return a * s, a * s * s

    # -- black-box interface ------------------------------------------------

    def sample_theta(self, prior, n, rng):
        return {"lam": rng.gamma(prior["a"], 1.0 / prior["b"], size=n)}

    def sample_y(self, theta, u, rng):
        return rng.poisson(self.exposure(u) * theta["lam"])

    def log_lik(self, y, theta, u):
        mu = self.exposure(u) * theta["lam"]
        y = np.atleast_1d(np.asarray(y, dtype=float))
        return (-mu[None, :] + y[:, None] * np.log(mu)[None, :]
                - gammaln(y + 1.0)[:, None])

    def posterior(self, prior, y, u):
        return {"a": prior["a"] + float(y), "b": prior["b"] + self.exposure(u)}

    def theta_mean(self, prior):
        return prior["a"] / prior["b"]

    def param_error(self, prior, theta_true):
        return float(abs(self.theta_mean(prior) - theta_true["lam"]))

    def fisher_dopt(self, prior, u):
        """Local D-optimality: ``I(lambda) = f / lambda`` at the prior mean.

        Monotone increasing in the exposure and ranking channels by ``1/mean``, so it
        differs from the EIG ordering, which is the point of including it.
        """
        return float(np.log1p(self.exposure(u) / self.theta_mean(prior)))

    def fisher_dopt_stabilised(self, prior, u):
        """D-optimality under ``mu = 2 sqrt(lambda)``, the variance-stabilising map.

        There ``I(mu) = f(u)`` with no dependence on the rate, and the prior precision of
        ``mu`` under a gamma prior is the rate parameter ``b``, so the score is
        ``log(1 + f(u) / b)``: the log-ratio of posterior to prior rate parameter, which
        is precisely the exposure the channel has already received. Unlike the
        rate-coordinate value it does not prefer channels merely for having a small mean.
        """
        return float(np.log1p(self.exposure(u) / prior["b"]))

    def predictive_quadrature(self, prior, u, n=None):
        y = self._support(prior, u)
        w = np.exp(self._logpmf(y, prior, u))
        if n is not None and len(y) > n:
            keep = np.argsort(w)[-n:]
            y, w = y[keep], w[keep]
            w = w / w.sum()
        return y.astype(float), w

    def realised_info(self, prior0, prior_t):
        return float(kl_gamma(prior_t["a"], prior_t["b"], prior0["a"], prior0["b"]))
