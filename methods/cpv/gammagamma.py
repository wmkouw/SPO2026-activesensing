"""Bounded continuous data: gamma likelihood with design-controlled shape.

Mechanism II on the non-negative half line. The design chooses how many events to
wait for, so the observation is the total waiting time

    y | lambda, u  ~  Gamma(shape k(u), rate lambda),     lambda ~ Gamma(a, b),

giving the compound-gamma (scaled beta-prime) predictive ``y = b * T`` with
``T ~ BetaPrime(k, a)``. Both the predictive entropy and the expected conditional
entropy are closed form, so this family needs no series at all.

Why not the exponential-with-gain row of the catalogue: putting the design on the
*rate*, ``y | lambda, u ~ Exp(lambda c(u))``, makes ``c*y`` distributionally free of
``c``, so the posterior law and hence the EIG are exactly constant in the design.
Both variance components then scale as ``c^{-2}``, the degree gap fails, and the
design has no informational leverage at all. Placing the design on the shape instead
restores the gap: aleatoric variance is ``O(k)`` and epistemic is ``O(k^2)``.
"""

import numpy as np
from scipy.special import betaln, digamma, gammaln

from .base import Family, kl_gamma

__all__ = ["GammaGamma", "betaprime_entropy"]


def betaprime_entropy(alpha, beta):
    """Differential entropy of BetaPrime(alpha, beta)."""
    return (betaln(alpha, beta)
            + (alpha + beta) * (digamma(alpha + beta) - digamma(beta))
            - (alpha - 1.0) * (digamma(alpha) - digamma(beta)))


class GammaGamma(Family):
    name = "gamma-gamma"
    label = "gamma / gamma (design on the shape)"
    design_label = "events awaited k"
    design_units = "counts"

    def __init__(self, k_values=None, n_channels=4):
        self.k_values = (np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
                         if k_values is None else np.asarray(k_values, dtype=float))
        self.n_channels = n_channels

    def designs(self):
        return self.k_values

    def channels(self, rng):
        out = []
        for _ in range(self.n_channels):
            a = float(np.exp(rng.uniform(np.log(3.0), np.log(20.0))))
            b = float(np.exp(rng.uniform(np.log(1.0), np.log(10.0))))
            prior = {"a": a, "b": b}
            out.append((prior, {"lam": float(rng.gamma(a, 1.0 / b))}))
        return out

    # -- exact quantities ---------------------------------------------------

    def predictive_entropy(self, prior, u):
        a, b = prior["a"], prior["b"]
        return float(betaprime_entropy(u, a) + np.log(b))

    def aleatoric_entropy(self, prior, u):
        a, b, k = prior["a"], prior["b"], float(u)
        # E_lambda H[Gamma(k, rate lambda)] with H = k - ln(rate) + lnGamma(k) + (1-k)psi(k)
        return float(k + gammaln(k) + (1.0 - k) * digamma(k)
                     - (digamma(a) - np.log(b)))

    def eig(self, prior, u):
        return self.predictive_entropy(prior, u) - self.aleatoric_entropy(prior, u)

    def predictive_mean(self, prior, u):
        a, b, k = prior["a"], prior["b"], float(u)
        return float(k * b / (a - 1.0)) if a > 1.0 else float("nan")

    def predictive_logpdf(self, prior, u, y):
        """Compound-gamma log density: ``y = b * T`` with ``T ~ BetaPrime(k, a)``."""
        a, b, k = prior["a"], prior["b"], float(u)
        t = float(np.ravel(y)[0]) / b
        if t <= 0.0:
            return -np.inf
        return float((k - 1.0) * np.log(t) - (k + a) * np.log1p(t)
                     - betaln(k, a) - np.log(b))

    def variance_decomposition(self, prior, u):
        a, b, k = prior["a"], prior["b"], float(u)
        if a <= 2.0:
            return np.nan, np.nan
        e_inv2 = b * b / ((a - 1.0) * (a - 2.0))
        e_inv = b / (a - 1.0)
        return k * e_inv2, k * k * (e_inv2 - e_inv ** 2)

    # -- black-box interface ------------------------------------------------

    def sample_theta(self, prior, n, rng):
        return {"lam": rng.gamma(prior["a"], 1.0 / prior["b"], size=n)}

    def sample_y(self, theta, u, rng):
        return rng.gamma(float(u), 1.0 / theta["lam"])

    def log_lik(self, y, theta, u):
        k, lam = float(u), theta["lam"]
        y = np.atleast_1d(y)
        return (k * np.log(lam)[None, :] + (k - 1.0) * np.log(y)[:, None]
                - lam[None, :] * y[:, None] - gammaln(k))

    def posterior(self, prior, y, u):
        return {"a": prior["a"] + float(u), "b": prior["b"] + float(y)}

    def theta_mean(self, prior):
        return prior["a"] / prior["b"]

    def param_error(self, prior, theta_true):
        return float(abs(self.theta_mean(prior) - theta_true["lam"]))

    def fisher_dopt(self, prior, u):
        """Local D-optimality: expected Fisher information about the rate.

        ``I(lambda) = k / lambda^2`` for a gamma observation of shape ``k``, plugged
        in at the prior mean, which is the locally optimal design convention.

        This member is the one case where the rate coordinate and the
        variance-stabilising coordinate give the same criterion. The expression below
        cancels to ``log(1 + k / a)``, which is what ``log lambda``, the
        variance-stabilising map for a gamma, also yields: there ``I = k`` with no
        dependence on the rate and the prior precision of ``log lambda`` is the shape
        ``a``. No override of :meth:`fisher_dopt_stabilised` is therefore needed, and the
        agreement with expected information gain observed for this member is a
        consequence rather than a coincidence.
        """
        a, b, k = prior["a"], prior["b"], float(u)
        return float(np.log1p(k / (self.theta_mean(prior) ** 2) / (b * b / a)))

    def predictive_quadrature(self, prior, u, n=48):
        from scipy.stats import betaprime
        a, b, k = prior["a"], prior["b"], float(u)
        q = (np.arange(n) + 0.5) / n
        return b * betaprime.ppf(q, k, a), np.full(n, 1.0 / n)

    def realised_info(self, prior0, prior_t):
        return float(kl_gamma(prior_t["a"], prior_t["b"], prior0["a"], prior0["b"]))

    def eig_by_quadrature(self, prior, u, n=4000):
        """``E_y[ KL(posterior||prior) ]`` by quadrature on the predictive.

        A third route, independent of the entropy identities, kept for the
        correctness gate.
        """
        a, b, k = prior["a"], prior["b"], float(u)
        # y = b*T, T ~ BetaPrime(k,a); integrate in t on a log grid
        t = np.geomspace(1e-9, 1e9, n)
        logpdf = ((k - 1.0) * np.log(t) - (k + a) * np.log1p(t) - betaln(k, a))
        w = np.exp(logpdf)
        y = b * t
        kl = kl_gamma(a + k, b + y, a, b)
        # trapezoid in t
        return float(np.trapz(w * kl, t))
