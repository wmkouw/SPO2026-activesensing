"""Unbounded continuous data: Gaussian likelihood, normal-inverse-gamma prior.

Mechanism I. The design enters the natural parameter through a feature map, so the
predictive is Student-$t$ with scale $(b/a)(1 + g(u))$ and the aleatoric term is
free of the design. Everything is closed form, including the entropy.

Environment: a scanning sensor choosing where on a line to measure next. Each
channel is one independent field to be reconstructed; the design value is the
sampling location, whose leverage is $g(u) = \\phi(u)^\\top \\Lambda^{-1} \\phi(u)$.
"""

import numpy as np
from scipy.special import betaln, digamma

from .base import Family

__all__ = ["GaussianNIG"]


def student_t_entropy(nu, scale):
    return (np.log(scale) + 0.5 * np.log(nu) + betaln(0.5 * nu, 0.5)
            + 0.5 * (nu + 1.0) * (digamma(0.5 * (nu + 1.0)) - digamma(0.5 * nu)))


class GaussianNIG(Family):
    name = "gaussian-nig"
    label = "Gaussian / normal-inverse-gamma"
    design_label = "location u"
    design_units = "dimensionless"

    def __init__(self, degree=3, n_designs=21, n_channels=4):
        self.degree = degree
        self.n_designs = n_designs
        self.n_channels = n_channels

    def features(self, u):
        return np.array([u ** k for k in range(self.degree + 1)], dtype=float)

    def designs(self):
        return np.linspace(-1.0, 1.0, self.n_designs)

    def leverage(self, prior, u):
        phi = self.features(u)
        return float(phi @ np.linalg.solve(prior["Lam"], phi))

    def channels(self, rng):
        out = []
        p = self.degree + 1
        for _ in range(self.n_channels):
            # Deliberately heterogeneous: channels differ in prior precision scale
            # and in noise level, so that designs are not interchangeable.
            s = float(np.exp(rng.uniform(np.log(0.5), np.log(8.0))))
            prior = {"m": np.zeros(p), "Lam": s * np.eye(p),
                     "a": 3.0, "b": 2.0 * float(np.exp(rng.uniform(-0.7, 0.7)))}
            tau = rng.gamma(prior["a"], 1.0 / prior["b"])
            beta = rng.multivariate_normal(prior["m"],
                                           np.linalg.inv(tau * prior["Lam"]))
            out.append((prior, {"beta": beta, "tau": tau}))
        return out

    # -- exact quantities ---------------------------------------------------

    def predictive_entropy(self, prior, u):
        a, b = prior["a"], prior["b"]
        scale = np.sqrt((b / a) * (1.0 + self.leverage(prior, u)))
        return float(student_t_entropy(2.0 * a, scale))

    def aleatoric_entropy(self, prior, u=None):
        """Free of ``u``: this is the whole content of Mechanism I."""
        a, b = prior["a"], prior["b"]
        return float(0.5 * np.log(2.0 * np.pi * np.e) - 0.5 * (digamma(a) - np.log(b)))

    def eig(self, prior, u):
        return self.predictive_entropy(prior, u) - self.aleatoric_entropy(prior)

    def predictive_mean(self, prior, u):
        return float(self.features(u) @ prior["m"])

    def predictive_logpdf(self, prior, u, y):
        """Student-t log density of the posterior predictive, for held-out scoring."""
        from scipy.stats import t as student_t
        a, b = prior["a"], prior["b"]
        loc = float(self.features(u) @ prior["m"])
        scale = np.sqrt((b / a) * (1.0 + self.leverage(prior, u)))
        return float(student_t.logpdf(float(np.ravel(y)[0]), 2.0 * a,
                                      loc=loc, scale=scale))

    def variance_decomposition(self, prior, u):
        a, b = prior["a"], prior["b"]
        sig2 = b / (a - 1.0)
        return sig2, sig2 * self.leverage(prior, u)

    # -- black-box interface ------------------------------------------------

    def sample_theta(self, prior, n, rng):
        a, b, m, Lam = prior["a"], prior["b"], prior["m"], prior["Lam"]
        tau = rng.gamma(a, 1.0 / b, size=n)
        cov0 = np.linalg.inv(Lam)
        L = np.linalg.cholesky(cov0)
        z = rng.standard_normal((n, len(m)))
        beta = m[None, :] + (z @ L.T) / np.sqrt(tau)[:, None]
        return {"beta": beta, "tau": tau}

    def sample_y(self, theta, u, rng):
        phi = self.features(u)
        mu = theta["beta"] @ phi if theta["beta"].ndim > 1 else theta["beta"] @ phi
        sd = 1.0 / np.sqrt(theta["tau"])
        return rng.normal(mu, sd)

    def log_lik(self, y, theta, u):
        phi = self.features(u)
        mu = theta["beta"] @ phi
        tau = theta["tau"]
        y = np.atleast_1d(y)
        return (0.5 * np.log(tau)[None, :] - 0.5 * np.log(2 * np.pi)
                - 0.5 * tau[None, :] * (y[:, None] - mu[None, :]) ** 2)

    def posterior(self, prior, y, u):
        phi = self.features(u)
        Lam, m, a, b = prior["Lam"], prior["m"], prior["a"], prior["b"]
        Lam_n = Lam + np.outer(phi, phi)
        m_n = np.linalg.solve(Lam_n, Lam @ m + phi * y)
        b_n = b + 0.5 * (m @ Lam @ m + y * y - m_n @ Lam_n @ m_n)
        return {"m": m_n, "Lam": Lam_n, "a": a + 0.5, "b": float(max(b_n, 1e-12))}

    def theta_mean(self, prior):
        return prior["m"]

    def param_error(self, prior, theta_true):
        d = prior["m"] - theta_true["beta"]
        return float(np.sqrt(np.mean(d * d)))

    def fisher_dopt(self, prior, u):
        """Local D-optimality: log-determinant gain of the coefficient precision.

        The Fisher information from one observation is ``tau * phi phi^T`` and the
        prior precision is ``tau * Lambda``, so ``tau`` cancels and the criterion is
        exactly ``log(1 + g(u))``. It is therefore a monotone transform of the EIG in
        this family, which is the coincidence result showing up a third time.
        """
        return float(np.log1p(self.leverage(prior, u)))

    def predictive_quadrature(self, prior, u, n=48):
        """Equal-probability nodes of the Student-t predictive, for EPIG."""
        from scipy.stats import t as student_t
        a, b = prior["a"], prior["b"]
        loc = float(self.features(u) @ prior["m"])
        scale = np.sqrt((b / a) * (1.0 + self.leverage(prior, u)))
        q = (np.arange(n) + 0.5) / n
        y = loc + scale * student_t.ppf(q, 2.0 * a)
        return y, np.full(n, 1.0 / n)

    def realised_info(self, prior0, prior_t):
        """Log-volume contraction of the coefficient precision, in nats."""
        s0 = np.linalg.slogdet(prior0["Lam"])[1]
        st = np.linalg.slogdet(prior_t["Lam"])[1]
        return float(0.5 * (st - s0))
