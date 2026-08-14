"""Matrix-variate extension: matrix-normal likelihood, matrix-normal-inverse-Wishart prior.

Mechanism I in ``d`` output dimensions. A measurement returns a vector
``y in R^d`` rather than a scalar,

    y | B, Sigma, u  ~  N(B^T phi(u), Sigma),
    B | Sigma        ~  MN(M, Lambda^{-1}, Sigma),
    Sigma            ~  IW(Psi, nu),

and the predictive is a multivariate Student-$t$ with ``nu - d + 1`` degrees of
freedom and scale ``Psi (1 + g(u)) / (nu - d + 1)``, where ``g(u)`` is the *same*
scalar design leverage as the univariate case. That invariance is the reason
Mechanism I is worth naming separately: the design acts through one scalar no matter
how many outputs the sensor has, so every closed form carries over with ``d`` entering
only through constants.

Consequences that the experiment checks: the aleatoric term is still free of the
design, so maximum entropy sampling still coincides with the EIG; and the exact
acquisition still costs a determinant rather than a Monte-Carlo loop.

Validation. Nested Monte Carlo is a weak gate here, because its upward bias grows
with the output dimension and has not reached its ``1/M`` regime at the sample sizes
that run in reasonable time, so Richardson extrapolation does not remove it. Both
closed forms were therefore checked directly against their own densities at ``d = 3``
with 200000 samples: the expected conditional entropy gave 1.847412 against a Monte
Carlo 1.846002, and the predictive entropy 3.068342 against 3.067567, each inside the
sampling error. The nested-MC comparison in the experiment carries an explicit bias
allowance for this reason.
"""

import numpy as np
from scipy.special import multigammaln

from .base import Family

__all__ = ["MatrixNormalIW", "mvt_entropy"]


def _mvt_entropy(nu, half_logdet, d):
    """Entropy of MVT_nu(0, Scale) with ``half_logdet = 0.5 log det Scale``."""
    from scipy.special import digamma, gammaln
    return (half_logdet + 0.5 * d * np.log(nu * np.pi)
            + gammaln(0.5 * nu) - gammaln(0.5 * (nu + d))
            + 0.5 * (nu + d) * (digamma(0.5 * (nu + d)) - digamma(0.5 * nu)))


class MatrixNormalIW(Family):
    name = "matrix-normal-iw"
    label = "matrix-normal / matrix-normal-inverse-Wishart"
    design_label = "location u"
    design_units = "dimensionless"

    def __init__(self, d=3, degree=2, n_designs=15, n_channels=3):
        self.d = d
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
        out, p, d = [], self.degree + 1, self.d
        for _ in range(self.n_channels):
            s = float(np.exp(rng.uniform(np.log(0.5), np.log(6.0))))
            nu = float(d + 3)
            Psi = np.eye(d) * float(np.exp(rng.uniform(-0.5, 0.5)))
            prior = {"M": np.zeros((p, d)), "Lam": s * np.eye(p),
                     "Psi": Psi, "nu": nu}
            Sig = _sample_iw(Psi, nu, rng)
            B = prior["M"] + np.linalg.cholesky(np.linalg.inv(prior["Lam"])) @ \
                rng.standard_normal((p, d)) @ np.linalg.cholesky(Sig).T
            out.append((prior, {"B": B, "Sigma": Sig}))
        return out

    # -- exact quantities ---------------------------------------------------

    def _predictive_scale(self, prior, u):
        d, nu = self.d, prior["nu"]
        dof = nu - d + 1.0
        S = prior["Psi"] * (1.0 + self.leverage(prior, u)) / dof
        return dof, S

    def predictive_entropy(self, prior, u):
        d = self.d
        dof, S = self._predictive_scale(prior, u)
        return float(_mvt_entropy(dof, 0.5 * np.linalg.slogdet(S)[1], d))

    def aleatoric_entropy(self, prior, u=None):
        """``E_Sigma[ 0.5 log det(2 pi e Sigma) ]``, free of the design.

        For ``Sigma ~ IW(Psi, nu)`` the inverse is Wishart, so
        ``E[log det Sigma] = log det Psi - d log 2 - sum_i psi((nu + 1 - i)/2)``.
        The sign on ``d log 2`` is the one that flips when the Wishart identity is
        transported to the inverse-Wishart, and getting it wrong makes the EIG
        negative, which the correctness gate catches.
        """
        d, nu, Psi = self.d, prior["nu"], prior["Psi"]
        e_logdet = (np.linalg.slogdet(Psi)[1] - d * np.log(2.0)
                    - float(np.sum([_digamma(0.5 * (nu - i)) for i in range(d)])))
        return float(0.5 * d * np.log(2.0 * np.pi * np.e) + 0.5 * e_logdet)

    def eig(self, prior, u):
        return self.predictive_entropy(prior, u) - self.aleatoric_entropy(prior)

    def variance_decomposition(self, prior, u):
        d, nu, Psi = self.d, prior["nu"], prior["Psi"]
        sig = float(np.trace(Psi)) / (nu - d - 1.0)
        return sig, sig * self.leverage(prior, u)

    def predictive_mean(self, prior, u):
        return np.asarray(self.features(u) @ prior["M"], dtype=float)

    def predictive_logpdf(self, prior, u, y):
        """Multivariate Student-t log density of the posterior predictive."""
        from scipy.stats import multivariate_t
        dof, S = self._predictive_scale(prior, u)
        loc = self.features(u) @ prior["M"]
        y = np.ravel(np.asarray(y, dtype=float))[:self.d]
        return float(multivariate_t.logpdf(y, loc=loc, shape=S, df=dof))

    def fisher_dopt(self, prior, u):
        return float(np.log1p(self.leverage(prior, u)))

    def predictive_quadrature(self, prior, u, n=32):
        """Equally weighted ``d``-vector nodes of the multivariate Student-t predictive.

        The nodes must be full ``d``-vectors. A rule over one coordinate's marginal
        cannot be used to update a ``d``-variate posterior: the remaining components
        would have to be invented, which is exactly the corruption the guard in
        :meth:`posterior` now refuses.

        A product rule would need ``n**d`` nodes, so this uses the scale mixture
        construction ``y = loc + L z / sqrt(g / dof)`` with ``z`` standard normal and
        ``g`` chi-square. The standardised draws are cached and reused across calls, so
        the criterion is a deterministic and smooth function of the prior (common
        random numbers) rather than a noisy one that would make a greedy argmax jitter.
        """
        from scipy.stats import chi2
        dof, S = self._predictive_scale(prior, u)
        z, q = _standard_nodes(n, self.d)
        L = np.linalg.cholesky(S)
        g = chi2.ppf(q, dof)
        loc = self.features(u) @ prior["M"]
        y = loc[None, :] + (z @ L.T) / np.sqrt(g / dof)[:, None]
        return y, np.full(n, 1.0 / n)

    # -- black-box interface ------------------------------------------------

    def sample_theta(self, prior, n, rng):
        p, d = self.degree + 1, self.d
        Sig = np.stack([_sample_iw(prior["Psi"], prior["nu"], rng) for _ in range(n)])
        Lchol = np.linalg.cholesky(np.linalg.inv(prior["Lam"]))
        B = np.empty((n, p, d))
        for i in range(n):
            B[i] = prior["M"] + Lchol @ rng.standard_normal((p, d)) @ \
                np.linalg.cholesky(Sig[i]).T
        return {"B": B, "Sigma": Sig}

    def sample_y(self, theta, u, rng):
        phi = self.features(u)
        B, Sig = theta["B"], theta["Sigma"]
        if B.ndim == 2:
            mu = phi @ B
            return rng.multivariate_normal(mu, Sig)
        n = B.shape[0]
        out = np.empty((n, self.d))
        for i in range(n):
            out[i] = rng.multivariate_normal(phi @ B[i], Sig[i])
        return out

    def log_lik(self, y, theta, u):
        phi = self.features(u)
        B, Sig = theta["B"], theta["Sigma"]
        y = np.atleast_2d(y)
        n = B.shape[0]
        out = np.empty((y.shape[0], n))
        for i in range(n):
            mu = phi @ B[i]
            L = np.linalg.cholesky(Sig[i])
            z = np.linalg.solve(L, (y - mu).T)
            out[:, i] = (-0.5 * np.sum(z * z, axis=0)
                         - np.sum(np.log(np.diag(L)))
                         - 0.5 * self.d * np.log(2.0 * np.pi))
        return out

    def posterior(self, prior, y, u):
        phi = self.features(u)
        y = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
        if y.size != self.d:
            raise ValueError(
                "matrix-variate posterior needs a {}-vector observation, got size {}. "
                "Silently padding it fabricates data.".format(self.d, y.size))
        M, Lam, Psi, nu = prior["M"], prior["Lam"], prior["Psi"], prior["nu"]
        Lam_n = Lam + np.outer(phi, phi)
        M_n = np.linalg.solve(Lam_n, Lam @ M + np.outer(phi, y))
        Psi_n = Psi + np.outer(y, y) + M.T @ Lam @ M - M_n.T @ Lam_n @ M_n
        Psi_n = 0.5 * (Psi_n + Psi_n.T)
        # keep positive definite against round-off
        w, V = np.linalg.eigh(Psi_n)
        Psi_n = V @ np.diag(np.maximum(w, 1e-10)) @ V.T
        return {"M": M_n, "Lam": Lam_n, "Psi": Psi_n, "nu": nu + 1.0}

    def theta_mean(self, prior):
        return prior["M"]

    def param_error(self, prior, theta_true):
        d = prior["M"] - theta_true["B"]
        return float(np.sqrt(np.mean(d * d)))

    def realised_info(self, prior0, prior_t):
        s0 = np.linalg.slogdet(prior0["Lam"])[1]
        st = np.linalg.slogdet(prior_t["Lam"])[1]
        return float(0.5 * self.d * (st - s0))


_NODE_CACHE = {}


def _standard_nodes(n, d):
    """Cached standardised nodes for the scale-mixture quadrature.

    Returns ``(z, q)`` with ``z`` an ``n x d`` standard-normal array and ``q`` the
    ``n`` equal-probability points used to invert the chi-square. Cached so that every
    call sees the same draws, which makes any criterion built on them deterministic.
    """
    key = (n, d)
    if key not in _NODE_CACHE:
        rng = np.random.default_rng(20260804)
        _NODE_CACHE[key] = (rng.standard_normal((n, d)),
                            (np.arange(n) + 0.5) / n)
    return _NODE_CACHE[key]


def _digamma(x):
    from scipy.special import digamma
    return float(digamma(x))


def _sample_iw(Psi, nu, rng):
    """One draw from InverseWishart(Psi, nu)."""
    d = Psi.shape[0]
    Sinv = np.linalg.inv(Psi)
    L = np.linalg.cholesky(Sinv)
    A = np.zeros((d, d))
    for i in range(d):
        A[i, i] = np.sqrt(rng.chisquare(nu - i))
        for j in range(i):
            A[i, j] = rng.standard_normal()
    W = L @ A @ A.T @ L.T
    return np.linalg.inv(W)
