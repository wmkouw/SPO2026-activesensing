"""Complex Mechanism~I: circularly symmetric complex Gaussian with unknown noise covariance.

The paper asserts in Section~\\ref{sec:cpv_m1} that Mechanism~I is the Gaussian location
family together with its matrix-variate \\emph{and complex} analogues, and Table~1 records
the complex Gaussian as conjugate. This module supplies that member, so the claim is
demonstrated rather than asserted. It is the setting of information-based waveform design
and of pilot design in a coherent array, where the observation is a complex baseband
snapshot and the noise covariance is not known in advance.

The model, with ``y in C^d``, ``phi(u) in C^p`` and ``B in C^{p x d}``:

    y | B, Sigma, u  ~  CN(B^H phi(u), Sigma),
    B | Sigma        ~  CMN(M, Lam^{-1}, Sigma),
    Sigma            ~  CIW(Psi, nu),

with ``CN`` circularly symmetric, ``CMN`` the complex matrix normal, and ``CIW`` the
complex inverse Wishart of Goodman.

Derivation of the three quantities. Marginalising ``B`` leaves
``y | Sigma, u ~ CN(M^H phi, c Sigma)`` with ``c = 1 + g(u)`` and the *same* scalar
leverage ``g(u) = phi^H Lam^{-1} phi`` as the real member, which is why this is Mechanism~I
and not a third mechanism. Marginalising ``Sigma`` against ``CIW(Psi, nu)`` and using
``det(Psi + v v^H / c) = det(Psi) (1 + v^H Psi^{-1} v / c)`` gives a complex multivariate
``t``,

    p(y | u) = Gamma(nu + 1) / [Gamma(nu - d + 1) pi^d det(c Psi)]
               x (1 + (y - mu)^H (c Psi)^{-1} (y - mu))^{-(nu + 1)} ,

that is, degrees of freedom ``nu' = nu - d + 1`` and scale ``c Psi``. Note the contrast with
the real case: the scale is not divided by the degrees of freedom, and the exponent is
``nu' + d`` rather than ``(nu' + d) / 2``.

Its entropy follows from the representation ``z = w / sqrt(G)`` with ``w ~ CN(0, I)`` and
``G ~ Gamma(nu', 1)``, whence ``E[log(1 + z^H z)] = psi(nu' + d) - psi(nu')`` because
``w^H w ~ Gamma(d, 1)`` and the sum of the two gammas is ``Gamma(nu' + d, 1)``:

    H[y | u] = d log(pi) + log det(c Psi) + lnGamma(nu') - lnGamma(nu' + d)
               + (nu' + d) [psi(nu' + d) - psi(nu')] .

The aleatoric term uses the complex analogue of the log-determinant identity. For
``Sigma ~ CIW(Psi, nu)`` the inverse is complex Wishart, so
``E[log det Sigma] = log det Psi - sum_{i<d} psi(nu - i)``. Unlike the real case there is no
``d log 2`` and the digamma arguments are not halved; using the real identity here
understates the term and makes the information gain negative, which the correctness gate
catches. Since ``h(CN(mu, Sigma)) = d log(pi e) + log det Sigma``,

    A = d log(pi e) + log det Psi - sum_{i<d} psi(nu - i) ,

free of the design, so maximum entropy sampling and expected information gain coincide on
any candidate set built from a single posterior, exactly as Proposition~2 requires.

Observations cross the black-box boundary as real ``2d``-vectors, real parts followed by
imaginary parts, because the shared experiment driver builds float arrays. No information
is lost and no density is rescaled: a circularly symmetric ``CN(mu, Sigma)`` density is
already a density with respect to Lebesgue measure on ``R^{2d}``, so the log scores and
entropies here are directly comparable with the real-valued members.
"""

import numpy as np
from scipy.special import digamma, gammaln

from .base import Family

__all__ = ["ComplexMatrixNormalIW", "complex_mvt_entropy", "to_real", "to_complex"]


def to_real(y):
    """Complex ``d``-vector to real ``2d``-vector, real parts then imaginary parts."""
    y = np.atleast_1d(np.asarray(y))
    return np.concatenate([y.real, y.imag]).astype(float)


def to_complex(y, d=None):
    """Inverse of :func:`to_real`."""
    y = np.ravel(np.asarray(y, dtype=float))
    if d is None:
        d = y.size // 2
    if y.size != 2 * d:
        raise ValueError(
            "expected a real {}-vector encoding {} complex components, got size {}. "
            "Padding or truncating it fabricates data.".format(2 * d, d, y.size))
    return y[:d] + 1j * y[d:]


def complex_mvt_entropy(nu_prime, logdet_scale, d):
    """Entropy of a complex multivariate ``t``, in nats.

    ``nu_prime`` is the degrees of freedom and ``logdet_scale`` the log-determinant of the
    scale matrix, which for this member is ``c Psi`` and is \\emph{not} divided by the
    degrees of freedom.
    """
    return float(d * np.log(np.pi) + logdet_scale
                 + gammaln(nu_prime) - gammaln(nu_prime + d)
                 + (nu_prime + d) * (digamma(nu_prime + d) - digamma(nu_prime)))


class ComplexMatrixNormalIW(Family):
    name = "complex-matrix-normal-ciw"
    label = "complex Gaussian / complex matrix-normal-inverse-Wishart"
    design_label = "steering angle u"
    design_units = "normalised"

    def __init__(self, d=2, p=4, n_designs=13, n_channels=4):
        self.d = d
        self.p = p
        self.n_designs = n_designs
        self.n_channels = n_channels

    # -- design map ---------------------------------------------------------

    def features(self, u):
        """A unit-norm steering vector at normalised angle ``u``.

        Subclasses whose design comes from a codebook override this. Unit norm here means
        the base member has a constant measurement cost, so the cost question is raised
        only by the subclass that has a physical reason for it.
        """
        k = np.arange(self.p)
        return np.exp(1j * np.pi * float(u) * k) / np.sqrt(self.p)

    def designs(self):
        return np.linspace(-1.0, 1.0, self.n_designs)

    def leverage(self, prior, u):
        """``g(u) = phi^H Lam^{-1} phi``, real and non-negative since ``Lam`` is Hermitian."""
        phi = self.features(u)
        return float(np.real(np.conj(phi) @ np.linalg.solve(prior["Lam"], phi)))

    def channels(self, rng):
        """Independent emitters, heterogeneous in prior confidence and in noise level."""
        out, p, d = [], self.p, self.d
        for _ in range(self.n_channels):
            s = float(np.exp(rng.uniform(np.log(0.5), np.log(6.0))))
            nu = float(d + 3)
            Psi = np.eye(d) * float(np.exp(rng.uniform(-0.5, 0.5)))
            prior = {"M": np.zeros((p, d), dtype=complex),
                     "Lam": s * np.eye(p, dtype=complex),
                     "Psi": Psi.astype(complex), "nu": nu}
            Sig = _sample_ciw(prior["Psi"], nu, rng)
            B = _sample_cmn(prior["M"], prior["Lam"], Sig, rng)
            out.append((prior, {"B": B, "Sigma": Sig}))
        return out

    # -- exact quantities ---------------------------------------------------

    def _predictive_scale(self, prior, u):
        """``(nu', c Psi)``: degrees of freedom and scale of the complex ``t``."""
        nu_prime = float(prior["nu"]) - self.d + 1.0
        S = prior["Psi"] * (1.0 + self.leverage(prior, u))
        return nu_prime, S

    def predictive_entropy(self, prior, u):
        nu_prime, S = self._predictive_scale(prior, u)
        return complex_mvt_entropy(nu_prime, _logdet_herm(S), self.d)

    def aleatoric_entropy(self, prior, u=None):
        d, nu = self.d, float(prior["nu"])
        e_logdet = _logdet_herm(prior["Psi"]) - float(
            np.sum([digamma(nu - i) for i in range(d)]))
        return float(d * np.log(np.pi * np.e) + e_logdet)

    def conditional_entropy(self, theta, u=None):
        """``h(CN(mu, Sigma)) = d log(pi e) + log det Sigma`` per sampled noise covariance.

        Exposed so that :func:`cpv.base.entropy_check` can form an unbiased Monte-Carlo
        estimate of the aleatoric term by averaging a closed form over prior draws,
        independently of the analytic expectation used in :meth:`aleatoric_entropy`.
        """
        Sig = theta["Sigma"]
        Sig = Sig[None] if Sig.ndim == 2 else Sig
        c = self.d * np.log(np.pi * np.e)
        return [c + _logdet_herm(S) for S in Sig]

    def eig(self, prior, u):
        return self.predictive_entropy(prior, u) - self.aleatoric_entropy(prior)

    def variance_decomposition(self, prior, u):
        """Total complex power, split into irreducible and reducible parts.

        ``E[Sigma] = Psi / (nu - d)`` for a complex inverse Wishart, so the trace of that
        is the aleatoric power and the leverage multiplies it for the epistemic part.
        """
        d, nu = self.d, float(prior["nu"])
        sig = float(np.real(np.trace(prior["Psi"]))) / (nu - d)
        return sig, sig * self.leverage(prior, u)

    def predictive_mean(self, prior, u):
        """Returned in the real ``2d`` encoding, as every observation is."""
        phi = self.features(u)
        return to_real(np.conj(prior["M"]).T @ phi)

    def predictive_logpdf(self, prior, u, y):
        nu_prime, S = self._predictive_scale(prior, u)
        d = self.d
        yc = to_complex(y, d)
        mu = np.conj(prior["M"]).T @ self.features(u)
        v = yc - mu
        q = float(np.real(np.conj(v) @ np.linalg.solve(S, v)))
        return float(gammaln(nu_prime + d) - gammaln(nu_prime)
                     - d * np.log(np.pi) - _logdet_herm(S)
                     - (nu_prime + d) * np.log1p(q))

    def fisher_dopt(self, prior, u):
        return float(np.log1p(self.leverage(prior, u)))

    def predictive_quadrature(self, prior, u, n=32):
        """Equally weighted nodes of the complex ``t`` predictive, in the real encoding.

        Built from the scale mixture ``y = mu + L w / sqrt(G)`` with ``w`` standard complex
        normal and ``G ~ Gamma(nu', 1)``, using cached standardised draws so that any
        criterion built on them is a deterministic function of the prior. A product rule is
        not an option: ``2d`` real dimensions would need ``n^{2d}`` nodes.
        """
        from scipy.stats import gamma as gamma_dist
        nu_prime, S = self._predictive_scale(prior, u)
        w, q = _standard_complex_nodes(n, self.d)
        L = np.linalg.cholesky(S)
        g = gamma_dist.ppf(q, nu_prime)
        mu = np.conj(prior["M"]).T @ self.features(u)
        yc = mu[None, :] + (w @ L.T) / np.sqrt(g)[:, None]
        y = np.stack([to_real(row) for row in yc])
        return y, np.full(n, 1.0 / n)

    # -- black-box interface ------------------------------------------------

    def sample_theta(self, prior, n, rng):
        Sig = np.stack([_sample_ciw(prior["Psi"], prior["nu"], rng) for _ in range(n)])
        B = np.stack([_sample_cmn(prior["M"], prior["Lam"], Sig[i], rng)
                      for i in range(n)])
        return {"B": B, "Sigma": Sig}

    def sample_y(self, theta, u, rng):
        phi = self.features(u)
        B, Sig = theta["B"], theta["Sigma"]
        if B.ndim == 2:
            mu = np.conj(B).T @ phi
            return to_real(mu + _sample_cn(Sig, rng))
        out = np.empty((B.shape[0], 2 * self.d))
        for i in range(B.shape[0]):
            mu = np.conj(B[i]).T @ phi
            out[i] = to_real(mu + _sample_cn(Sig[i], rng))
        return out

    def log_lik(self, y, theta, u):
        phi = self.features(u)
        B, Sig = theta["B"], theta["Sigma"]
        y = np.atleast_2d(np.asarray(y, dtype=float))
        yc = np.stack([to_complex(row, self.d) for row in y])
        n = B.shape[0]
        out = np.empty((yc.shape[0], n))
        for i in range(n):
            mu = np.conj(B[i]).T @ phi
            v = (yc - mu[None, :]).T
            L = np.linalg.cholesky(Sig[i])
            z = np.linalg.solve(L, v)
            out[:, i] = (-np.sum(np.abs(z) ** 2, axis=0)
                         - 2.0 * np.sum(np.log(np.real(np.diag(L))))
                         - self.d * np.log(np.pi))
        return out

    def posterior(self, prior, y, u):
        """Complex conjugate update. The observation arrives in the real encoding.

        The sufficient statistic pairs ``phi`` with ``y^H`` because the mean is
        ``B^H phi``, so the rank-one terms are ``phi y^H`` and ``y y^H`` rather than the
        outer products of the real member.
        """
        phi = self.features(u)
        yc = to_complex(y, self.d)
        M, Lam, Psi, nu = prior["M"], prior["Lam"], prior["Psi"], float(prior["nu"])
        Lam_n = Lam + np.outer(phi, np.conj(phi))
        M_n = np.linalg.solve(Lam_n, Lam @ M + np.outer(phi, np.conj(yc)))
        Psi_n = (Psi + np.outer(yc, np.conj(yc))
                 + np.conj(M).T @ Lam @ M - np.conj(M_n).T @ Lam_n @ M_n)
        return {"M": M_n, "Lam": _hermitise(Lam_n), "Psi": _hermitise(Psi_n),
                "nu": nu + 1.0}

    def theta_mean(self, prior):
        return prior["M"]

    def param_error(self, prior, theta_true):
        e = prior["M"] - theta_true["B"]
        return float(np.sqrt(np.mean(np.abs(e) ** 2)))

    def realised_info(self, prior0, prior_t):
        """Complex log-determinant gain, so ``d`` rather than ``d / 2`` per unit."""
        return float(self.d * (_logdet_herm(prior_t["Lam"]) - _logdet_herm(prior0["Lam"])))


# ---------------------------------------------------------------- helpers ---

def _hermitise(A):
    """Symmetrise against round-off and floor the spectrum to keep positive definite."""
    A = 0.5 * (A + np.conj(A).T)
    w, V = np.linalg.eigh(A)
    return V @ np.diag(np.maximum(w.real, 1e-12)) @ np.conj(V).T


def _logdet_herm(A):
    """``log det`` of a Hermitian positive-definite matrix, real by construction."""
    sign, val = np.linalg.slogdet(A)
    return float(np.real(val))


def _sample_cn(Sigma, rng):
    """One draw from ``CN(0, Sigma)``: unit total power, split evenly between components."""
    d = Sigma.shape[0]
    L = np.linalg.cholesky(Sigma)
    w = (rng.standard_normal(d) + 1j * rng.standard_normal(d)) / np.sqrt(2.0)
    return L @ w


def _sample_ciw(Psi, nu, rng):
    """One draw from ``CIW(Psi, nu)`` by the complex Bartlett decomposition.

    ``Sigma^{-1}`` is complex Wishart with scale ``Psi^{-1}``, whose Bartlett factor has
    ``|t_ii|^2 ~ Gamma(nu - i, 1)`` and standard complex normal entries below the diagonal.
    Using a real Bartlett factor here would give the wrong log-determinant law, and the
    resulting bias is exactly what the aleatoric-entropy check would reveal.
    """
    d = Psi.shape[0]
    L = np.linalg.cholesky(np.linalg.inv(Psi))
    A = np.zeros((d, d), dtype=complex)
    for i in range(d):
        A[i, i] = np.sqrt(rng.gamma(float(nu) - i))
        for j in range(i):
            A[i, j] = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0)
    W = L @ A @ np.conj(A).T @ np.conj(L).T
    return _hermitise(np.linalg.inv(W))


def _sample_cmn(M, Lam, Sigma, rng):
    """One draw from ``CMN(M, Lam^{-1}, Sigma)``, i.e. ``vec(B) ~ CN(vec(M), Sigma x Lam^{-1})``."""
    p, d = M.shape
    Lc = np.linalg.cholesky(np.linalg.inv(Lam))
    Sc = np.linalg.cholesky(Sigma)
    W = (rng.standard_normal((p, d)) + 1j * rng.standard_normal((p, d))) / np.sqrt(2.0)
    return M + Lc @ W @ np.conj(Sc).T


_CNODE_CACHE = {}


def _standard_complex_nodes(n, d):
    """Cached standard complex normal draws and equal-probability points."""
    key = (n, d)
    if key not in _CNODE_CACHE:
        rng = np.random.default_rng(20260805)
        w = (rng.standard_normal((n, d)) + 1j * rng.standard_normal((n, d))) / np.sqrt(2.0)
        _CNODE_CACHE[key] = (w, (np.arange(n) + 0.5) / n)
    return _CNODE_CACHE[key]
