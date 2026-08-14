"""Nested Monte Carlo expected information gain: the model-agnostic baseline.

This is the estimator a practitioner reaches for when the predictive is not
available in closed form, and it is the reference against which the closed forms in
``cpv`` are timed. It treats the family as a black box, using only its samplers and
log-likelihood.

    EIG ~ (1/N) sum_n [ log p(y_n | theta_n, u) - log( (1/M) sum_m p(y_n | theta_m, u) ) ]

Cost is ``O(N*M)``. The estimator is biased upward, with the bias decaying as ``1/M``
and the variance as ``1/N``, so reaching a target accuracy requires growing both
\citep{rainforth2018nesting}.
"""

import numpy as np
from scipy.special import logsumexp

__all__ = ["eig_nested_mc", "maxent_score_mc"]


def eig_nested_mc(family, prior, u, n_outer=2000, n_inner=2000, rng=None):
    """Nested-MC EIG for one design on one channel."""
    if rng is None:
        rng = np.random.default_rng(0)
    theta_out = family.sample_theta(prior, n_outer, rng)
    y = np.atleast_1d(family.sample_y(theta_out, u, rng)).astype(float)

    # log p(y_n | theta_n, u): diagonal of the outer block
    ll_out = np.diagonal(family.log_lik(y, theta_out, u))

    theta_in = family.sample_theta(prior, n_inner, rng)
    ll_in = family.log_lik(y, theta_in, u)
    log_marg = logsumexp(ll_in, axis=1) - np.log(n_inner)
    return float(np.mean(ll_out - log_marg))


def maxent_score_mc(family, prior, u, n_outer=2000, n_inner=2000, rng=None):
    """Monte-Carlo predictive entropy, the sampling analogue of maximum entropy sampling.

    Included so that the entropy criterion can be timed on the same footing as the
    nested-MC EIG when no closed form is assumed.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    theta_out = family.sample_theta(prior, n_outer, rng)
    y = np.atleast_1d(family.sample_y(theta_out, u, rng)).astype(float)
    theta_in = family.sample_theta(prior, n_inner, rng)
    ll_in = family.log_lik(y, theta_in, u)
    log_marg = logsumexp(ll_in, axis=1) - np.log(n_inner)
    return float(-np.mean(log_marg))
