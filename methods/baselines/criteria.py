"""The remaining acquisition criteria named in the survey, as comparable baselines.

Each entry here corresponds to a criterion the paper cites, so that the experimental
comparison covers the related-work section rather than a convenient subset.

    dopt          alphabetic (D-) optimality on the local Fisher information
                  \\citep{chaloner1995bayesian}
    epig          prediction-oriented expected predictive information gain
                  \\citep{smith2023prediction}
    epistemic     epistemic predictive variance only, the acquisition used in
                  heteroscedastic active learning to avoid rewarding irreducible
                  noise \\citep{griffiths2019heteroscedastic}
    total_variance total predictive variance, the uncertainty-sampling analogue
    thompson      posterior sampling. Reward-seeking rather than information-seeking,
                  so a poor estimator by construction; included because the paper
                  cites it, and because it makes the point that the axis is different.

Expected improvement and upper-confidence-bound criteria are deliberately absent:
both score a design by how much it improves an optimum, which is a different task
from recovering a parameter, and comparing them on estimation error would be a
category error. They belong to a separate optimisation experiment.
"""

import numpy as np

__all__ = ["dopt", "dopt_stabilised", "epig", "epistemic", "total_variance",
           "thompson_pick", "CRITERIA"]


def dopt(family, prior, u):
    """Local D-optimality: log-determinant gain of the Fisher information."""
    return family.fisher_dopt(prior, u)


def dopt_stabilised(family, prior, u):
    """Local D-optimality in the variance-stabilising coordinate.

    The same criterion as :func:`dopt`, evaluated in the coordinate where the family's
    variance function is constant. Included because D-optimality is not invariant under
    reparameterisation, so reporting only one coordinate would attribute to the criterion
    what belongs to the choice of coordinate. Identical to :func:`dopt` in any member
    whose variance function is already constant.
    """
    return family.fisher_dopt_stabilised(prior, u)


def epistemic(family, prior, u):
    """Epistemic half of the predictive variance."""
    return family.variance_decomposition(prior, u)[1]


def total_variance(family, prior, u):
    alea, epi = family.variance_decomposition(prior, u)
    return alea + epi


def epig(family, prior, u, targets=None, n_nodes=32):
    """Expected predictive information gain: ``I(y*; y | u)`` averaged over targets.

    Rather than the information about the parameter, this scores the information a
    measurement at ``u`` carries about an observation at a target design ``x*``. The
    predictive entropies are closed form in every family here, so the only quadrature
    is over the ``y`` that the candidate design would produce.
    """
    if targets is None:
        targets = family.designs()
    y, w = family.predictive_quadrature(prior, u, n_nodes)

    h_prior = float(np.mean([family.predictive_entropy(prior, x) for x in targets]))
    h_post = 0.0
    for yj, wj in zip(y, w):
        if wj <= 0.0:
            continue
        post = family.posterior(prior, yj, u)   # yj may be a vector
        h_post += wj * float(np.mean(
            [family.predictive_entropy(post, x) for x in targets]))
    return h_prior - h_post


def thompson_pick(family, priors, designs, rng):
    """Posterior sampling: draw one parameter per channel, exploit the best draw.

    Returns ``(channel, design)``. This is the standard bandit policy the survey
    cites; it maximises expected reward, so it concentrates on the apparently best
    channel and learns little about the others.

    The draw is reduced to one real number to rank channels by. For a complex-valued
    parameter that number is the modulus, not the real part: casting a complex draw to
    float would discard the phase and leave the policy ranking channels by an arbitrary
    projection rather than by anything a reward could depend on.
    """
    draws = []
    for prior in priors:
        th = family.sample_theta(prior, 1, rng)
        v = np.atleast_1d(np.asarray(list(th.values())[0])).ravel()[0]
        draws.append(float(np.abs(v)) if np.iscomplexobj(v) else float(v))
    k = int(np.argmax(draws))
    return k, designs[-1]


#: Criteria that are plain functions of ``(family, prior, u)``.
CRITERIA = {
    "dopt": dopt,
    "dopt-stabilised": dopt_stabilised,
    "epig": epig,
    "epistemic": epistemic,
    "total-variance": total_variance,
}
