"""Active sensing from controllable predictive variance in the exponential family.

Members of the class, one per subsection of the paper's algorithms section:

    GaussianNIG   unbounded continuous  (Mechanism I, Student-t predictive)
    GammaGamma    bounded continuous    (Mechanism II, compound-gamma predictive)
    GammaPoisson  unbounded discrete    (Mechanism II, negative binomial predictive)
    BetaBinomial  bounded discrete      (Mechanism II, beta-binomial predictive)

Multivariate and matrix-variate members, showing that the perspective is not
restricted to scalar observations:

    MatrixNormalIW           matrix-variate  (Mechanism I, matrix-t predictive)
    DirichletMultinomial     multivariate    (Mechanism II, Dirichlet-multinomial)
    ComplexMatrixNormalIW    complex         (Mechanism I, complex matrix-t predictive)

Signal processing instances, whose design map, cost and physics come from an external
simulator rather than from a convenient grid:

    PlumeSurvey   emission-strength survey in a turbulent plume, exposure from OTTO
    MimoPilots    coherent channel estimation, channels from Sionna's 3GPP models
"""

from .base import Family, self_check
from .betabinom import BetaBinomial
from .complexmv import ComplexMatrixNormalIW
from .dirmult import DirichletMultinomial
from .gammagamma import GammaGamma
from .gaussian import GaussianNIG
from .matrixt import MatrixNormalIW
from .mimo import MimoPilots
from .negbinom import GammaPoisson
from .plume import PlumeSurvey

FAMILIES = {
    "unbounded-continuous": GaussianNIG,
    "bounded-continuous": GammaGamma,
    "unbounded-discrete": GammaPoisson,
    "bounded-discrete": BetaBinomial,
    "matrix-variate": MatrixNormalIW,
    "multivariate-discrete": DirichletMultinomial,
    "complex-matrix-variate": ComplexMatrixNormalIW,
    "plume-survey": PlumeSurvey,
    "mimo-pilots": MimoPilots,
}

__all__ = ["Family", "self_check", "FAMILIES", "GaussianNIG", "GammaGamma",
           "GammaPoisson", "BetaBinomial", "MatrixNormalIW",
           "DirichletMultinomial", "ComplexMatrixNormalIW",
           "PlumeSurvey", "MimoPilots"]
