"""Baseline acquisition estimators that do not assume an analytic predictive."""

from .nested_mc import eig_nested_mc, maxent_score_mc

__all__ = ["eig_nested_mc", "maxent_score_mc"]
