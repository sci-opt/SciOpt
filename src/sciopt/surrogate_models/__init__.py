"""Surrogate models used by the paper simulations."""

from sciopt.surrogate_models.cached_score import CachedScoreSurrogate
from sciopt.surrogate_models.deterministic import (
    DeterministicHead,
    DeterministicPosterior,
)
from sciopt.surrogate_models.ensemble import Ensemble, EnsemblePosterior
from sciopt.surrogate_models.gp import GP, SurrogateModel
from sciopt.surrogate_models.rf import RFPosterior, RFSurrogate
from sciopt.surrogate_models.vbll import VBLL, VBLLPosterior

__all__ = [
    "CachedScoreSurrogate",
    "DeterministicHead",
    "DeterministicPosterior",
    "Ensemble",
    "EnsemblePosterior",
    "GP",
    "RFPosterior",
    "RFSurrogate",
    "SurrogateModel",
    "VBLL",
    "VBLLPosterior",
]
