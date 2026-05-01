"""scoring/ — Scoring subsystem: interface, linear scorer, Bayesian weights."""
from __future__ import annotations

from .interface import ScorerProtocol, compute_optimization_score, apply_per_location_cap, build_candidate_measurements
from .linear_scorer import LinearScorer
from .bayesian_weights import BayesianWeightTracker
