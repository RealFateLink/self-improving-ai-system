"""scoring/interface.py — Pure scoring interface and helper functions.

~60–80 lines.  PURE / stateless — no multi-track changes from original.
Re-exports the ScorerProtocol and provides utility functions for score
computation, per-location capping, and candidate measurement assembly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

__all__ = [
    "ScorerProtocol",
    "compute_optimization_score",
    "apply_per_location_cap",
    "build_candidate_measurements",
]


@runtime_checkable
class ScorerProtocol(Protocol):
    """Protocol every scorer implementation must satisfy."""

    def score_full(
        self,
        measurements: dict[str, float],
        cycle: int,
        track_id: Optional[str] = None,
    ) -> float:
        """Compute a full composite score from raw measurements."""
        ...

    def get_current_weights(
        self,
        cycle: int,
        track_id: Optional[str] = None,
    ) -> dict[str, float]:
        """Return the active weight vector for the given cycle."""
        ...


def compute_optimization_score(
    measurements: dict[str, float],
    weights: dict[str, float],
) -> float:
    """Weighted linear combination of measurements.

    Returns a float in [0.0, 1.0].  Unknown measurement keys are ignored;
    missing weights default to 0.0.
    """
    total = 0.0
    weight_sum = 0.0
    for key, w in weights.items():
        if key in measurements:
            total += w * measurements[key]
            weight_sum += abs(w)
    if weight_sum == 0.0:
        return 0.0
    return max(0.0, min(1.0, total / weight_sum))


def apply_per_location_cap(
    scores: dict[str, float],
    cap: float = 1.0,
) -> dict[str, float]:
    """Cap each score entry to *cap* (default 1.0)."""
    return {k: min(v, cap) for k, v in scores.items()}


def build_candidate_measurements(
    test_pass_rate: float,
    code_quality: float = 0.0,
    runtime_efficiency: float = 0.0,
    readability: float = 0.0,
    novelty: float = 0.0,
    complexity_penalty: float = 0.0,
    pattern_adherence: float = 0.0,
    edge_case_coverage: float = 0.0,
    semantic_quality: float = 0.0,
    optimization_score: float = 0.0,
) -> dict[str, float]:
    """Assemble the standard 10-measurement vector for a candidate."""
    return {
        "w1_test_pass_rate": test_pass_rate,
        "w2_code_quality": code_quality,
        "w3_runtime_efficiency": runtime_efficiency,
        "w4_readability": readability,
        "w5_novelty": novelty,
        "w6_complexity_penalty": complexity_penalty,
        "w7_pattern_adherence": pattern_adherence,
        "w8_edge_case_coverage": edge_case_coverage,
        "w9_semantic_quality": semantic_quality,
        "w10_optimization_score": optimization_score,
    }
