"""scoring/bayesian_weights.py — Beta-distribution weight tracking.

~200–275 lines.  STATEFUL — maintains per-weight Beta posteriors.

CRITICAL: Posterior contamination prevention — track override observations
must NEVER update core Beta distributions.  Only GLOBAL_BASELINE-tagged
observations update posteriors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["BayesianWeightTracker", "BetaDistribution", "ConvergenceInfo"]


@dataclass
class BetaDistribution:
    """Beta(alpha, beta) distribution for a single weight."""

    alpha: float = 2.0
    beta: float = 2.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    @property
    def samples(self) -> float:
        return self.alpha + self.beta - 4.0  # subtract prior

    @property
    def interval_width(self) -> float:
        """Approximate 95% credible interval width (Wilson-style)."""
        sd = math.sqrt(self.variance)
        return 4.0 * sd  # ~2 SD on each side

    @property
    def converged(self) -> bool:
        """True when the interval is narrow enough to be actionable."""
        return self.interval_width < 0.10 and self.samples >= 20.0


@dataclass
class ConvergenceInfo:
    """Per-weight convergence status for dashboard / strategy."""

    weight_id: str
    value: float
    interval_width: float
    samples: float
    converged: bool


@dataclass
class _ObservationRecord:
    """Internal record of a single observation."""

    weight_id: str
    adjustment: float
    success: bool
    context_tag: str  # "GLOBAL_BASELINE" or track-specific
    track_id: Optional[str] = None
    cycle: int = 0


@dataclass
class BayesianWeightTracker:
    """Beta distribution tracking per scoring weight.

    Global learning with attribution-safe outcome recording.

    ONLY observations tagged ``GLOBAL_BASELINE`` update core Beta
    distributions.  Track-context observations are logged separately for
    analysis (no posterior mutation).
    """

    _distributions: dict[str, BetaDistribution] = field(default_factory=dict)
    _observations: list[_ObservationRecord] = field(default_factory=list)
    _track_observations: dict[str, list[_ObservationRecord]] = field(
        default_factory=dict
    )

    _standard_weights: tuple[str, ...] = (
        "w1_test_pass_rate",
        "w2_code_quality",
        "w3_runtime_efficiency",
        "w4_readability",
        "w5_novelty",
        "w6_complexity_penalty",
        "w7_pattern_adherence",
        "w8_edge_case_coverage",
        "w9_semantic_quality",
        "w10_optimization_score",
    )

    def __post_init__(self) -> None:
        # Ensure all standard weights have distributions
        for wid in self._standard_weights:
            if wid not in self._distributions:
                self._distributions[wid] = BetaDistribution()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def record_outcome(
        self,
        weight_id: str,
        adjustment: float,
        success: bool,
        track_id: Optional[str] = None,
        context_tag: Optional[str] = None,
    ) -> None:
        """Record an observed outcome for a weight.

        Only ``GLOBAL_BASELINE``-tagged observations update the core Beta
        distributions.  Track-context observations are logged separately.
        """
        tag = context_tag or ("GLOBAL_BASELINE" if track_id is None else f"TRACK_{track_id}")

        record = _ObservationRecord(
            weight_id=weight_id,
            adjustment=adjustment,
            success=success,
            context_tag=tag,
            track_id=track_id,
        )

        # Always log the observation
        self._observations.append(record)

        # Track-specific logging
        if track_id:
            self._track_observations.setdefault(track_id, []).append(record)

        # CRITICAL: Only GLOBAL_BASELINE updates posteriors
        if tag == "GLOBAL_BASELINE":
            dist = self._distributions.get(weight_id)
            if dist is None:
                dist = BetaDistribution()
                self._distributions[weight_id] = dist

            if success:
                dist.alpha += 1.0
            else:
                dist.beta += 1.0

    def suggest_adjustment(self, weight_id: str) -> Optional[float]:
        """Evidence-based suggestion within Bayesian range.

        Returns None if insufficient data.  Otherwise returns a signed
        delta suggesting the direction and magnitude of adjustment.
        """
        dist = self._distributions.get(weight_id)
        if dist is None or dist.samples < 5.0:
            return None

        current_mean = dist.mean
        # Suggest moving toward the posterior mean
        # Scale by convergence (more converged → larger suggestion)
        confidence = min(1.0, dist.samples / 50.0)
        target = current_mean
        # Delta is distance from 0.5 (neutral), scaled by confidence
        delta = (target - 0.5) * 0.1 * confidence
        return delta

    def get_convergence_status(self) -> list[ConvergenceInfo]:
        """Per-weight convergence information."""
        result = []
        for wid in self._standard_weights:
            dist = self._distributions.get(wid, BetaDistribution())
            result.append(
                ConvergenceInfo(
                    weight_id=wid,
                    value=dist.mean,
                    interval_width=dist.interval_width,
                    samples=dist.samples,
                    converged=dist.converged,
                )
            )
        return result

    def widen_range(self, weight_id: str, factor: float = 0.5) -> None:
        """Break convergence lock when optimality shifts.

        Multiplies both alpha and beta by *factor*, preserving the mean
        but increasing variance (uncertainty).
        """
        dist = self._distributions.get(weight_id)
        if dist is None:
            return
        dist.alpha = max(1.0, dist.alpha * factor)
        dist.beta = max(1.0, dist.beta * factor)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_distribution(self, weight_id: str) -> Optional[BetaDistribution]:
        return self._distributions.get(weight_id)

    def get_observation_count(
        self, weight_id: Optional[str] = None, track_id: Optional[str] = None
    ) -> int:
        """Count observations with optional filters."""
        obs = self._observations
        if track_id:
            obs = self._track_observations.get(track_id, [])
        if weight_id:
            obs = [o for o in obs if o.weight_id == weight_id]
        return len(obs)

    def get_track_success_rate(
        self, weight_id: str, track_id: str
    ) -> Optional[float]:
        """Success rate for a weight in a specific track context.

        Returns None if no observations exist.  This is analysis-only
        and does NOT affect the core posteriors.
        """
        obs = [
            o
            for o in self._track_observations.get(track_id, [])
            if o.weight_id == weight_id
        ]
        if not obs:
            return None
        successes = sum(1 for o in obs if o.success)
        return successes / len(obs)

    def reset(self, weight_id: Optional[str] = None) -> None:
        """Reset distributions to priors.  If *weight_id* is None, reset all."""
        if weight_id:
            self._distributions[weight_id] = BetaDistribution()
        else:
            for wid in self._standard_weights:
                self._distributions[wid] = BetaDistribution()
