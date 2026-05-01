"""scoring/linear_scorer.py — 10-weight linear scorer with w10 ramp.

~215–300 lines.  STATEFUL — caches latest strategy snapshot weights.

Weight override resolution pipeline (STRICT order):
    1. Config defaults
    2. Latest strategy snapshot
    3. w10 ramp + w1 inverse adjustment
    4. Track deltas if enabled (future — no-op when disabled)
    5. Validation pass
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..scoring.interface import ScorerProtocol, compute_optimization_score

__all__ = ["LinearScorer"]

# Default weights (must sum close to 1.0 before w10 ramp)
_DEFAULT_WEIGHTS: dict[str, float] = {
    "w1_test_pass_rate": 0.35,
    "w2_code_quality": 0.10,
    "w3_runtime_efficiency": 0.10,
    "w4_readability": 0.08,
    "w5_novelty": 0.05,
    "w6_complexity_penalty": 0.05,
    "w7_pattern_adherence": 0.07,
    "w8_edge_case_coverage": 0.08,
    "w9_semantic_quality": 0.07,
    "w10_optimization_score": 0.05,
}

# Weight validation ranges
_WEIGHT_RANGES: dict[str, tuple[float, float]] = {
    "w1_test_pass_rate": (0.15, 0.50),
    "w2_code_quality": (0.03, 0.25),
    "w3_runtime_efficiency": (0.03, 0.25),
    "w4_readability": (0.02, 0.20),
    "w5_novelty": (0.00, 0.15),
    "w6_complexity_penalty": (0.00, 0.15),
    "w7_pattern_adherence": (0.02, 0.20),
    "w8_edge_case_coverage": (0.02, 0.20),
    "w9_semantic_quality": (0.02, 0.20),
    "w10_optimization_score": (0.00, 0.25),
}

# w10 ramp configuration
_W10_RAMP_START_CYCLE = 500
_W10_RAMP_END_CYCLE = 2000
_W10_RAMP_MIN = 0.05
_W10_RAMP_MAX = 0.15


@dataclass
class LinearScorer:
    """10-weight linear formula scorer with w10 ramp and future track-weight override hook.

    Implements :class:`ScorerProtocol`.  Maintains a mutable strategy-snapshot
    cache that is updated whenever the strategy layer publishes new weights.
    """

    config_weights: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_WEIGHTS))
    strategy_weights: Optional[dict[str, float]] = None
    enable_track_overrides: bool = False
    _track_deltas: dict[str, dict[str, float]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Public API — ScorerProtocol
    # ------------------------------------------------------------------

    def score_full(
        self,
        measurements: dict[str, float],
        cycle: int,
        track_id: Optional[str] = None,
    ) -> float:
        """Compute full composite score using current weight vector."""
        weights = self.get_current_weights(cycle, track_id)
        return compute_optimization_score(measurements, weights)

    def get_current_weights(
        self,
        cycle: int,
        track_id: Optional[str] = None,
    ) -> dict[str, float]:
        """Weight resolution pipeline (strict order):

        1. Config defaults
        2. Latest strategy snapshot overrides
        3. w10 ramp + w1 inverse adjustment
        4. Track deltas if enabled (future)
        5. Validation pass
        """
        # Step 1 — start from config defaults
        weights = dict(self.config_weights)

        # Step 2 — apply strategy snapshot if available
        if self.strategy_weights:
            for key, val in self.strategy_weights.items():
                if key in weights:
                    weights[key] = val

        # Step 3 — w10 ramp + w1 inverse adjustment
        weights = self._apply_w10_ramp(weights, cycle)

        # Step 4 — track deltas (future, no-op when disabled)
        if self.enable_track_overrides and track_id:
            weights = self._apply_track_deltas(track_id, weights)

        # Step 5 — validation pass
        weights = self._validate_weight_bundle(weights)

        return weights

    # ------------------------------------------------------------------
    # Strategy integration
    # ------------------------------------------------------------------

    def update_strategy_weights(self, new_weights: dict[str, float]) -> None:
        """Called by the strategy layer when a new weight snapshot is published."""
        self.strategy_weights = dict(new_weights)

    def set_track_deltas(self, track_id: str, deltas: dict[str, float]) -> None:
        """Set per-track weight deltas (bounded, not raw replacements)."""
        self._track_deltas[track_id] = dict(deltas)

    # ------------------------------------------------------------------
    # Private pipeline stages
    # ------------------------------------------------------------------

    def _apply_w10_ramp(
        self, weights: dict[str, float], cycle: int
    ) -> dict[str, float]:
        """Apply w10 ramp: linearly increase w10 from min to max across the
        ramp window.  w1 is inversely adjusted to preserve total weight sum."""
        if cycle < _W10_RAMP_START_CYCLE:
            return weights

        progress = min(
            1.0,
            (cycle - _W10_RAMP_START_CYCLE)
            / max(1, _W10_RAMP_END_CYCLE - _W10_RAMP_START_CYCLE),
        )
        target_w10 = _W10_RAMP_MIN + progress * (_W10_RAMP_MAX - _W10_RAMP_MIN)
        old_w10 = weights.get("w10_optimization_score", _W10_RAMP_MIN)
        delta = target_w10 - old_w10

        weights["w10_optimization_score"] = target_w10
        # Inverse adjustment on w1 to keep sum stable
        weights["w1_test_pass_rate"] = max(
            _WEIGHT_RANGES["w1_test_pass_rate"][0],
            weights.get("w1_test_pass_rate", 0.35) - delta,
        )
        return weights

    def _apply_track_deltas(
        self, track_id: str, weights: dict[str, float]
    ) -> dict[str, float]:
        """Apply bounded per-track deltas.  Deltas are additive and clamped
        to the per-weight validation range.  No-op when disabled or no deltas
        registered for *track_id*."""
        deltas = self._track_deltas.get(track_id)
        if not deltas:
            return weights

        for key, delta in deltas.items():
            if key in weights and key in _WEIGHT_RANGES:
                lo, hi = _WEIGHT_RANGES[key]
                weights[key] = max(lo, min(hi, weights[key] + delta))
        return weights

    def _validate_weight_bundle(
        self, weights: dict[str, float]
    ) -> dict[str, float]:
        """Clamp every weight to its allowed range.  Also ensure all 10
        standard keys are present (fill from defaults if missing)."""
        for key, (lo, hi) in _WEIGHT_RANGES.items():
            if key not in weights:
                weights[key] = _DEFAULT_WEIGHTS.get(key, 0.0)
            weights[key] = max(lo, min(hi, weights[key]))
        return weights

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_weight_ranges(self) -> dict[str, tuple[float, float]]:
        """Return the validation ranges for inspection."""
        return dict(_WEIGHT_RANGES)

    def get_ramp_progress(self, cycle: int) -> float:
        """Return the w10 ramp progress [0.0, 1.0]."""
        if cycle < _W10_RAMP_START_CYCLE:
            return 0.0
        return min(
            1.0,
            (cycle - _W10_RAMP_START_CYCLE)
            / max(1, _W10_RAMP_END_CYCLE - _W10_RAMP_START_CYCLE),
        )
