"""track/track_performance_tracker.py — Per-track metrics with confidence-aware health score.

~265–365 lines.  STATEFUL — maintains rolling metrics per track.

6-component health score: trend, inverse_stagnation, cost_efficiency,
agent_effectiveness, progress_toward_gate, transfer_usefulness.
Each component carries value + confidence.  Sparse data → low confidence →
deweighted (NOT zeroed).

Windows: MEDIUM (500 cycles) for trend, SHORT (100) for stagnation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .track_window_utils import SHORT, MEDIUM, LONG, compute_trend, compute_rolling_average, cycles_since_improvement

__all__ = ["TrackPerformanceTracker", "TrackPerformance", "HealthScore", "HealthComponent"]


@dataclass(frozen=True)
class HealthComponent:
    """A single health score component with confidence."""
    name: str
    value: float       # 0.0–1.0 normalized
    confidence: float  # 0.0–1.0

    @property
    def weighted_value(self) -> float:
        return self.value * self.confidence


@dataclass(frozen=True)
class HealthScore:
    """Aggregate confidence-weighted health score."""
    components: tuple[HealthComponent, ...]
    overall: float
    overall_confidence: float
    data_gaps: list[str]

    @property
    def component_dict(self) -> dict[str, HealthComponent]:
        return {c.name: c for c in self.components}


@dataclass
class TrackPerformance:
    """Current performance snapshot for a track."""
    track_id: str
    pass_rates: list[float] = field(default_factory=list)
    costs: list[float] = field(default_factory=list)
    agent_scores: list[float] = field(default_factory=list)
    gate_progress: list[float] = field(default_factory=list)
    transfer_scores: list[float] = field(default_factory=list)
    consecutive_crashes: int = 0
    warmup_remaining: int = 0
    last_updated: float = 0.0

    @property
    def total_cycles(self) -> int:
        return len(self.pass_rates)


# ── Default config ───────────────────────────────────────────────────────────
_STAGNATION_THRESHOLD = 0.01    # Minimum improvement per cycle
_WARMUP_CYCLES = 50             # Excluded from stagnation detection
_MAX_CRASHES_BEFORE_PAUSE = 5
_AUTO_GRAD_TRIGGER_THRESHOLD = 0.85
_AUTO_GRAD_SUSTAINED_CYCLES = 50


@dataclass
class TrackPerformanceTracker:
    """Tracks rolling metrics per track and computes confidence-aware health scores.

    Dependencies: track_window_utils (named constants).
    """

    stagnation_threshold: float = _STAGNATION_THRESHOLD
    warmup_cycles: int = _WARMUP_CYCLES
    max_crashes: int = _MAX_CRASHES_BEFORE_PAUSE
    auto_grad_threshold: float = _AUTO_GRAD_TRIGGER_THRESHOLD
    auto_grad_sustained: int = _AUTO_GRAD_SUSTAINED_CYCLES

    # Track ID → TrackPerformance
    _tracks: dict[str, TrackPerformance] = field(default_factory=dict)

    # ── Public API ───────────────────────────────────────────────────────────

    def record_cycle(self, track_id: str, cycle_record: dict[str, Any]) -> None:
        """Update rolling averages, trend, stagnation.  Decrement warmup counter.

        Args:
            cycle_record: Dict with keys: pass_rate, cost, agent_score,
                          gate_progress, transfer_score, crashed (bool).
        """
        perf = self._ensure_track(track_id)

        perf.pass_rates.append(cycle_record.get("pass_rate", 0.0))
        perf.costs.append(cycle_record.get("cost", 0.0))
        perf.agent_scores.append(cycle_record.get("agent_score", 0.0))
        perf.gate_progress.append(cycle_record.get("gate_progress", 0.0))
        perf.transfer_scores.append(cycle_record.get("transfer_score", 0.0))

        if cycle_record.get("crashed", False):
            perf.consecutive_crashes += 1
        else:
            perf.consecutive_crashes = 0

        if perf.warmup_remaining > 0:
            perf.warmup_remaining -= 1

        perf.last_updated = time.time()

    def get_performance(self, track_id: str) -> TrackPerformance | None:
        """Return current TrackPerformance object."""
        return self._tracks.get(track_id)

    def detect_stagnation(self, track_id: str) -> bool:
        """Check if improvement < threshold for stagnation_threshold cycles.

        Excludes warmup period.
        """
        perf = self._tracks.get(track_id)
        if perf is None or perf.warmup_remaining > 0:
            return False

        stall = cycles_since_improvement(track_id, perf.pass_rates, self.stagnation_threshold)
        return stall >= SHORT  # Uses SHORT window (100 cycles)

    def compute_health_score(self, track_id: str) -> HealthScore:
        """6-component confidence-weighted health score.

        Components:
          1. trend — MEDIUM window slope
          2. inverse_stagnation — 1 - (stall_cycles / SHORT)
          3. cost_efficiency — rolling cost trend (lower is better)
          4. agent_effectiveness — rolling agent score
          5. progress_toward_gate — latest gate progress
          6. transfer_usefulness — rolling transfer score
        """
        perf = self._tracks.get(track_id)
        data_gaps: list[str] = []

        if perf is None:
            return HealthScore(
                components=(),
                overall=0.0,
                overall_confidence=0.0,
                data_gaps=["no_data"],
            )

        components: list[HealthComponent] = []

        # 1. Trend (MEDIUM window).
        trend_val, trend_conf = self._compute_component_trend(perf)
        if trend_conf < 0.3:
            data_gaps.append("trend_sparse")
        components.append(HealthComponent("trend", trend_val, trend_conf))

        # 2. Inverse stagnation (SHORT window).
        stag_val, stag_conf = self._compute_inverse_stagnation(perf)
        if stag_conf < 0.3:
            data_gaps.append("stagnation_sparse")
        components.append(HealthComponent("inverse_stagnation", stag_val, stag_conf))

        # 3. Cost efficiency.
        cost_val, cost_conf = self._compute_cost_efficiency(perf)
        if cost_conf < 0.3:
            data_gaps.append("cost_sparse")
        components.append(HealthComponent("cost_efficiency", cost_val, cost_conf))

        # 4. Agent effectiveness.
        agent_val, agent_conf = self._compute_agent_effectiveness(perf)
        if agent_conf < 0.3:
            data_gaps.append("agent_sparse")
        components.append(HealthComponent("agent_effectiveness", agent_val, agent_conf))

        # 5. Progress toward gate.
        gate_val, gate_conf = self._compute_gate_progress(perf)
        if gate_conf < 0.3:
            data_gaps.append("gate_sparse")
        components.append(HealthComponent("progress_toward_gate", gate_val, gate_conf))

        # 6. Transfer usefulness.
        transfer_val, transfer_conf = self._compute_transfer_usefulness(perf)
        if transfer_conf < 0.3:
            data_gaps.append("transfer_sparse")
        components.append(HealthComponent("transfer_usefulness", transfer_val, transfer_conf))

        # Confidence-weighted aggregation.
        total_weight = sum(c.confidence for c in components)
        if total_weight == 0:
            overall = 0.0
            overall_conf = 0.0
        else:
            overall = sum(c.weighted_value for c in components) / total_weight
            overall_conf = total_weight / len(components)

        return HealthScore(
            components=tuple(components),
            overall=overall,
            overall_confidence=overall_conf,
            data_gaps=data_gaps,
        )

    def check_crash_threshold(self, track_id: str) -> bool:
        """Returns True if consecutive_crashes > max before auto-pause."""
        perf = self._tracks.get(track_id)
        if perf is None:
            return False
        return perf.consecutive_crashes >= self.max_crashes

    def check_auto_graduation_trigger(self, track_id: str) -> bool:
        """Returns True if pass rate sustained above gate + trigger_threshold
        for sustained_cycles count.
        """
        perf = self._tracks.get(track_id)
        if perf is None:
            return False
        if len(perf.pass_rates) < self.auto_grad_sustained:
            return False

        recent = perf.pass_rates[-self.auto_grad_sustained:]
        return all(r >= self.auto_grad_threshold for r in recent)

    def suggest_resume_condition(
        self,
        track_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """Map pause reason to structured condition + suggested_resume_cycle."""
        perf = self._tracks.get(track_id)
        current_cycle = perf.total_cycles if perf else 0

        conditions: dict[str, dict[str, Any]] = {
            "crash_threshold": {
                "condition": "consecutive_crashes == 0 after sandbox fix",
                "suggested_resume_cycle": current_cycle + 10,
                "requires": "sandbox_health_check",
            },
            "stagnation": {
                "condition": "strategy_change applied or curriculum refreshed",
                "suggested_resume_cycle": current_cycle + 100,
                "requires": "meta_learner_review",
            },
            "budget_exhausted": {
                "condition": "new budget period starts",
                "suggested_resume_cycle": current_cycle + 500,
                "requires": "budget_replenishment",
            },
            "manual_pause": {
                "condition": "manual resume command",
                "suggested_resume_cycle": None,
                "requires": "operator_action",
            },
        }

        return conditions.get(reason, {
            "condition": f"Unknown reason: {reason}",
            "suggested_resume_cycle": current_cycle + 50,
            "requires": "investigation",
        })

    # ── Private — Component computations ─────────────────────────────────────

    def _compute_component_trend(self, perf: TrackPerformance) -> tuple[float, float]:
        """Trend over MEDIUM window.  Normalized to [0, 1]."""
        if len(perf.pass_rates) < 2:
            return 0.5, 0.0
        slope = compute_trend(perf.track_id, "MEDIUM", perf.pass_rates)
        # Normalize: positive slope → > 0.5, negative → < 0.5.
        value = max(0.0, min(1.0, 0.5 + slope * 100))
        confidence = min(len(perf.pass_rates) / MEDIUM, 1.0)
        return value, confidence

    def _compute_inverse_stagnation(self, perf: TrackPerformance) -> tuple[float, float]:
        """Inverse of stagnation.  1.0 = recently improving, 0.0 = fully stagnant."""
        if perf.warmup_remaining > 0:
            return 0.5, 0.1  # Low confidence during warmup.
        stall = cycles_since_improvement(perf.track_id, perf.pass_rates, self.stagnation_threshold)
        value = max(0.0, 1.0 - stall / SHORT)
        confidence = min(len(perf.pass_rates) / SHORT, 1.0)
        return value, confidence

    def _compute_cost_efficiency(self, perf: TrackPerformance) -> tuple[float, float]:
        """Lower cost trend is better → higher value."""
        if len(perf.costs) < 2:
            return 0.5, 0.0
        avg = compute_rolling_average(perf.track_id, SHORT, perf.costs)
        # Invert: lower cost → higher score.  Assume cost range [0, 100].
        value = max(0.0, min(1.0, 1.0 - avg / 100.0))
        confidence = min(len(perf.costs) / SHORT, 1.0)
        return value, confidence

    def _compute_agent_effectiveness(self, perf: TrackPerformance) -> tuple[float, float]:
        """Rolling agent score."""
        if not perf.agent_scores:
            return 0.5, 0.0
        avg = compute_rolling_average(perf.track_id, SHORT, perf.agent_scores)
        confidence = min(len(perf.agent_scores) / SHORT, 1.0)
        return max(0.0, min(1.0, avg)), confidence

    def _compute_gate_progress(self, perf: TrackPerformance) -> tuple[float, float]:
        """Latest gate progress value."""
        if not perf.gate_progress:
            return 0.0, 0.0
        value = perf.gate_progress[-1]
        confidence = min(len(perf.gate_progress) / 10, 1.0)
        return max(0.0, min(1.0, value)), confidence

    def _compute_transfer_usefulness(self, perf: TrackPerformance) -> tuple[float, float]:
        """Rolling transfer score."""
        if not perf.transfer_scores:
            return 0.5, 0.0
        avg = compute_rolling_average(perf.track_id, MEDIUM, perf.transfer_scores)
        confidence = min(len(perf.transfer_scores) / MEDIUM, 1.0)
        return max(0.0, min(1.0, avg)), confidence

    # ── Internal ─────────────────────────────────────────────────────────────

    def _ensure_track(self, track_id: str) -> TrackPerformance:
        """Get or create TrackPerformance for a track."""
        if track_id not in self._tracks:
            self._tracks[track_id] = TrackPerformance(
                track_id=track_id,
                warmup_remaining=self.warmup_cycles,
            )
        return self._tracks[track_id]
