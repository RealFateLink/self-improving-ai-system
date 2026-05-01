"""analytics/self_model_builder.py — Assembles SelfModel with confidence metadata.

~215–305 lines.  DATA — queries Layer 2 for all metrics.
Cross-track conclusions carry separate confidence values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["SelfModelBuilder", "SelfModelResult"]


@dataclass(frozen=True)
class ConfidenceMetadata:
    """Confidence scores for various SelfModel sections."""

    track_health_confidence: float = 0.0
    transfer_effectiveness_confidence: float = 0.0
    readiness_confidence: float = 0.0
    generation_quality_confidence: float = 0.0


@dataclass(frozen=True)
class SelfModelResult:
    """Built SelfModel with metadata."""

    model_id: str
    cycle_range: tuple[int, int]
    entity_id: str

    # Per-track performance summaries
    per_track_performance: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Cross-track transfer rate + confidence
    cross_track_transfer_rate: float = 0.0
    cross_track_confidence: float = 0.0

    # Pending readiness for inactive tracks
    pending_readiness: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Per-track generation capability scores
    task_gen_scores: dict[str, float] = field(default_factory=dict)

    # Overall confidence
    confidence: ConfidenceMetadata = field(default_factory=ConfidenceMetadata)

    # Flags for insufficient data
    insufficient_data_flags: list[str] = field(default_factory=list)
    cross_track_insufficient_flags: list[str] = field(default_factory=list)


class SelfModelBuilder:
    """Assembles SelfModel with confidence metadata for cross-track conclusions.

    Queries the Ledger for all relevant metrics and produces a comprehensive
    self-assessment that Layer 4 MetaLearner can reason about.
    """

    def __init__(self, ledger: Any) -> None:
        self._ledger = ledger

    def build(
        self,
        cycle_range: tuple[int, int],
        entity_id: str = "MAIN",
    ) -> SelfModelResult:
        """Main entry — build the complete SelfModel."""
        import uuid

        model_id = f"sm_{uuid.uuid4().hex[:12]}"

        per_track = self._compute_per_track_performance(cycle_range, entity_id)
        transfer_rate, transfer_conf = self._compute_cross_track_rate(cycle_range)
        pending = self._compute_pending_readiness()
        gen_scores = self._compute_task_gen_scores()
        confidence = self._compute_confidence_metadata(
            per_track, transfer_conf, pending, gen_scores
        )

        result = SelfModelResult(
            model_id=model_id,
            cycle_range=cycle_range,
            entity_id=entity_id,
            per_track_performance=per_track,
            cross_track_transfer_rate=transfer_rate,
            cross_track_confidence=transfer_conf,
            pending_readiness=pending,
            task_gen_scores=gen_scores,
            confidence=confidence,
        )

        # Flag insufficient data
        result = self._identify_cross_track_insufficient_data(result)
        return result

    # ------------------------------------------------------------------
    # Internal computation methods
    # ------------------------------------------------------------------

    def _compute_per_track_performance(
        self, cycle_range: tuple[int, int], entity_id: str
    ) -> dict[str, dict[str, Any]]:
        """Read all track performances from Ledger."""
        result: dict[str, dict[str, Any]] = {}
        tracks_result = self._ledger.get_all_track_definitions()
        if tracks_result.is_err():
            return result

        for td in tracks_result.unwrap():
            track_id = td.get("track_id", "")
            perf_result = self._ledger.get_track_performance(track_id)
            if perf_result.is_ok() and perf_result.value:
                perf = perf_result.value
                result[track_id] = {
                    "pass_rate": perf.get("pass_rate", 0.0),
                    "trend": perf.get("trend", "stable"),
                    "health_score": perf.get("health_score", 0.0),
                    "cycles_completed": perf.get("cycles_completed", 0),
                    "current_f_level": perf.get("current_f_level", "f1"),
                    "stagnation_cycles": perf.get("stagnation_cycles", 0),
                }
        return result

    def _compute_cross_track_rate(
        self, cycle_range: tuple[int, int]
    ) -> tuple[float, float]:
        """Transfer success rate with confidence value."""
        # Query cross-track insights from Ledger
        query_result = self._ledger.query(
            "cross_track_insights", limit=500
        )
        if query_result.is_err():
            return 0.0, 0.0

        insights = query_result.unwrap()
        if not insights:
            return 0.0, 0.0

        successes = sum(1 for i in insights if i.get("success", False))
        total = len(insights)
        rate = successes / total if total > 0 else 0.0

        # Confidence based on sample size
        confidence = min(1.0, total / 50.0)  # Full confidence at 50 transfers
        return rate, confidence

    def _compute_pending_readiness(self) -> dict[str, dict[str, Any]]:
        """Latest readiness assessments for inactive tracks."""
        result: dict[str, dict[str, Any]] = {}
        tracks_result = self._ledger.get_all_track_definitions()
        if tracks_result.is_err():
            return result

        for td in tracks_result.unwrap():
            status = td.get("status", "inactive")
            if status in ("inactive", "preparing"):
                track_id = td.get("track_id", "")
                result[track_id] = {
                    "status": status,
                    "prerequisites_met": td.get("prerequisites_met", False),
                    "estimated_readiness": td.get("estimated_readiness", "unknown"),
                }
        return result

    def _compute_task_gen_scores(self) -> dict[str, float]:
        """Per-track generation capability scores."""
        result: dict[str, float] = {}
        tracks_result = self._ledger.get_all_track_definitions()
        if tracks_result.is_err():
            return result

        for td in tracks_result.unwrap():
            track_id = td.get("track_id", "")
            cap_result = self._ledger.get_task_generation_capability(track_id)
            if cap_result.is_ok() and cap_result.value:
                cap = cap_result.value
                result[track_id] = cap.get("acceptance_rate", 0.0)
        return result

    def _compute_confidence_metadata(
        self,
        per_track: dict[str, dict[str, Any]],
        transfer_conf: float,
        pending: dict[str, dict[str, Any]],
        gen_scores: dict[str, float],
    ) -> ConfidenceMetadata:
        """Produce per-section confidence scores."""
        # Track health confidence: based on min cycles across active tracks
        min_cycles = min(
            (t.get("cycles_completed", 0) for t in per_track.values()),
            default=0,
        )
        track_health_conf = min(1.0, min_cycles / 200.0)

        # Readiness confidence: based on data availability
        readiness_conf = min(1.0, len(pending) / 5.0) if pending else 0.0

        # Generation quality: based on track coverage
        gen_conf = min(1.0, len(gen_scores) / max(1, len(per_track))) if per_track else 0.0

        return ConfidenceMetadata(
            track_health_confidence=track_health_conf,
            transfer_effectiveness_confidence=transfer_conf,
            readiness_confidence=readiness_conf,
            generation_quality_confidence=gen_conf,
        )

    def _identify_cross_track_insufficient_data(
        self, model: SelfModelResult
    ) -> SelfModelResult:
        """Flag sparse cross-track conclusions separately from general
        insufficient data.

        This is an important distinction: cross-track data sparsity is
        different from per-track data sparsity.
        """
        flags: list[str] = []
        cross_flags: list[str] = []

        for track_id, perf in model.per_track_performance.items():
            if perf.get("cycles_completed", 0) < 50:
                flags.append(f"insufficient_data:{track_id}")

        if model.cross_track_confidence < 0.3:
            cross_flags.append("cross_track_transfer:low_confidence")

        # Count active track pairs with transfer data
        active_tracks = list(model.per_track_performance.keys())
        if len(active_tracks) >= 2 and model.cross_track_transfer_rate == 0.0:
            cross_flags.append("cross_track_transfer:no_data")

        # Return a new result with flags populated
        return SelfModelResult(
            model_id=model.model_id,
            cycle_range=model.cycle_range,
            entity_id=model.entity_id,
            per_track_performance=model.per_track_performance,
            cross_track_transfer_rate=model.cross_track_transfer_rate,
            cross_track_confidence=model.cross_track_confidence,
            pending_readiness=model.pending_readiness,
            task_gen_scores=model.task_gen_scores,
            confidence=model.confidence,
            insufficient_data_flags=flags,
            cross_track_insufficient_flags=cross_flags,
        )
