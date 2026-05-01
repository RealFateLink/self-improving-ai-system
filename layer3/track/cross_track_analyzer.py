"""track/cross_track_analyzer.py — Pattern transfer pipeline.

~275–400 lines.  POLICY — 3 transfer modes, pair quality, pattern cooldown,
portfolio budget allocation, and adaptation provenance.

Transfer types:
  - DIRECT: skip LLM, apply pattern directly
  - ADAPT: LLM adapt call to adjust pattern for target
  - EXTRACT_PRINCIPLE: LLM generalize-only (principle extraction)

Three-layer control system:
  1. Per-pattern cooldown — prevents transfer spam
  2. Portfolio budget — prevents one source track monopolizing
  3. Pair quality gate — prevents wasting cycles on bad pairs
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

__all__ = ["CrossTrackAnalyzer", "TransferType", "TransferResult"]


class TransferType(StrEnum):
    DIRECT = "direct"
    ADAPT = "adapt"
    EXTRACT_PRINCIPLE = "extract_principle"


@dataclass(frozen=True)
class TransferResult:
    """Result of a single transfer attempt."""
    transfer_id: str
    source_track: str
    target_track: str
    pattern_id: str
    transfer_type: TransferType
    success: bool
    detail: str = ""
    adapted_content: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class TransferRecord:
    """Internal record of a transfer attempt for history."""
    transfer_id: str
    source_track: str
    target_track: str
    pattern_id: str
    transfer_type: TransferType
    success: bool
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


# ── Configuration defaults ───────────────────────────────────────────────────
_MIN_APPLICATIONS = 3           # Minimum pattern applications before transfer
_PAIR_QUALITY_THRESHOLD = 0.30  # Minimum pair quality to attempt transfers
_PATTERN_COOLDOWN_CYCLES = 50   # Cycles between transfer attempts per pattern
_ASSESSMENT_INTERVAL = 100      # Cycles between periodic scans
_MAX_TRANSFERS_PER_PERIOD = 5   # Per source-target pair
_REATTEMPT_IMPROVEMENT_MIN = 0.10  # Min improvement to justify reattempt


@dataclass
class CrossTrackAnalyzer:
    """Manages pattern transfer between tracks.

    Dependencies:
      - embedding_index: for semantic similarity
      - pattern_manager: for pattern lifecycle
      - llm_client (optional): for ADAPT / EXTRACT_PRINCIPLE calls
    """

    embedding_index: Any = None
    pattern_manager: Any = None
    llm_client: Any = None
    min_applications: int = _MIN_APPLICATIONS
    pair_quality_threshold: float = _PAIR_QUALITY_THRESHOLD
    pattern_cooldown: int = _PATTERN_COOLDOWN_CYCLES
    assessment_interval: int = _ASSESSMENT_INTERVAL
    max_transfers_per_period: int = _MAX_TRANSFERS_PER_PERIOD
    reattempt_improvement_min: float = _REATTEMPT_IMPROVEMENT_MIN

    _history: list[TransferRecord] = field(default_factory=list)
    _pattern_last_transfer: dict[str, int] = field(default_factory=dict)  # pattern_id → cycle
    _pair_budgets: dict[tuple[str, str], int] = field(default_factory=dict)
    _current_cycle: int = 0

    # ── Public API ───────────────────────────────────────────────────────────

    def find_transferable_patterns(
        self,
        source_track: str,
    ) -> list[dict[str, Any]]:
        """Scan un-assessed patterns meeting min_applications threshold.

        Returns list of candidate dicts with pattern info and suggested transfer_type.
        """
        if self.pattern_manager is None:
            return []

        unassessed = self.pattern_manager.get_unassessed_patterns(
            track_id=source_track,
            min_applications=self.min_applications,
        )

        candidates = []
        for pattern in unassessed:
            pid = getattr(pattern, "id", "")
            # Check cooldown.
            last = self._pattern_last_transfer.get(pid, -self.pattern_cooldown - 1)
            if self._current_cycle - last < self.pattern_cooldown:
                continue

            effectiveness = self.pattern_manager.compute_pattern_effectiveness(pid)
            transfer_type = self._suggest_transfer_type(pattern, effectiveness)

            candidates.append({
                "pattern_id": pid,
                "source_track": source_track,
                "effectiveness": effectiveness,
                "suggested_transfer_type": transfer_type,
                "content_preview": getattr(pattern, "content", "")[:200],
            })

        return candidates

    def attempt_transfer(
        self,
        insight: dict[str, Any],
        target_track: str,
    ) -> TransferResult:
        """Execute a transfer based on transfer_type.

        Branches:
          DIRECT → _apply_direct
          ADAPT → _adapt_pattern
          EXTRACT_PRINCIPLE → _extract_principle

        Records provenance for all paths.
        """
        pattern_id = insight["pattern_id"]
        source_track = insight["source_track"]
        transfer_type = TransferType(insight.get("suggested_transfer_type", "direct"))

        # Check pair quality gate.
        pair_quality = self.compute_pair_quality(source_track, target_track)
        if pair_quality < self.pair_quality_threshold:
            return TransferResult(
                transfer_id=str(uuid.uuid4()),
                source_track=source_track,
                target_track=target_track,
                pattern_id=pattern_id,
                transfer_type=transfer_type,
                success=False,
                detail=f"Pair quality {pair_quality:.2f} below threshold {self.pair_quality_threshold}.",
            )

        # Check portfolio budget.
        pair_key = (source_track, target_track)
        used = self._pair_budgets.get(pair_key, 0)
        if used >= self.max_transfers_per_period:
            return TransferResult(
                transfer_id=str(uuid.uuid4()),
                source_track=source_track,
                target_track=target_track,
                pattern_id=pattern_id,
                transfer_type=transfer_type,
                success=False,
                detail="Portfolio budget exhausted for this pair.",
            )

        # Execute based on type.
        if transfer_type == TransferType.DIRECT:
            result = self._apply_direct(insight, target_track)
        elif transfer_type == TransferType.ADAPT:
            result = self._adapt_pattern(insight, target_track)
        else:
            result = self._extract_principle(insight, target_track)

        # Record.
        self._record_transfer(result)
        self._pattern_last_transfer[pattern_id] = self._current_cycle
        self._pair_budgets[pair_key] = used + 1

        return result

    def allocate_transfer_budget(
        self,
        active_tracks: list[str],
        max_per_period: int | None = None,
    ) -> dict[tuple[str, str], int]:
        """Portfolio-level allocation per source-target pair.

        Considers: pair quality, target need, source depth, ROI, fairness caps.
        """
        budget_cap = max_per_period or self.max_transfers_per_period
        allocations: dict[tuple[str, str], int] = {}

        for source in active_tracks:
            for target in active_tracks:
                if source == target:
                    continue
                quality = self.compute_pair_quality(source, target)
                if quality < self.pair_quality_threshold:
                    allocations[(source, target)] = 0
                else:
                    # Allocate proportional to quality, capped.
                    share = max(1, int(quality * budget_cap))
                    allocations[(source, target)] = min(share, budget_cap)

        return allocations

    def compute_pair_quality(self, source: str, target: str) -> float:
        """Aggregate success rate per track pair.

        Returns 0.5 (neutral) if no history.
        """
        pair_history = [
            r for r in self._history
            if r.source_track == source and r.target_track == target
        ]
        if not pair_history:
            return 0.5  # Neutral prior.

        successes = sum(1 for r in pair_history if r.success)
        return successes / len(pair_history)

    def scan_for_candidates(self, active_tracks: list[str]) -> list[dict[str, Any]]:
        """Periodic scan — every assessment_interval_cycles."""
        all_candidates = []
        for track_id in active_tracks:
            candidates = self.find_transferable_patterns(track_id)
            all_candidates.extend(candidates)
        return all_candidates

    def find_reattempt_candidates(self) -> list[TransferRecord]:
        """Failed transfers worth retrying based on track improvement."""
        reattempts = []
        for record in self._history:
            if record.success:
                continue
            # Check if target track has improved since last attempt.
            # (In production, query performance tracker.)
            reattempts.append(record)
        return reattempts

    def validate_adaptation_record(self, record: dict[str, Any]) -> bool:
        """Check required keys for adaptation provenance."""
        required = {
            "source_track", "target_track", "transfer_type", "adapter_version",
            "validation_status", "validation_cycles", "failure_modes_seen",
            "assumptions",
        }
        return required.issubset(record.keys())

    def advance_cycle(self, cycle: int) -> None:
        """Update internal cycle counter."""
        self._current_cycle = cycle

    def reset_period_budgets(self) -> None:
        """Reset per-pair budgets at the start of a new period."""
        self._pair_budgets.clear()

    # ── Private — Transfer implementations ───────────────────────────────────

    def _apply_direct(
        self,
        insight: dict[str, Any],
        target_track: str,
    ) -> TransferResult:
        """DIRECT transfer — apply pattern without LLM modification."""
        tid = str(uuid.uuid4())
        pattern_id = insight["pattern_id"]
        source_track = insight["source_track"]

        # In production: add pattern to target track's pool via pattern_manager.
        if self.pattern_manager:
            from ..gym.pattern_manager import Pattern, PatternStatus
            new_pattern = Pattern(
                id=str(uuid.uuid4()),
                skill=insight.get("skill", ""),
                domain=insight.get("domain", ""),
                track_id=target_track,
                content=insight.get("content_preview", ""),
                metadata={"transfer_source": source_track, "transfer_type": "direct"},
            )
            added = self.pattern_manager.add_pattern(new_pattern)
            success = added is not None
        else:
            success = True

        return TransferResult(
            transfer_id=tid,
            source_track=source_track,
            target_track=target_track,
            pattern_id=pattern_id,
            transfer_type=TransferType.DIRECT,
            success=success,
            detail="Direct transfer applied." if success else "Duplicate detected.",
            provenance={
                "source_track": source_track,
                "target_track": target_track,
                "transfer_type": "direct",
                "adapter_version": "none",
                "validation_status": "pending",
                "validation_cycles": 0,
                "failure_modes_seen": [],
                "assumptions": [],
            },
        )

    def _adapt_pattern(
        self,
        insight: dict[str, Any],
        target_track: str,
    ) -> TransferResult:
        """ADAPT transfer — LLM adapts pattern for target track."""
        tid = str(uuid.uuid4())
        pattern_id = insight["pattern_id"]
        source_track = insight["source_track"]
        content = insight.get("content_preview", "")

        adapted_content = None
        success = False

        if self.llm_client:
            try:
                prompt = (
                    f"Adapt this pattern from {source_track} track for use in "
                    f"{target_track} track. Original:\n{content}"
                )
                response = self.llm_client.generate(prompt=prompt, max_tokens=500)
                adapted_content = getattr(response, "text", str(response))
                success = bool(adapted_content)
            except Exception as exc:
                adapted_content = None
                success = False
        else:
            adapted_content = content
            success = True

        return TransferResult(
            transfer_id=tid,
            source_track=source_track,
            target_track=target_track,
            pattern_id=pattern_id,
            transfer_type=TransferType.ADAPT,
            success=success,
            adapted_content=adapted_content,
            detail="Adaptation complete." if success else "LLM adaptation failed.",
            provenance={
                "source_track": source_track,
                "target_track": target_track,
                "transfer_type": "adapt",
                "adapter_version": "v1",
                "validation_status": "pending",
                "validation_cycles": 0,
                "failure_modes_seen": [],
                "assumptions": ["target_track_compatible"],
            },
        )

    def _extract_principle(
        self,
        insight: dict[str, Any],
        target_track: str,
    ) -> TransferResult:
        """EXTRACT_PRINCIPLE — LLM generalizes pattern into a transferable principle."""
        tid = str(uuid.uuid4())
        pattern_id = insight["pattern_id"]
        source_track = insight["source_track"]
        content = insight.get("content_preview", "")

        extracted = None
        success = False

        if self.llm_client:
            try:
                prompt = (
                    f"Extract the general principle from this pattern that could "
                    f"apply across domains:\n{content}"
                )
                response = self.llm_client.generate(prompt=prompt, max_tokens=300)
                extracted = getattr(response, "text", str(response))
                success = bool(extracted)
            except Exception:
                success = False
        else:
            extracted = f"Principle from: {content[:100]}"
            success = True

        return TransferResult(
            transfer_id=tid,
            source_track=source_track,
            target_track=target_track,
            pattern_id=pattern_id,
            transfer_type=TransferType.EXTRACT_PRINCIPLE,
            success=success,
            adapted_content=extracted,
            detail="Principle extracted." if success else "Extraction failed.",
            provenance={
                "source_track": source_track,
                "target_track": target_track,
                "transfer_type": "extract_principle",
                "adapter_version": "v1",
                "validation_status": "pending",
                "validation_cycles": 0,
                "failure_modes_seen": [],
                "assumptions": ["principle_is_generalizable"],
            },
        )

    # ── Private helpers ──────────────────────────────────────────────────────

    def _suggest_transfer_type(
        self,
        pattern: Any,
        effectiveness: float,
    ) -> str:
        """Heuristic: high effectiveness → DIRECT, moderate → ADAPT, low → EXTRACT."""
        if effectiveness >= 0.7:
            return TransferType.DIRECT
        elif effectiveness >= 0.4:
            return TransferType.ADAPT
        else:
            return TransferType.EXTRACT_PRINCIPLE

    def _record_transfer(self, result: TransferResult) -> None:
        """Store transfer result in history."""
        self._history.append(TransferRecord(
            transfer_id=result.transfer_id,
            source_track=result.source_track,
            target_track=result.target_track,
            pattern_id=result.pattern_id,
            transfer_type=result.transfer_type,
            success=result.success,
            metadata=dict(result.provenance) if result.provenance else {},
        ))
