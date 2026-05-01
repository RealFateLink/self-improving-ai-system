"""gym/pattern_manager.py — Full lifecycle management for patterns.

~200–300 lines.  STATEFUL — maintains in-memory pattern cache.

Pattern lifecycle: CANDIDATE → VALIDATED → SHARED → RETIRED / MERGED

Depends on: analytics/embedding_index (for dedup similarity checks).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

__all__ = ["PatternManager", "PatternStatus", "Pattern"]


class PatternStatus(StrEnum):
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    SHARED = "shared"
    RETIRED = "retired"
    MERGED = "merged"


# Valid promotion transitions.
_TRANSITIONS: dict[PatternStatus, set[PatternStatus]] = {
    PatternStatus.CANDIDATE: {PatternStatus.VALIDATED, PatternStatus.RETIRED},
    PatternStatus.VALIDATED: {PatternStatus.SHARED, PatternStatus.RETIRED},
    PatternStatus.SHARED: {PatternStatus.RETIRED, PatternStatus.MERGED},
}

_DEDUP_SIMILARITY_THRESHOLD = 0.92  # Embedding cosine threshold for dedup


@dataclass
class Pattern:
    """A reusable code/strategy pattern with lifecycle."""
    id: str
    skill: str
    domain: str
    track_id: str
    content: str
    status: PatternStatus = PatternStatus.CANDIDATE
    times_applied: int = 0
    times_helped: int = 0
    created_at: float = field(default_factory=time.time)
    retired_reason: str = ""
    merged_into: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PatternManager:
    """Manages the full lifecycle of strategy patterns.

    Patterns start as CANDIDATE, are promoted through VALIDATED and SHARED,
    and can be RETIRED or MERGED.

    Dependencies:
      - embedding_index: for duplicate detection via similarity.
      - ledger (optional): for persistent storage.
    """

    embedding_index: Any = None  # analytics/EmbeddingIndex
    ledger: Any = None           # Layer 2 Ledger
    dedup_threshold: float = _DEDUP_SIMILARITY_THRESHOLD

    # In-memory cache: pattern_id → Pattern
    _cache: dict[str, Pattern] = field(default_factory=dict)

    # ── Public API — Retrieval ───────────────────────────────────────────────

    def get_patterns(
        self,
        skill: str,
        domain: str,
        track_id: str | None = None,
    ) -> list[Pattern]:
        """Track-filtered pattern lookup.

        Args:
            skill: Skill tag to filter on.
            domain: Domain tag.
            track_id: Optional track filter. None returns all tracks.

        Returns:
            Matching patterns sorted by effectiveness descending.
        """
        results = [
            p for p in self._cache.values()
            if p.skill == skill
            and p.domain == domain
            and p.status not in (PatternStatus.RETIRED, PatternStatus.MERGED)
            and (track_id is None or p.track_id == track_id)
        ]
        results.sort(key=lambda p: self.compute_pattern_effectiveness(p.id), reverse=True)
        return results

    def get_patterns_multi(
        self,
        skills: list[str],
        domains: list[str],
        limit: int = 20,
    ) -> list[Pattern]:
        """Compound queries across multiple skills/domains.

        Returns up to ``limit`` patterns matching any skill × domain pair.
        """
        skill_set = set(skills)
        domain_set = set(domains)
        results = [
            p for p in self._cache.values()
            if p.skill in skill_set
            and p.domain in domain_set
            and p.status not in (PatternStatus.RETIRED, PatternStatus.MERGED)
        ]
        results.sort(key=lambda p: self.compute_pattern_effectiveness(p.id), reverse=True)
        return results[:limit]

    def get_patterns_by_status(
        self,
        status: PatternStatus,
        track_id: str | None = None,
    ) -> list[Pattern]:
        """Lifecycle queries — all patterns in a given status."""
        return [
            p for p in self._cache.values()
            if p.status == status
            and (track_id is None or p.track_id == track_id)
        ]

    def get_unassessed_patterns(
        self,
        track_id: str | None = None,
        min_applications: int = 3,
    ) -> list[Pattern]:
        """For cross-track transfer scanning.

        Returns VALIDATED patterns that have been applied enough times
        but haven't been shared yet.
        """
        return [
            p for p in self._cache.values()
            if p.status == PatternStatus.VALIDATED
            and p.times_applied >= min_applications
            and (track_id is None or p.track_id == track_id)
        ]

    # ── Public API — Mutation ────────────────────────────────────────────────

    def add_pattern(self, pattern: Pattern) -> Pattern | None:
        """Add a pattern with dedup via embedding similarity.

        Returns the pattern if accepted, or None if duplicate detected.
        Starts as CANDIDATE.
        """
        # Dedup check via embedding similarity.
        if self.embedding_index is not None:
            novelty = self.embedding_index.check_novelty(
                pattern.content, pattern.track_id, {}
            )
            # If novelty check returns a result with low track-local score, reject.
            if isinstance(novelty, dict):
                track_local = novelty.get("track_local", 1.0)
                if track_local < (1.0 - self.dedup_threshold):
                    return None

        if not pattern.id:
            pattern.id = str(uuid.uuid4())
        pattern.status = PatternStatus.CANDIDATE
        self._cache[pattern.id] = pattern
        return pattern

    def promote_pattern(self, pattern_id: str, new_status: PatternStatus) -> bool:
        """Advance a pattern through its lifecycle.

        Only valid transitions:
          CANDIDATE → VALIDATED → SHARED
          Any active state → RETIRED

        Returns True if promotion succeeded.
        """
        pattern = self._cache.get(pattern_id)
        if pattern is None:
            return False

        allowed = _TRANSITIONS.get(pattern.status, set())
        if new_status not in allowed:
            return False

        pattern.status = new_status
        return True

    def retire_pattern(self, pattern_id: str, reason: str) -> bool:
        """Mark a pattern as RETIRED with reason."""
        pattern = self._cache.get(pattern_id)
        if pattern is None:
            return False
        if pattern.status in (PatternStatus.RETIRED, PatternStatus.MERGED):
            return False
        pattern.status = PatternStatus.RETIRED
        pattern.retired_reason = reason
        return True

    def merge_patterns(
        self,
        source_ids: list[str],
        target_id: str,
    ) -> bool:
        """Merge overlapping patterns into target.

        Source patterns are marked MERGED with pointer to target.
        Target accumulates combined application counts.
        """
        target = self._cache.get(target_id)
        if target is None:
            return False

        for sid in source_ids:
            source = self._cache.get(sid)
            if source is None or source.id == target_id:
                continue
            # Transfer stats.
            target.times_applied += source.times_applied
            target.times_helped += source.times_helped
            # Mark source as merged.
            source.status = PatternStatus.MERGED
            source.merged_into = target_id

        return True

    # ── Public API — Analytics ───────────────────────────────────────────────

    def compute_pattern_effectiveness(self, pattern_id: str) -> float:
        """Algorithm: times_helped / times_applied.

        Returns 0.0 if no applications.
        """
        pattern = self._cache.get(pattern_id)
        if pattern is None or pattern.times_applied == 0:
            return 0.0
        return pattern.times_helped / pattern.times_applied

    def record_application(
        self,
        pattern_id: str,
        helped: bool,
    ) -> None:
        """Record that a pattern was applied and whether it helped."""
        pattern = self._cache.get(pattern_id)
        if pattern is None:
            return
        pattern.times_applied += 1
        if helped:
            pattern.times_helped += 1

    # ── Cache management ─────────────────────────────────────────────────────

    def reload(self) -> None:
        """Re-cache all patterns from database."""
        if self.ledger is None:
            return
        self._cache.clear()
        # In production, this would query the ledger for all pattern records
        # and rebuild the in-memory cache.
        records = self.ledger.query("patterns", {})
        if isinstance(records, list):
            for rec in records:
                p = Pattern(
                    id=rec.get("id", str(uuid.uuid4())),
                    skill=rec.get("skill", ""),
                    domain=rec.get("domain", ""),
                    track_id=rec.get("track_id", ""),
                    content=rec.get("content", ""),
                    status=PatternStatus(rec.get("status", "candidate")),
                    times_applied=rec.get("times_applied", 0),
                    times_helped=rec.get("times_helped", 0),
                    created_at=rec.get("created_at", 0.0),
                    retired_reason=rec.get("retired_reason", ""),
                    merged_into=rec.get("merged_into"),
                    metadata=rec.get("metadata", {}),
                )
                self._cache[p.id] = p

    @property
    def count(self) -> int:
        """Total patterns in cache (all statuses)."""
        return len(self._cache)

    @property
    def active_count(self) -> int:
        """Patterns not retired or merged."""
        return sum(
            1 for p in self._cache.values()
            if p.status not in (PatternStatus.RETIRED, PatternStatus.MERGED)
        )
