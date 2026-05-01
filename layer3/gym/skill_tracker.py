"""gym/skill_tracker.py — Per-track skill + language tracking with 3-state cold start.

~215–310 lines.  STATEFUL — caches skill rates per track.

SkillRate.state: OBSERVED | SPARSE | UNSEEN
  - OBSERVED: enough data for reliable rate
  - SPARSE: some data, low confidence
  - UNSEEN: neutral 0.5 prior
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Optional

__all__ = ["SkillTracker", "SkillRate", "SkillState"]

_OBSERVED_THRESHOLD = 10  # Minimum observations for OBSERVED
_SPARSE_THRESHOLD = 3    # Minimum observations for SPARSE


class SkillState(StrEnum):
    OBSERVED = "observed"
    SPARSE = "sparse"
    UNSEEN = "unseen"


@dataclass
class SkillRate:
    """Pass rate for a skill with confidence state."""

    skill: str
    rate: float = 0.5  # Default neutral prior for UNSEEN
    state: SkillState = SkillState.UNSEEN
    observations: int = 0
    passes: int = 0
    track_id: Optional[str] = None

    @property
    def confidence(self) -> float:
        """Confidence in the rate estimate [0.0, 1.0]."""
        if self.state == SkillState.UNSEEN:
            return 0.0
        if self.state == SkillState.SPARSE:
            return min(0.5, self.observations / _OBSERVED_THRESHOLD)
        # OBSERVED
        return min(1.0, self.observations / 50.0)


@dataclass
class _SkillRecord:
    """Internal mutable record for tracking."""

    passes: int = 0
    total: int = 0

    @property
    def rate(self) -> float:
        if self.total == 0:
            return 0.5
        return self.passes / self.total

    @property
    def state(self) -> SkillState:
        if self.total >= _OBSERVED_THRESHOLD:
            return SkillState.OBSERVED
        if self.total >= _SPARSE_THRESHOLD:
            return SkillState.SPARSE
        return SkillState.UNSEEN


class SkillTracker:
    """Per-track skill + language tracking with 3-state cold start model."""

    def __init__(self) -> None:
        # {(track_id, skill): _SkillRecord}
        self._skill_records: dict[tuple[str, str], _SkillRecord] = {}
        # {(track_id, language): _SkillRecord}
        self._language_records: dict[tuple[str, str], _SkillRecord] = {}

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def update(
        self,
        skills: list[str],
        passed: bool,
        track_id: str,
        language: Optional[str] = None,
    ) -> None:
        """Per-track + per-language outcome recording."""
        for skill in skills:
            key = (track_id, skill)
            if key not in self._skill_records:
                self._skill_records[key] = _SkillRecord()
            rec = self._skill_records[key]
            rec.total += 1
            if passed:
                rec.passes += 1

        if language:
            lang_key = (track_id, language)
            if lang_key not in self._language_records:
                self._language_records[lang_key] = _SkillRecord()
            lang_rec = self._language_records[lang_key]
            lang_rec.total += 1
            if passed:
                lang_rec.passes += 1

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_rate(self, skill: str, track_id: Optional[str] = None) -> SkillRate:
        """Returns SkillRate with state."""
        if track_id:
            key = (track_id, skill)
            rec = self._skill_records.get(key)
            if rec:
                return SkillRate(
                    skill=skill,
                    rate=rec.rate,
                    state=rec.state,
                    observations=rec.total,
                    passes=rec.passes,
                    track_id=track_id,
                )
            return SkillRate(skill=skill, track_id=track_id)

        # Global: aggregate across all tracks
        total_passes = 0
        total_obs = 0
        for (tid, sk), rec in self._skill_records.items():
            if sk == skill:
                total_passes += rec.passes
                total_obs += rec.total

        if total_obs == 0:
            return SkillRate(skill=skill)

        agg = _SkillRecord(passes=total_passes, total=total_obs)
        return SkillRate(
            skill=skill,
            rate=agg.rate,
            state=agg.state,
            observations=agg.total,
            passes=agg.passes,
        )

    def get_weakest(
        self, n: int = 10, track_id: Optional[str] = None, exploration_mode: bool = False
    ) -> list[SkillRate]:
        """Confidence-aware ranking: observed weaknesses outrank unknowns
        UNLESS exploration_mode requests discovery.

        Algorithm: sort by expected weakness AND confidence.
        A skill with 10 obs at 30% outranks UNSEEN at 50% default.
        """
        rates: dict[str, SkillRate] = {}
        for (tid, skill), rec in self._skill_records.items():
            if track_id and tid != track_id:
                continue
            if skill not in rates:
                rates[skill] = self.get_rate(skill, track_id)

        all_rates = list(rates.values())

        if exploration_mode:
            # Exploration: prioritize UNSEEN, then SPARSE, then lowest OBSERVED
            def _explore_key(r: SkillRate) -> tuple[int, float]:
                state_order = {SkillState.UNSEEN: 0, SkillState.SPARSE: 1, SkillState.OBSERVED: 2}
                return (state_order.get(r.state, 3), r.rate)

            all_rates.sort(key=_explore_key)
        else:
            # Normal: observed weaknesses outrank unknowns
            def _weakness_key(r: SkillRate) -> tuple[float, int]:
                # Lower rate + higher confidence = more interesting
                if r.state == SkillState.OBSERVED:
                    return (r.rate, 0)  # Best: observed weakness
                if r.state == SkillState.SPARSE:
                    return (r.rate + 0.1, 1)  # Mild penalty for low confidence
                return (0.5 + 0.2, 2)  # UNSEEN: neutral + large penalty

            all_rates.sort(key=_weakness_key)

        return all_rates[:n]

    def get_language_rate(
        self, language: str, track_id: Optional[str] = None
    ) -> SkillRate:
        """Language proficiency used by readiness evaluation."""
        if track_id:
            key = (track_id, language)
            rec = self._language_records.get(key)
            if rec:
                return SkillRate(
                    skill=language, rate=rec.rate, state=rec.state,
                    observations=rec.total, passes=rec.passes, track_id=track_id,
                )
            return SkillRate(skill=language, track_id=track_id)

        # Global
        total_p, total_o = 0, 0
        for (tid, lang), rec in self._language_records.items():
            if lang == language:
                total_p += rec.passes
                total_o += rec.total
        if total_o == 0:
            return SkillRate(skill=language)
        agg = _SkillRecord(passes=total_p, total=total_o)
        return SkillRate(skill=language, rate=agg.rate, state=agg.state,
                         observations=agg.total, passes=agg.passes)

    def get_weakest_languages(self, n: int = 5) -> list[SkillRate]:
        """For MetaLearner use: weakest languages across all tracks."""
        lang_rates: dict[str, SkillRate] = {}
        for (tid, lang), rec in self._language_records.items():
            if lang not in lang_rates:
                lang_rates[lang] = self.get_language_rate(lang)
        sorted_rates = sorted(lang_rates.values(), key=lambda r: r.rate)
        return sorted_rates[:n]

    def get_all_skills(self, track_id: Optional[str] = None) -> list[str]:
        """Return all known skill names."""
        skills = set()
        for (tid, skill) in self._skill_records:
            if track_id is None or tid == track_id:
                skills.add(skill)
        return sorted(skills)
