"""analytics/curriculum_logger.py — Track-aware learning value with budget-adjusted cost ranking.

~130–185 lines.  STATEFUL — tracks cumulative learning values per track.

Configuration value: budget discount threshold = 30% remaining.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["CurriculumLogger"]

_BUDGET_DISCOUNT_THRESHOLD = 0.30  # 30% remaining


@dataclass
class _LearningRecord:
    """Internal record of a cycle's learning value."""

    task_id: str
    track_id: str
    learning_value: float
    passed: bool
    cycle: int = 0


class CurriculumLogger:
    """Track-aware learning value logging with budget-adjusted cost ranking.

    Records per-track learning outcomes and provides predictions for
    task selection (which tasks are likely to yield the most learning).
    """

    def __init__(self) -> None:
        self._records: list[_LearningRecord] = []
        self._per_track_records: dict[str, list[_LearningRecord]] = {}
        self._per_track_cii: dict[str, float] = {}  # Curriculum Improvement Index

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def log_cycle_outcome(
        self,
        task_id: str,
        passed: bool,
        pre_score: float,
        post_score: float,
        skills: list[str],
        track_id: str,
        cycle: int = 0,
    ) -> None:
        """Track-attributed learning value recording."""
        # Learning value = improvement in score (can be negative)
        learning_value = post_score - pre_score

        # Bonus for first-time pass
        if passed and pre_score == 0.0:
            learning_value += 0.1

        # Bonus for diverse skills
        skill_diversity_bonus = min(0.05, len(skills) * 0.01)
        learning_value += skill_diversity_bonus

        record = _LearningRecord(
            task_id=task_id,
            track_id=track_id,
            learning_value=learning_value,
            passed=passed,
            cycle=cycle,
        )
        self._records.append(record)
        self._per_track_records.setdefault(track_id, []).append(record)

        # Update CII
        self._update_cii(track_id)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_learning_value(
        self,
        task_metadata: dict[str, Any],
        skill_rates: dict[str, float],
    ) -> float:
        """Pre-selection task ranking by expected learning value.

        Higher value = more expected learning.  Considers:
          - Skill weakness (weaker skills → more learning potential)
          - Task level proximity (just above current level → best)
          - Novelty factor (unseen skills → exploration bonus)
        """
        skills = task_metadata.get("skill_tags", [])
        task_level = task_metadata.get("level_numeric", 1)

        # Skill weakness component
        weakness_sum = 0.0
        for skill in skills:
            rate = skill_rates.get(skill, 0.5)  # 0.5 default for unseen
            weakness_sum += (1.0 - rate)  # Higher weakness = higher value
        weakness_avg = weakness_sum / max(1, len(skills))

        # Level proximity bonus (tasks just above comfort zone)
        avg_rate = sum(skill_rates.values()) / max(1, len(skill_rates))
        comfort_level = max(1, int(avg_rate * 8))  # Rough F-level estimate
        level_delta = task_level - comfort_level
        if 0 <= level_delta <= 2:
            level_bonus = 0.2  # Just above: good
        elif level_delta < 0:
            level_bonus = 0.05  # Below: low value
        else:
            level_bonus = 0.1  # Far above: moderate (exploration)

        # Novelty factor
        unseen_count = sum(1 for s in skills if s not in skill_rates)
        novelty_bonus = min(0.15, unseen_count * 0.05)

        return weakness_avg + level_bonus + novelty_bonus

    def adjust_learning_value_for_cost(
        self,
        task_metadata: dict[str, Any],
        predicted_value: float,
        budget_remaining_pct: float,
    ) -> float:
        """Discount expensive tasks when budget_remaining < 30%.

        Applies a cost multiplier that reduces the effective learning value
        of high-cost tasks when budget is tight.
        """
        if budget_remaining_pct >= _BUDGET_DISCOUNT_THRESHOLD:
            return predicted_value  # No discount

        # Linear discount: at 0% remaining → 50% discount on expensive tasks
        discount_factor = budget_remaining_pct / _BUDGET_DISCOUNT_THRESHOLD
        cost_estimate = task_metadata.get("estimated_cost_usd", 0.01)
        avg_cost = 0.02  # Approximate average cost

        if cost_estimate > avg_cost:
            cost_ratio = cost_estimate / avg_cost
            penalty = (1.0 - discount_factor) * min(0.5, (cost_ratio - 1.0) * 0.25)
            return predicted_value * (1.0 - penalty)

        return predicted_value

    # ------------------------------------------------------------------
    # CII — Curriculum Improvement Index
    # ------------------------------------------------------------------

    def get_cii(self, track_id: Optional[str] = None) -> float:
        """Returns per-track or global Curriculum Improvement Index (CII).

        CII measures the recent rate of learning: higher = faster improvement.
        """
        if track_id:
            return self._per_track_cii.get(track_id, 0.0)

        # Global: average across all tracks
        if not self._per_track_cii:
            return 0.0
        return sum(self._per_track_cii.values()) / len(self._per_track_cii)

    def _update_cii(self, track_id: str) -> None:
        """Recompute CII for a track based on recent learning values."""
        records = self._per_track_records.get(track_id, [])
        if len(records) < 10:
            self._per_track_cii[track_id] = 0.0
            return

        # CII = average learning value over last 100 cycles
        recent = records[-100:]
        avg_value = sum(r.learning_value for r in recent) / len(recent)
        self._per_track_cii[track_id] = max(0.0, avg_value)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_total_records(self, track_id: Optional[str] = None) -> int:
        if track_id:
            return len(self._per_track_records.get(track_id, []))
        return len(self._records)

    def get_recent_learning_values(
        self, n: int = 50, track_id: Optional[str] = None
    ) -> list[float]:
        records = (
            self._per_track_records.get(track_id, []) if track_id else self._records
        )
        return [r.learning_value for r in records[-n:]]
