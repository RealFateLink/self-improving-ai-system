"""predictor.py — Creates and calibrates prediction rules.

Failure submodule 5.  Supports stale-rule retirement
(rules below 0.30 confidence after 2000+ cycles are deactivated).
Consumes both full and lightweight failure-analysis outputs.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["Predictor"]

_STALE_CONFIDENCE_THRESHOLD = 0.30
_STALE_CYCLE_THRESHOLD = 2000


@dataclass
class PredictionRule:
    """A rule for predicting failure likelihood."""
    rule_id: str
    condition: str
    predicted_outcome: str
    confidence: float
    created_at_cycle: int
    last_triggered_cycle: int
    times_triggered: int = 0
    times_correct: int = 0
    active: bool = True

    @property
    def accuracy(self) -> float:
        if self.times_triggered == 0:
            return 0.5  # Neutral prior.
        return self.times_correct / self.times_triggered

    @property
    def is_stale(self) -> bool:
        """Rule is stale if confidence < threshold after sufficient cycles."""
        return (
            self.confidence < _STALE_CONFIDENCE_THRESHOLD
            and self.times_triggered >= 10
        )


@dataclass
class Predictor:
    """Creates and calibrates prediction rules from failure patterns.

    Retirement policy: rules below 0.30 confidence after 2000+ cycles
    are deactivated.

    Dependencies:
      - embedding_index (Layer 3): for rule similarity (dedup)
    """

    embedding_index: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    _rules: list[PredictionRule] = field(default_factory=list)

    def predict(
        self,
        candidates: list[Any],
        verifications: list[Any],
        task: Any,
    ) -> list[dict[str, Any]]:
        """Create or update prediction rules from failure data.

        Returns list of rule update dicts.
        """
        updates = []

        # Check existing rules against this failure.
        for rule in self._rules:
            if not rule.active:
                continue
            if self._rule_applies(rule, task, candidates):
                # Rule triggered.
                actual_failed = any(
                    not getattr(v, "all_passed", False) for v in verifications
                )
                predicted_fail = rule.predicted_outcome == "fail"
                correct = actual_failed == predicted_fail

                rule.times_triggered += 1
                if correct:
                    rule.times_correct += 1
                rule.confidence = rule.accuracy
                rule.last_triggered_cycle = self.config.get("current_cycle", 0)

                updates.append({
                    "rule_id": rule.rule_id,
                    "triggered": True,
                    "correct": correct,
                    "new_confidence": rule.confidence,
                })

        # Create new rules from failure patterns.
        new_rules = self._extract_rules(candidates, verifications, task)
        for rule in new_rules:
            if not self._is_duplicate(rule):
                self._rules.append(rule)
                updates.append({
                    "rule_id": rule.rule_id,
                    "created": True,
                    "condition": rule.condition,
                    "confidence": rule.confidence,
                })

        return updates

    def retire_stale_rules(self, current_cycle: int) -> list[str]:
        """Deactivate stale rules.

        Called on cadence by Layer 5 (every 500 cycles).
        Rules below 0.30 confidence after 2000+ cycles are retired.
        """
        retired = []
        for rule in self._rules:
            if not rule.active:
                continue
            age = current_cycle - rule.created_at_cycle
            if age >= _STALE_CYCLE_THRESHOLD and rule.is_stale:
                rule.active = False
                retired.append(rule.rule_id)
        return retired

    def get_active_rules(self) -> list[PredictionRule]:
        """Return all active prediction rules."""
        return [r for r in self._rules if r.active]

    def get_predictions(self, task: Any) -> list[dict[str, Any]]:
        """Get predictions for a task from active rules."""
        predictions = []
        for rule in self._rules:
            if not rule.active:
                continue
            if self._rule_applies_to_task(rule, task):
                predictions.append({
                    "rule_id": rule.rule_id,
                    "predicted_outcome": rule.predicted_outcome,
                    "confidence": rule.confidence,
                    "condition": rule.condition,
                })
        return predictions

    def _extract_rules(
        self,
        candidates: list[Any],
        verifications: list[Any],
        task: Any,
    ) -> list[PredictionRule]:
        """Extract new prediction rules from failure patterns."""
        rules = []
        domain = getattr(task, "domain", "")
        difficulty = getattr(task, "difficulty", "")
        current_cycle = self.config.get("current_cycle", 0)

        verify_map = {getattr(v, "candidate_id", ""): v for v in verifications}
        for candidate in candidates:
            cid = getattr(candidate, "candidate_id", "")
            v = verify_map.get(cid)
            if v and not getattr(v, "all_passed", False):
                condition = f"domain={domain},difficulty={difficulty}"
                rules.append(PredictionRule(
                    rule_id=str(uuid.uuid4()),
                    condition=condition,
                    predicted_outcome="fail",
                    confidence=0.5,
                    created_at_cycle=current_cycle,
                    last_triggered_cycle=current_cycle,
                    times_triggered=1,
                    times_correct=1,
                ))
                break  # One rule per failure pattern per cycle.

        return rules

    def _rule_applies(
        self,
        rule: PredictionRule,
        task: Any,
        candidates: list[Any],
    ) -> bool:
        """Check if a rule's condition matches the current context."""
        return self._rule_applies_to_task(rule, task)

    def _rule_applies_to_task(self, rule: PredictionRule, task: Any) -> bool:
        """Check if a rule applies to a specific task."""
        condition_parts = dict(
            p.split("=", 1) for p in rule.condition.split(",") if "=" in p
        )
        domain = getattr(task, "domain", "")
        difficulty = getattr(task, "difficulty", "")

        if "domain" in condition_parts and condition_parts["domain"] != domain:
            return False
        if "difficulty" in condition_parts and condition_parts["difficulty"] != difficulty:
            return False
        return True

    def _is_duplicate(self, new_rule: PredictionRule) -> bool:
        """Check if a similar rule already exists."""
        for existing in self._rules:
            if existing.condition == new_rule.condition and existing.active:
                return True
        return False
