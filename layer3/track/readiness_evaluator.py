"""track/readiness_evaluator.py — Multi-source readiness producing 4-mode operational policy.

~135–200 lines.  POLICY — queries multiple sources, emits mode + constraints.

ReadinessMode: FULL | DEGRADED_LOW_COST | MAINTENANCE_ONLY | BLOCKED

Queries 6 sources:
  1. Prerequisites (pass rates vs threshold)
  2. Languages (required language proficiency)
  3. Budget (headroom check)
  4. Sandbox (required type available)
  5. Task pool (enough unmastered tasks)
  6. Activation cooldown
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["ReadinessEvaluator", "ReadinessAssessment"]

# ── Readiness mode strings (match Layer 0 enums.py ReadinessMode) ────────────
_FULL = "FULL"
_DEGRADED = "DEGRADED_LOW_COST"
_MAINTENANCE = "MAINTENANCE_ONLY"
_BLOCKED = "BLOCKED"

# ── Thresholds ───────────────────────────────────────────────────────────────
_PREREQ_PASS_RATE = 0.60       # Minimum prerequisite pass rate
_LANG_PROFICIENCY = 0.40       # Minimum language proficiency score
_BUDGET_LOW_THRESHOLD = 0.10   # Budget remaining fraction for DEGRADED
_BUDGET_EMPTY_THRESHOLD = 0.02 # Budget remaining fraction for BLOCKED
_POOL_MODERATE_THRESHOLD = 20  # Task count for MAINTENANCE_ONLY trigger
_POOL_VERY_LOW_THRESHOLD = 5   # Task count for hard constraint
_COOLDOWN_CYCLES = 10          # Minimum cycles between activation events


@dataclass(frozen=True)
class ReadinessAssessment:
    """Output of readiness evaluation for a single track."""
    track_id: str
    mode: str  # ReadinessMode value
    recommended_constraints: dict[str, Any]
    source_results: dict[str, dict[str, Any]]

    @property
    def is_operational(self) -> bool:
        return self.mode != _BLOCKED


@dataclass
class ReadinessEvaluator:
    """Evaluates per-track readiness across 6 dimensions.

    Dependencies:
      - skill_tracker: for language proficiency
      - track_performance_tracker: for per-track metrics
      - budget (Layer 2): for budget headroom
      - sandbox (Layer 2): for sandbox availability
      - task_loader (gym): for pool counts
    """

    skill_tracker: Any = None
    performance_tracker: Any = None
    budget: Any = None
    sandbox: Any = None
    task_loader: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    # ── Public API ───────────────────────────────────────────────────────────

    def assess_readiness(self, track_id: str) -> ReadinessAssessment:
        """Query 6 sources and determine operational mode + constraints.

        Returns:
            ReadinessAssessment with mode and recommended_constraints.
        """
        sources: dict[str, dict[str, Any]] = {}

        sources["prerequisites"] = self._evaluate_prerequisites(track_id)
        sources["languages"] = self._evaluate_languages(track_id)
        sources["budget"] = self._evaluate_budget()
        sources["sandbox"] = self._evaluate_sandbox(track_id)
        sources["pool"] = self._evaluate_pool(track_id)
        sources["cooldown"] = self._evaluate_cooldown(track_id)

        mode = self._determine_mode(sources)
        constraints = self._build_constraints(mode, sources)

        return ReadinessAssessment(
            track_id=track_id,
            mode=mode,
            recommended_constraints=constraints,
            source_results=sources,
        )

    # ── Source evaluators ────────────────────────────────────────────────────

    def _evaluate_prerequisites(self, track_id: str) -> dict[str, Any]:
        """Check prerequisite pass rates vs threshold."""
        if self.performance_tracker is None:
            return {"ok": True, "reason": "no_tracker", "rate": 1.0}

        perf = self.performance_tracker.get_performance(track_id)
        if perf is None or not perf.pass_rates:
            return {"ok": True, "reason": "no_data", "rate": 1.0}

        recent = perf.pass_rates[-100:]
        avg = sum(recent) / len(recent) if recent else 0.0
        return {
            "ok": avg >= _PREREQ_PASS_RATE,
            "rate": avg,
            "reason": "" if avg >= _PREREQ_PASS_RATE else "below_threshold",
        }

    def _evaluate_languages(self, track_id: str) -> dict[str, Any]:
        """Check required language proficiency.

        Handles require_all_languages flag from config.
        """
        if self.skill_tracker is None:
            return {"ok": True, "reason": "no_tracker"}

        require_all = self.config.get("require_all_languages", False)
        track_languages = self.config.get("track_languages", {}).get(track_id, [])

        if not track_languages:
            return {"ok": True, "reason": "no_language_requirements"}

        results: dict[str, float] = {}
        for lang in track_languages:
            rate = self.skill_tracker.get_language_rate(lang, track_id)
            score = getattr(rate, "rate", 0.5) if rate else 0.5
            results[lang] = score

        if require_all:
            ok = all(s >= _LANG_PROFICIENCY for s in results.values())
        else:
            ok = any(s >= _LANG_PROFICIENCY for s in results.values())

        return {
            "ok": ok,
            "scores": results,
            "reason": "" if ok else "language_proficiency_low",
        }

    def _evaluate_budget(self) -> dict[str, Any]:
        """Budget headroom check."""
        if self.budget is None:
            return {"ok": True, "remaining_fraction": 1.0, "reason": "no_budget"}

        remaining = getattr(self.budget, "remaining_fraction", 1.0)
        if callable(remaining):
            remaining = remaining()
        if isinstance(remaining, dict):
            remaining = remaining.get("remaining_fraction", 1.0)

        return {
            "ok": remaining > _BUDGET_EMPTY_THRESHOLD,
            "remaining_fraction": remaining,
            "low": remaining <= _BUDGET_LOW_THRESHOLD,
            "reason": "budget_exhausted" if remaining <= _BUDGET_EMPTY_THRESHOLD else "",
        }

    def _evaluate_sandbox(self, track_id: str) -> dict[str, Any]:
        """Check if required sandbox type is available."""
        if self.sandbox is None:
            return {"ok": True, "reason": "no_sandbox_manager"}

        required_type = self.config.get("track_sandbox_types", {}).get(track_id, "default")
        available = getattr(self.sandbox, "is_available", lambda t: True)
        ok = available(required_type) if callable(available) else True

        return {
            "ok": ok,
            "required_type": required_type,
            "reason": "" if ok else "sandbox_unavailable",
        }

    def _evaluate_pool(self, track_id: str) -> dict[str, Any]:
        """Check if enough unmastered tasks are available."""
        if self.task_loader is None:
            return {"ok": True, "count": 999, "reason": "no_loader"}

        try:
            tasks = self.task_loader.get_tasks_for_track(track_id, level=None)
            count = len(tasks) if tasks else 0
        except Exception:
            count = 0

        return {
            "ok": count >= _POOL_VERY_LOW_THRESHOLD,
            "count": count,
            "moderate": count < _POOL_MODERATE_THRESHOLD,
            "very_low": count < _POOL_VERY_LOW_THRESHOLD,
            "reason": "pool_depleted" if count < _POOL_VERY_LOW_THRESHOLD else "",
        }

    def _evaluate_cooldown(self, track_id: str) -> dict[str, Any]:
        """Check activation cooldown — minimum cycles between activation events."""
        # Cooldown state would be tracked externally; this is a placeholder check.
        cycles_since_activation = self.config.get(
            "cycles_since_activation", {}
        ).get(track_id, _COOLDOWN_CYCLES + 1)

        ok = cycles_since_activation >= _COOLDOWN_CYCLES
        return {
            "ok": ok,
            "cycles_since": cycles_since_activation,
            "reason": "" if ok else "activation_cooldown",
        }

    # ── Mode determination ───────────────────────────────────────────────────

    def _determine_mode(self, sources: dict[str, dict[str, Any]]) -> str:
        """Policy rules (in strict order):
          1. Safety fail → BLOCKED
          2. Budget low + pool moderate → DEGRADED_LOW_COST
          3. Pool very low → MAINTENANCE_ONLY
          4. Else → FULL
        """
        # Rule 1: Any safety-critical failure → BLOCKED.
        sandbox_ok = sources.get("sandbox", {}).get("ok", True)
        cooldown_ok = sources.get("cooldown", {}).get("ok", True)
        budget_ok = sources.get("budget", {}).get("ok", True)

        if not sandbox_ok or not cooldown_ok or not budget_ok:
            if not budget_ok:
                return _BLOCKED
            if not sandbox_ok:
                return _BLOCKED

        # Rule 2: Budget low + pool moderate → DEGRADED.
        budget_low = sources.get("budget", {}).get("low", False)
        pool_moderate = sources.get("pool", {}).get("moderate", False)
        if budget_low and pool_moderate:
            return _DEGRADED

        # Rule 3: Pool very low → MAINTENANCE_ONLY.
        pool_very_low = sources.get("pool", {}).get("very_low", False)
        if pool_very_low:
            return _MAINTENANCE

        # Rule 4: Default.
        return _FULL

    def _build_constraints(
        self,
        mode: str,
        sources: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Build recommended_constraints dict based on mode."""
        constraints: dict[str, Any] = {
            "max_allocation_percent": 100,
            "allow_high_f_levels": True,
            "allow_generation": True,
            "allow_cross_track_transfer": True,
            "shadow_mode": "normal",
        }

        if mode == _DEGRADED:
            constraints["max_allocation_percent"] = 50
            constraints["allow_high_f_levels"] = False
            constraints["allow_generation"] = True
            constraints["allow_cross_track_transfer"] = False
            constraints["shadow_mode"] = "low_cost_only"

        elif mode == _MAINTENANCE:
            constraints["max_allocation_percent"] = 20
            constraints["allow_high_f_levels"] = False
            constraints["allow_generation"] = False
            constraints["allow_cross_track_transfer"] = False
            constraints["shadow_mode"] = "priority"

        elif mode == _BLOCKED:
            constraints["max_allocation_percent"] = 0
            constraints["allow_high_f_levels"] = False
            constraints["allow_generation"] = False
            constraints["allow_cross_track_transfer"] = False
            constraints["shadow_mode"] = "disabled"

        return constraints
