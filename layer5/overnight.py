"""overnight.py — Overnight session management.

~150–220 lines.

Track focus mode.  Safety constraints:
  - Stuck detector: consecutive_failures >= patience → pause
  - S4 auto-pause: any S4 severity → immediate pause
  - Cycle cap: cycles >= max_cycles → end session
  - Budget guard: budget < reserve → end session
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["OvernightSession"]

_STUCK_DETECTOR_PATIENCE = 10    # Consecutive failures before pause
_OVERNIGHT_BUDGET_RESERVE = 0.15 # Preserve 15% for daytime


@dataclass
class OvernightSession:
    """Manages overnight session lifecycle with safety constraints.

    Lifecycle:
      start_session → (is_active loop) → record_cycle_outcome → end_session

    Safety:
      - Stuck detector on consecutive failures
      - S4 auto-pause on critical severity
      - Cycle cap from budget calculation
      - Budget guard to preserve reserve
    """

    budget: Any = None  # Layer 2 budget controller
    config: dict[str, Any] = field(default_factory=dict)

    # Session state.
    _active: bool = False
    _start_time: float = 0.0
    _cycles_completed: int = 0
    _max_cycles: int = 0
    _consecutive_failures: int = 0
    _paused: bool = False
    _pause_reason: str = ""
    _total_passed: int = 0
    _total_failed: int = 0
    _incidents: list[dict[str, Any]] = field(default_factory=list)

    # Config.
    _stuck_patience: int = _STUCK_DETECTOR_PATIENCE
    _budget_reserve: float = _OVERNIGHT_BUDGET_RESERVE

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start_session(self, config: dict[str, Any]) -> None:
        """Create OvernightSession.  Compute max_cycles from budget remaining."""
        self._active = True
        self._start_time = time.time()
        self._cycles_completed = 0
        self._consecutive_failures = 0
        self._paused = False
        self._total_passed = 0
        self._total_failed = 0
        self._incidents.clear()

        # Config overrides.
        overnight_config = config.get("overnight", {})
        self._stuck_patience = overnight_config.get(
            "stuck_detector_patience_cycles", _STUCK_DETECTOR_PATIENCE
        )
        self._budget_reserve = overnight_config.get(
            "budget_reserve", _OVERNIGHT_BUDGET_RESERVE
        )

        self._max_cycles = self._compute_max_from_budget()

    def is_active(self) -> bool:
        """Check if overnight session should continue."""
        if not self._active:
            return False
        if self._paused:
            return False

        # Cycle cap.
        if self._cycles_completed >= self._max_cycles:
            self.end_session()
            return False

        # Budget guard.
        if self._is_budget_low():
            self.end_session()
            return False

        return True

    def record_cycle_outcome(
        self,
        passed: bool,
        severity: str = "normal",
    ) -> None:
        """Track cycle outcome.  Trigger safety checks."""
        self._cycles_completed += 1

        if passed:
            self._total_passed += 1
            self._consecutive_failures = 0
        else:
            self._total_failed += 1
            self._consecutive_failures += 1

        # Safety check: S4 auto-pause.
        if severity.upper() in ("S4", "CRITICAL"):
            self.pause(f"S4 severity failure during overnight (severity={severity}).")
            return

        # Safety check: Stuck detector.
        if self._consecutive_failures >= self._stuck_patience:
            self.pause(
                f"Stuck detector: {self._consecutive_failures} consecutive failures "
                f"(patience={self._stuck_patience})."
            )

    def pause(self, reason: str) -> None:
        """Pause overnight session.  Record incident alert."""
        self._paused = True
        self._pause_reason = reason
        self._incidents.append({
            "type": "pause",
            "reason": reason,
            "cycle": self._cycles_completed,
            "timestamp": time.time(),
        })

    def resume(self) -> None:
        """Resume a paused session."""
        if self._active and self._paused:
            self._paused = False
            self._pause_reason = ""
            self._consecutive_failures = 0

    def end_session(self) -> dict[str, Any]:
        """Record session stats.  Log summary."""
        self._active = False
        elapsed = time.time() - self._start_time

        stats = {
            "cycles_completed": self._cycles_completed,
            "total_passed": self._total_passed,
            "total_failed": self._total_failed,
            "pass_rate": (
                self._total_passed / max(self._cycles_completed, 1)
            ),
            "duration_seconds": elapsed,
            "max_cycles": self._max_cycles,
            "incidents": list(self._incidents),
            "ended_normally": not self._paused,
            "pause_reason": self._pause_reason,
        }

        return stats

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _compute_max_from_budget(self) -> int:
        """Algorithm: daily_budget_remaining / avg_cost_per_cycle.

        Preserves overnight_budget_reserve for daytime.
        """
        if self.budget is None:
            return 1000  # Default cap.

        try:
            remaining = getattr(self.budget, "remaining_fraction", 1.0)
            if callable(remaining):
                remaining = remaining()
            if isinstance(remaining, dict):
                remaining = remaining.get("remaining_fraction", 1.0)
        except Exception:
            remaining = 1.0

        # Reserve budget for daytime.
        available = max(0, remaining - self._budget_reserve)

        # Estimate cost per cycle.
        avg_cost = self.config.get("avg_cost_per_cycle", 0.001)
        if avg_cost <= 0:
            avg_cost = 0.001

        max_cycles = int(available / avg_cost)
        # Cap at reasonable maximum.
        return min(max_cycles, 10000)

    def _is_budget_low(self) -> bool:
        """Check if budget is below reserve threshold."""
        if self.budget is None:
            return False
        try:
            remaining = getattr(self.budget, "remaining_fraction", 1.0)
            if callable(remaining):
                remaining = remaining()
            if isinstance(remaining, dict):
                remaining = remaining.get("remaining_fraction", 1.0)
            return remaining < self._budget_reserve
        except Exception:
            return False

    @property
    def session_stats(self) -> dict[str, Any]:
        """Current session statistics."""
        return {
            "active": self._active,
            "paused": self._paused,
            "cycles_completed": self._cycles_completed,
            "max_cycles": self._max_cycles,
            "consecutive_failures": self._consecutive_failures,
            "total_passed": self._total_passed,
            "total_failed": self._total_failed,
        }
