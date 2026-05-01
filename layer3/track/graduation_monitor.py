"""track/graduation_monitor.py — Graduation progress interpretation + ceiling evidence.

~165–240 lines.  POLICY — uses shared windows from track_window_utils.

GraduationSession statuses: IN_PROGRESS | COMPLETED | INTERRUPTED | CANCELLED
INTERRUPTED sessions:
  - Do NOT increment failure streaks
  - Do NOT consume graduation attempts
  - Do NOT reduce exam confidence
  - Tracked separately under exam_reliability

CRITICAL: consistency_flag is advisory — triggers inspection, not action.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

from .track_window_utils import SHORT, MEDIUM, LONG, compute_trend, compute_rolling_average

__all__ = ["GraduationMonitor", "GraduationSummary", "SessionStatus"]


class SessionStatus(StrEnum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


@dataclass
class GraduationSession:
    """A graduation exam session record.

    Stored in system_state JSON, key: grad_session:{track_id}:{gate}.
    """
    session_id: str
    track_id: str
    gate: str
    status: SessionStatus = SessionStatus.IN_PROGRESS
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    tasks_total: int = 0
    tasks_completed: int = 0
    passed: bool | None = None


@dataclass(frozen=True)
class GraduationSummary:
    """Summary of graduation progress for a track."""
    track_id: str
    pace: float              # Cycles per gate advancement (MEDIUM window)
    risk_level: str          # "low", "medium", "high"
    estimated_completion: int | None  # Estimated cycles to next gate
    streak_current: int
    streak_best: int
    streak_trend: float


# ── Config defaults ──────────────────────────────────────────────────────────
_AUTO_GRAD_TRIGGER_THRESHOLD = 0.85
_SUSTAINED_CYCLES = 50
_MAX_PAUSE_BEFORE_STREAK_RESET = 500


@dataclass
class GraduationMonitor:
    """Monitors graduation progress and assembles ceiling evidence.

    Dependencies:
      - track_window_utils (named windows)
      - track_performance_tracker (for metrics)
    """

    performance_tracker: Any = None
    auto_grad_threshold: float = _AUTO_GRAD_TRIGGER_THRESHOLD
    sustained_cycles: int = _SUSTAINED_CYCLES
    max_pause_streak_reset: int = _MAX_PAUSE_BEFORE_STREAK_RESET

    # Track → list of GraduationSession
    _sessions: dict[str, list[GraduationSession]] = field(default_factory=dict)
    # Track → consecutive passing sessions (streak)
    _streaks: dict[str, int] = field(default_factory=lambda: {})
    _best_streaks: dict[str, int] = field(default_factory=lambda: {})

    # ── Public API ───────────────────────────────────────────────────────────

    def get_graduation_summary(self, track_id: str) -> GraduationSummary:
        """Returns pace, risk_level, estimated_completion.

        Uses MEDIUM window for pace; SHORT + LONG for risk.
        """
        perf = self._get_perf(track_id)
        pass_rates = perf.pass_rates if perf else []

        # Pace: cycles per improvement unit over MEDIUM window.
        if len(pass_rates) >= 2:
            trend = compute_trend(track_id, "MEDIUM", pass_rates)
            pace = 1.0 / max(abs(trend), 1e-6)
        else:
            pace = float("inf")
            trend = 0.0

        # Risk: short-term vs long-term divergence.
        short_avg = compute_rolling_average(track_id, SHORT, pass_rates) if pass_rates else 0.0
        long_avg = compute_rolling_average(track_id, LONG, pass_rates) if pass_rates else 0.0

        if short_avg < long_avg - 0.1:
            risk = "high"
        elif short_avg < long_avg - 0.03:
            risk = "medium"
        else:
            risk = "low"

        # Estimated completion (rough).
        remaining_improvement = max(0, self.auto_grad_threshold - short_avg)
        if trend > 0 and remaining_improvement > 0:
            est = int(remaining_improvement / trend)
        else:
            est = None

        current_streak = self._streaks.get(track_id, 0)
        best_streak = self._best_streaks.get(track_id, 0)

        return GraduationSummary(
            track_id=track_id,
            pace=pace,
            risk_level=risk,
            estimated_completion=est,
            streak_current=current_streak,
            streak_best=best_streak,
            streak_trend=trend,
        )

    def should_start_exam(self, track_id: str) -> bool:
        """Check auto_graduation_trigger_threshold + sustained_cycles condition."""
        perf = self._get_perf(track_id)
        if perf is None or len(perf.pass_rates) < self.sustained_cycles:
            return False

        recent = perf.pass_rates[-self.sustained_cycles:]
        return all(r >= self.auto_grad_threshold for r in recent)

    def evaluate_streak_health(self, track_id: str) -> dict[str, Any]:
        """Returns current, best, and trend of consecutive sessions."""
        current = self._streaks.get(track_id, 0)
        best = self._best_streaks.get(track_id, 0)

        sessions = self._sessions.get(track_id, [])
        completed = [s for s in sessions if s.status == SessionStatus.COMPLETED]
        results = [1.0 if s.passed else 0.0 for s in completed]
        trend = compute_trend(track_id, "SHORT", results) if len(results) >= 2 else 0.0

        return {
            "current": current,
            "best": best,
            "trend": trend,
            "total_sessions": len(sessions),
            "completed_sessions": len(completed),
        }

    def check_pause_streak_reset(self, track_id: str, pause_duration: int) -> bool:
        """If pause > max_pause_before_streak_reset: streak resets."""
        if pause_duration > self.max_pause_streak_reset:
            self._streaks[track_id] = 0
            return True
        return False

    def assemble_ceiling_evidence(
        self,
        track_id: str,
        gate: str,
    ) -> dict[str, Any]:
        """Gather structured evidence for MetaLearner ceiling detection.

        Returns: strategies attempted, pass rate history (LONG window),
        system averages, improvement trend, time at level.
        """
        perf = self._get_perf(track_id)
        pass_rates = perf.pass_rates if perf else []

        long_history = pass_rates[-LONG:] if pass_rates else []
        trend = compute_trend(track_id, "LONG", pass_rates) if len(pass_rates) >= 2 else 0.0
        avg = sum(long_history) / len(long_history) if long_history else 0.0

        sessions = self._sessions.get(track_id, [])
        gate_sessions = [s for s in sessions if s.gate == gate]
        strategies = list({
            s.metadata.get("strategy", "unknown")
            for s in gate_sessions
            if isinstance(getattr(s, "metadata", None), dict)
        }) if gate_sessions else []

        return {
            "track_id": track_id,
            "gate": gate,
            "long_window_pass_rates": long_history[-50:],  # Summarized
            "average_pass_rate": avg,
            "improvement_trend": trend,
            "time_at_level_cycles": len(long_history),
            "strategies_attempted": strategies,
            "total_gate_sessions": len(gate_sessions),
            "exam_reliability": self.get_exam_reliability(track_id),
        }

    def get_exam_reliability(self, track_id: str) -> float:
        """Fraction of exam sessions completed without crash.

        Uses GraduationSession records.
        INTERRUPTED sessions tracked separately.
        """
        sessions = self._sessions.get(track_id, [])
        if not sessions:
            return 1.0

        completed = sum(1 for s in sessions if s.status == SessionStatus.COMPLETED)
        interrupted = sum(1 for s in sessions if s.status == SessionStatus.INTERRUPTED)
        total = completed + interrupted
        if total == 0:
            return 1.0
        return completed / total

    # ── Session management ───────────────────────────────────────────────────

    def start_session(
        self,
        track_id: str,
        gate: str,
        tasks_total: int,
    ) -> GraduationSession:
        """Create a new graduation session."""
        import uuid
        session = GraduationSession(
            session_id=str(uuid.uuid4()),
            track_id=track_id,
            gate=gate,
            tasks_total=tasks_total,
        )
        self._sessions.setdefault(track_id, []).append(session)
        return session

    def complete_session(
        self,
        track_id: str,
        session_id: str,
        passed: bool,
    ) -> None:
        """Mark a session as completed and update streaks."""
        session = self._find_session(track_id, session_id)
        if session is None:
            return
        session.status = SessionStatus.COMPLETED
        session.completed_at = time.time()
        session.passed = passed

        if passed:
            self._streaks[track_id] = self._streaks.get(track_id, 0) + 1
            self._best_streaks[track_id] = max(
                self._best_streaks.get(track_id, 0),
                self._streaks[track_id],
            )
        else:
            self._streaks[track_id] = 0

    def interrupt_session(self, track_id: str, session_id: str) -> None:
        """Mark session as INTERRUPTED.

        INTERRUPTED sessions do NOT:
          - increment failure streaks
          - consume graduation attempts
          - reduce exam confidence
        """
        session = self._find_session(track_id, session_id)
        if session is not None:
            session.status = SessionStatus.INTERRUPTED
            session.completed_at = time.time()

    def _consistency_check(
        self,
        health_score: float,
        pace: float,
    ) -> dict[str, Any] | None:
        """DIAGNOSTIC ONLY — flags when health and pace strongly disagree.

        DOES NOT drive policy.  Output is advisory/debug only.
        Triggers inspection by MetaLearner; never causes automatic changes.
        """
        if pace == float("inf"):
            return None

        # If health is high but pace is very slow, flag.
        if health_score > 0.7 and pace > 1000:
            return {
                "flag": "high_health_slow_pace",
                "advisory": "Health looks good but graduation pace is very slow.",
                "health_score": health_score,
                "pace": pace,
            }
        # If health is low but pace is fast, flag.
        if health_score < 0.3 and pace < 200:
            return {
                "flag": "low_health_fast_pace",
                "advisory": "Health is poor but graduation pace seems fast — investigate.",
                "health_score": health_score,
                "pace": pace,
            }
        return None

    # ── Internal ─────────────────────────────────────────────────────────────

    def _get_perf(self, track_id: str) -> Any:
        if self.performance_tracker is None:
            return None
        return self.performance_tracker.get_performance(track_id)

    def _find_session(self, track_id: str, session_id: str) -> GraduationSession | None:
        for s in self._sessions.get(track_id, []):
            if s.session_id == session_id:
                return s
        return None
