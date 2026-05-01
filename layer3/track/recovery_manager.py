"""track/recovery_manager.py — Track-aware crash recovery with graduation session handling.

~155–235 lines.  POLICY — evaluates crashes, restores sessions, cleans up stale state.

Recovery actions: RETRY | SKIP_TRACK | PAUSE

CRITICAL: INTERRUPTED graduation sessions do NOT increment failure streaks,
consume graduation attempts, or reduce exam confidence.  Tracked separately
under exam_reliability.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

__all__ = ["RecoveryManager", "RecoveryAction"]


class RecoveryAction(StrEnum):
    RETRY = "retry"
    SKIP_TRACK = "skip_track"
    PAUSE = "pause"


@dataclass(frozen=True)
class RecoveryRecommendation:
    """Structured recovery recommendation."""
    action: RecoveryAction
    reason: str
    track_id: str
    detail: dict[str, Any] = field(default_factory=dict)


# ── Configuration ────────────────────────────────────────────────────────────
_CRASH_PAUSE_THRESHOLD = 5        # Consecutive crashes before auto-pause
_TRANSIENT_RETRY_MAX = 3          # Max retries for transient failures
_STALE_SESSION_CYCLES = 100       # Cycles before session considered stale


@dataclass
class RecoveryManager:
    """Track-aware crash recovery and session cleanup.

    Dependencies:
      - graduation_monitor: for graduation session restoration
      - track_performance_tracker: for crash counts and health
    """

    graduation_monitor: Any = None
    performance_tracker: Any = None
    crash_threshold: int = _CRASH_PAUSE_THRESHOLD
    transient_retry_max: int = _TRANSIENT_RETRY_MAX
    stale_session_cycles: int = _STALE_SESSION_CYCLES

    # Track → transient failure count
    _transient_counts: dict[str, int] = field(default_factory=dict)

    # ── Public API ───────────────────────────────────────────────────────────

    def evaluate_track_crash(
        self,
        track_id: str,
        count: int | None = None,
        threshold: int | None = None,
    ) -> bool:
        """Should this track auto-pause?

        Args:
            track_id: Track to evaluate.
            count: Override crash count (default: query performance tracker).
            threshold: Override threshold (default: self.crash_threshold).

        Returns:
            True if the track should be auto-paused.
        """
        effective_threshold = threshold or self.crash_threshold

        if count is not None:
            return count >= effective_threshold

        if self.performance_tracker:
            return self.performance_tracker.check_crash_threshold(track_id)

        return False

    def restore_graduation_session(
        self,
        track_id: str,
        gate: str,
    ) -> dict[str, Any]:
        """On restart: find GraduationSession and decide action.

        INTERRUPTED sessions: resume remaining tasks OR cancel if crash count
        exceeds threshold.
        """
        if self.graduation_monitor is None:
            return {
                "action": "no_monitor",
                "track_id": track_id,
                "gate": gate,
            }

        # Find session for this track/gate.
        sessions = self.graduation_monitor._sessions.get(track_id, [])
        active_session = None
        for s in reversed(sessions):
            if s.gate == gate and s.status.value in ("in_progress", "interrupted"):
                active_session = s
                break

        if active_session is None:
            return {
                "action": "no_session",
                "track_id": track_id,
                "gate": gate,
            }

        # Check if crash count exceeds threshold.
        should_pause = self.evaluate_track_crash(track_id)

        if active_session.status.value == "interrupted":
            if should_pause:
                # Cancel — too many crashes.
                self.graduation_monitor.interrupt_session(track_id, active_session.session_id)
                return {
                    "action": "cancelled",
                    "reason": "crash_threshold_exceeded",
                    "session_id": active_session.session_id,
                    "track_id": track_id,
                    "gate": gate,
                }
            else:
                # Resume remaining tasks.
                remaining = active_session.tasks_total - active_session.tasks_completed
                return {
                    "action": "resume",
                    "session_id": active_session.session_id,
                    "remaining_tasks": remaining,
                    "track_id": track_id,
                    "gate": gate,
                }

        # Session is in_progress — mark as interrupted for now.
        self.graduation_monitor.interrupt_session(track_id, active_session.session_id)
        return {
            "action": "interrupted",
            "session_id": active_session.session_id,
            "track_id": track_id,
            "gate": gate,
            "note": "Session interrupted — does NOT count as failure.",
        }

    def recommend_recovery_action(
        self,
        crash_context: dict[str, Any],
    ) -> RecoveryRecommendation:
        """Determine recovery action based on crash context.

        Returns one of:
          RETRY   (transient failure)
          SKIP_TRACK (persistent failure)
          PAUSE   (threshold exceeded)
        """
        track_id = crash_context.get("track_id", "unknown")
        error_type = crash_context.get("error_type", "unknown")
        consecutive = crash_context.get("consecutive_crashes", 0)

        # Threshold exceeded → PAUSE.
        if consecutive >= self.crash_threshold:
            return RecoveryRecommendation(
                action=RecoveryAction.PAUSE,
                reason=f"Consecutive crashes ({consecutive}) exceeded threshold ({self.crash_threshold}).",
                track_id=track_id,
                detail={
                    "consecutive_crashes": consecutive,
                    "threshold": self.crash_threshold,
                    "suggested_resume": "After sandbox fix or strategy change.",
                },
            )

        # Transient failures → RETRY (up to max).
        transient_types = {"timeout", "network_error", "sandbox_transient", "oom"}
        if error_type in transient_types:
            count = self._transient_counts.get(track_id, 0) + 1
            self._transient_counts[track_id] = count

            if count <= self.transient_retry_max:
                return RecoveryRecommendation(
                    action=RecoveryAction.RETRY,
                    reason=f"Transient failure ({error_type}), retry {count}/{self.transient_retry_max}.",
                    track_id=track_id,
                    detail={"retry_count": count, "error_type": error_type},
                )
            else:
                # Exhausted retries → SKIP_TRACK.
                self._transient_counts[track_id] = 0
                return RecoveryRecommendation(
                    action=RecoveryAction.SKIP_TRACK,
                    reason=f"Transient failure persists after {self.transient_retry_max} retries.",
                    track_id=track_id,
                    detail={"error_type": error_type},
                )

        # Persistent failure → SKIP_TRACK.
        return RecoveryRecommendation(
            action=RecoveryAction.SKIP_TRACK,
            reason=f"Persistent failure ({error_type}). Skipping track.",
            track_id=track_id,
            detail={"error_type": error_type, "consecutive_crashes": consecutive},
        )

    def cleanup_stale_sessions(self, current_cycle: int) -> list[dict[str, Any]]:
        """On startup: cancel expired generation/graduation sessions.

        Release reserved budget for cancelled sessions.
        """
        cleaned: list[dict[str, Any]] = []

        # Clean graduation sessions.
        if self.graduation_monitor:
            for track_id, sessions in self.graduation_monitor._sessions.items():
                for s in sessions:
                    if s.status.value == "in_progress":
                        # Check if stale.
                        age = current_cycle - getattr(s, "started_at_cycle", current_cycle)
                        if age > self.stale_session_cycles:
                            self.graduation_monitor.interrupt_session(track_id, s.session_id)
                            cleaned.append({
                                "type": "graduation",
                                "track_id": track_id,
                                "session_id": s.session_id,
                                "action": "cancelled_stale",
                            })

        return cleaned

    def reset_transient_counts(self, track_id: str) -> None:
        """Reset transient failure counter after successful cycle."""
        self._transient_counts[track_id] = 0

    def get_recovery_status(self, track_id: str) -> dict[str, Any]:
        """Get current recovery state for a track."""
        return {
            "track_id": track_id,
            "transient_retries": self._transient_counts.get(track_id, 0),
            "should_pause": self.evaluate_track_crash(track_id),
        }
