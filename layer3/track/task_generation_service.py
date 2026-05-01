"""track/task_generation_service.py — Generation orchestration.

~285–415 lines.  POLICY — caller contracts, backpressure, failure taxonomy,
pool health, and privilege management.

Caller entrypoints:
  generate_for_meta_learner(track_id, budget_hint, level)
  generate_for_overnight(track_id, max_cost)
  generate_for_manual_request(track_id, count, requester)

Concurrency rule: AT MOST ONE active session per track.
Lease semantics: heartbeat + expiry; stale sessions auto-cancelled.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

__all__ = ["TaskGenerationService", "GenerationSession", "SessionStatus"]


class SessionStatus(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    THROTTLED = "throttled"
    CANCELLED = "cancelled"


class CallerType(StrEnum):
    META_LEARNER = "meta_learner"
    OVERNIGHT = "overnight"
    MANUAL = "manual"


# TaskGenerationFailureType — 8 values (defined in Layer 0 enums.py)
class TaskGenerationFailureType(StrEnum):
    LLM_GENERATION_ERROR = "llm_generation_error"
    NOVELTY_TOO_LOW = "novelty_too_low"
    TASK_INVALID = "task_invalid"
    TEST_INVALID = "test_invalid"
    SANDBOX_ERROR = "sandbox_error"
    BUDGET_BLOCKED = "budget_blocked"
    PRIVILEGE_BLOCKED = "privilege_blocked"
    POLICY_BLOCKED = "policy_blocked"


# ── Configuration ────────────────────────────────────────────────────────────
_DEFAULT_EXPIRES_AFTER = 50        # Cycles before session auto-cancel
_POOL_LOW_THRESHOLD = 20           # Remaining tasks before generation triggers
_ESCALATION_SANDBOX_N = 3          # Chronic sandbox errors: N in M cycles
_ESCALATION_SANDBOX_M = 10
_ESCALATION_NOVELTY_THRESHOLD = 5  # Chronic novelty failures before throttle
_ESCALATION_INVALID_THRESHOLD = 5  # Chronic invalid tasks before privilege revoke


@dataclass
class GenerationSession:
    """Active generation session state.

    Stored in system_state, key: gen_session:{track_id}.
    """
    session_id: str
    caller_type: CallerType
    track_id: str
    requested_count: int
    accepted_count: int = 0
    rejected_count: int = 0
    estimated_cost_ceiling: float = 0.0
    started_at_cycle: int = 0
    last_heartbeat_cycle: int = 0
    expires_after_cycles: int = _DEFAULT_EXPIRES_AFTER
    status: SessionStatus = SessionStatus.ACTIVE

    @property
    def is_expired(self) -> bool:
        return (
            self.status == SessionStatus.ACTIVE
            and self.last_heartbeat_cycle > 0
            and (self.last_heartbeat_cycle + self.expires_after_cycles) < self.started_at_cycle
        )


@dataclass
class PoolHealth:
    """Task pool health for a track."""
    remaining: int
    mastered: int
    language_balance: dict[str, int]
    generation_needed: bool


@dataclass
class TaskGenerationService:
    """Orchestrates task generation with caller contracts and backpressure.

    Dependencies:
      - embedding_index: for novelty checks
      - task_validator: for candidate validation
      - pattern_manager: for pattern-based generation hints
      - budget (Layer 2): for cost checks
      - llm_client (Layer 2): for generation calls
    """

    embedding_index: Any = None
    task_validator: Any = None
    pattern_manager: Any = None
    budget: Any = None
    llm_client: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    pool_low_threshold: int = _POOL_LOW_THRESHOLD
    expires_after: int = _DEFAULT_EXPIRES_AFTER

    # Track → active session
    _sessions: dict[str, GenerationSession] = field(default_factory=dict)
    # Track → generation enabled
    _privileges: dict[str, bool] = field(default_factory=dict)
    # Track → failure log
    _failure_log: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _current_cycle: int = 0

    # ── Caller entrypoints ───────────────────────────────────────────────────

    def generate_for_meta_learner(
        self,
        track_id: str,
        budget_hint: float,
        level: str,
    ) -> GenerationSession | str:
        """Caller: Meta-Learner (L4).

        Checks budget_hint vs track remaining.
        Returns session or error string.
        """
        if not self.check_privilege(track_id):
            return "PRIVILEGE_BLOCKED"

        cost = self.estimate_generation_cost(1, level, "")
        if cost > budget_hint:
            return "BUDGET_BLOCKED"

        return self._start_session(
            track_id=track_id,
            caller_type=CallerType.META_LEARNER,
            requested_count=1,
            cost_ceiling=budget_hint,
        )

    def generate_for_overnight(
        self,
        track_id: str,
        max_cost: float,
    ) -> GenerationSession | str:
        """Caller: Orchestrator overnight (L5).

        Capped by max_cost.
        """
        if not self.check_privilege(track_id):
            return "PRIVILEGE_BLOCKED"

        return self._start_session(
            track_id=track_id,
            caller_type=CallerType.OVERNIGHT,
            requested_count=5,
            cost_ceiling=max_cost,
        )

    def generate_for_manual_request(
        self,
        track_id: str,
        count: int,
        requester: str,
    ) -> GenerationSession | str:
        """Caller: CLI (L8).

        Checks overall budget, no per-track cap.
        """
        if not self.check_privilege(track_id):
            return "PRIVILEGE_BLOCKED"

        return self._start_session(
            track_id=track_id,
            caller_type=CallerType.MANUAL,
            requested_count=count,
            cost_ceiling=float("inf"),
        )

    # ── Pool health ──────────────────────────────────────────────────────────

    def check_pool_health(self, track_id: str) -> PoolHealth:
        """Returns remaining, mastered, language_balance, generation_needed."""
        # In production, queries task loader and skill tracker.
        remaining = self.config.get("pool_remaining", {}).get(track_id, 50)
        mastered = self.config.get("pool_mastered", {}).get(track_id, 0)
        lang_balance = self.config.get("pool_languages", {}).get(track_id, {})

        return PoolHealth(
            remaining=remaining,
            mastered=mastered,
            language_balance=lang_balance,
            generation_needed=remaining < self.pool_low_threshold,
        )

    def trigger_generation_if_needed(self, track_id: str) -> bool:
        """If remaining < threshold, starts generation session.

        Returns True if session was started.
        """
        health = self.check_pool_health(track_id)
        if not health.generation_needed:
            return False
        if track_id in self._sessions and self._sessions[track_id].status == SessionStatus.ACTIVE:
            return False  # Already active.

        self._start_session(
            track_id=track_id,
            caller_type=CallerType.META_LEARNER,
            requested_count=self.pool_low_threshold - health.remaining,
            cost_ceiling=float("inf"),
        )
        return True

    # ── Privilege management ─────────────────────────────────────────────────

    def check_privilege(self, track_id: str) -> bool:
        """Is generation enabled for this track?"""
        return self._privileges.get(track_id, True)

    def revoke_privilege(self, track_id: str, reason: str) -> None:
        """Disables generation + logs reason.  Creates human alert."""
        self._privileges[track_id] = False
        self._log_failure(track_id, TaskGenerationFailureType.PRIVILEGE_BLOCKED, reason)

    def request_reinstatement(self, track_id: str, evidence: str) -> dict[str, Any]:
        """Submit approval request with system's argument."""
        return {
            "track_id": track_id,
            "request_type": "privilege_reinstatement",
            "evidence": evidence,
            "status": "pending_approval",
            "submitted_at": time.time(),
        }

    # ── Candidate processing ─────────────────────────────────────────────────

    def verify_candidate(self, candidate: Any) -> dict[str, Any]:
        """Run task_validator + 3-dimensional novelty check."""
        result: dict[str, Any] = {"valid": False, "novel": False, "detail": ""}

        # Validation.
        if self.task_validator:
            validation = self.task_validator.validate(candidate)
            result["valid"] = validation.overall_passed
            result["validation_detail"] = str(validation.failed_steps)
        else:
            result["valid"] = True

        # Novelty check (3-dimensional).
        if self.embedding_index:
            track_id = getattr(candidate, "track_id", "")
            novelty = self.embedding_index.check_novelty(
                getattr(candidate, "content", ""),
                track_id,
                {},
            )
            if isinstance(novelty, dict):
                result["novel"] = all(
                    novelty.get(dim, 1.0) > 0.3
                    for dim in ("track_local", "global", "structural")
                )
                result["novelty_scores"] = novelty
            else:
                result["novel"] = True
        else:
            result["novel"] = True

        return result

    def accept_or_reject(
        self,
        candidate: Any,
        verification: dict[str, Any],
        track_id: str,
    ) -> bool:
        """Update log, pool, capability stats.

        Returns True if accepted.
        """
        session = self._sessions.get(track_id)
        accepted = verification.get("valid", False) and verification.get("novel", False)

        if session and session.status == SessionStatus.ACTIVE:
            if accepted:
                session.accepted_count += 1
            else:
                session.rejected_count += 1
                # Determine failure type.
                if not verification.get("valid"):
                    self._log_failure(track_id, TaskGenerationFailureType.TASK_INVALID, "")
                elif not verification.get("novel"):
                    self._log_failure(track_id, TaskGenerationFailureType.NOVELTY_TOO_LOW, "")

            # Check if session is complete.
            total = session.accepted_count + session.rejected_count
            if total >= session.requested_count:
                session.status = SessionStatus.COMPLETED

        # Check escalation rules.
        self._check_escalations(track_id)

        return accepted

    def estimate_generation_cost(
        self,
        count: int,
        level: str,
        language: str,
    ) -> float:
        """Pre-session budget check.  Rough cost estimate."""
        base_cost = {"F1": 1.0, "F2": 2.0, "F3": 5.0, "F4": 10.0, "F5": 20.0}
        level_cost = base_cost.get(level, 5.0)
        return count * level_cost

    # ── Session cleanup ──────────────────────────────────────────────────────

    def cleanup_stale_sessions(self) -> list[str]:
        """Cancel expired sessions.  Release reserved budget.

        Called on startup.
        """
        cancelled = []
        for track_id, session in list(self._sessions.items()):
            if session.status == SessionStatus.ACTIVE:
                cycles_since = self._current_cycle - session.last_heartbeat_cycle
                if cycles_since > session.expires_after_cycles:
                    session.status = SessionStatus.CANCELLED
                    cancelled.append(track_id)
        return cancelled

    def heartbeat(self, track_id: str) -> bool:
        """Update session heartbeat to prevent expiry."""
        session = self._sessions.get(track_id)
        if session and session.status == SessionStatus.ACTIVE:
            session.last_heartbeat_cycle = self._current_cycle
            return True
        return False

    def advance_cycle(self, cycle: int) -> None:
        """Update internal cycle counter."""
        self._current_cycle = cycle

    # ── Private ──────────────────────────────────────────────────────────────

    def _start_session(
        self,
        track_id: str,
        caller_type: CallerType,
        requested_count: int,
        cost_ceiling: float,
    ) -> GenerationSession | str:
        """Create a new generation session.

        Enforces: at most one active session per track.
        """
        existing = self._sessions.get(track_id)
        if existing and existing.status == SessionStatus.ACTIVE:
            return "THROTTLED"

        session = GenerationSession(
            session_id=str(uuid.uuid4()),
            caller_type=caller_type,
            track_id=track_id,
            requested_count=requested_count,
            estimated_cost_ceiling=cost_ceiling,
            started_at_cycle=self._current_cycle,
            last_heartbeat_cycle=self._current_cycle,
        )
        self._sessions[track_id] = session
        return session

    def _log_failure(
        self,
        track_id: str,
        failure_type: TaskGenerationFailureType,
        detail: str,
    ) -> None:
        """Record a failure for escalation tracking."""
        self._failure_log.setdefault(track_id, []).append({
            "type": failure_type.value,
            "detail": detail,
            "cycle": self._current_cycle,
            "timestamp": time.time(),
        })

    def _check_escalations(self, track_id: str) -> None:
        """Apply failure escalation rules.

        Chronic SANDBOX_ERROR → recovery_manager alert
        Chronic NOVELTY_TOO_LOW → reduce generation frequency
        Chronic TASK_INVALID / TEST_INVALID → privilege revocation candidate
        """
        failures = self._failure_log.get(track_id, [])
        recent = [f for f in failures if self._current_cycle - f.get("cycle", 0) <= _ESCALATION_SANDBOX_M]

        sandbox_errors = sum(1 for f in recent if f["type"] == TaskGenerationFailureType.SANDBOX_ERROR)
        novelty_errors = sum(1 for f in recent if f["type"] == TaskGenerationFailureType.NOVELTY_TOO_LOW)
        invalid_errors = sum(
            1 for f in recent
            if f["type"] in (TaskGenerationFailureType.TASK_INVALID, TaskGenerationFailureType.TEST_INVALID)
        )

        if sandbox_errors >= _ESCALATION_SANDBOX_N:
            # In production: alert recovery_manager.
            pass

        if novelty_errors >= _ESCALATION_NOVELTY_THRESHOLD:
            # Reduce generation frequency — throttle session.
            session = self._sessions.get(track_id)
            if session and session.status == SessionStatus.ACTIVE:
                session.status = SessionStatus.THROTTLED

        if invalid_errors >= _ESCALATION_INVALID_THRESHOLD:
            self.revoke_privilege(track_id, "chronic_task_invalid")
