"""gym/shadow_injector.py — Per-track quota accounting tied to readiness modes.

~115–160 lines.  DATA — stateless injection decisions.

Mode-aware injection:
  - FULL → normal quota
  - DEGRADED → low-cost shadows only
  - MAINTENANCE → prioritize shadows (main measurement)
  - BLOCKED → no injection
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["ShadowInjector", "QuotaStatus"]

# ── Configuration defaults ───────────────────────────────────────────────────
_DEFAULT_TARGET_RATIO = 0.15        # 15% of cycles should be shadows
_DEFAULT_ROLLING_WINDOW = 200       # Track-relative window for quota
_DEFAULT_LOW_COST_MAX = 50          # Max cost units for degraded-mode shadows
_DEFAULT_MIN_SAMPLES = 20           # Per-track minimum shadow samples (L0 config)


@dataclass
class QuotaStatus:
    """Rolling-window quota status for a track."""
    track_id: str
    target_count: int
    actual_count: int
    deficit: int
    injection_probability: float     # Boosted for under-sampled tracks

    @property
    def is_under_sampled(self) -> bool:
        return self.actual_count < self.target_count

    @property
    def completion_ratio(self) -> float:
        if self.target_count == 0:
            return 1.0
        return min(self.actual_count / self.target_count, 1.0)


@dataclass
class ShadowInjector:
    """Decides when and which shadow tasks to inject per track.

    Respects ReadinessMode to modulate injection behaviour:
      FULL           → normal quota logic
      DEGRADED       → only low-cost shadows (cost ≤ low_cost_max)
      MAINTENANCE    → shadows are the *primary* measurement; always inject
      BLOCKED        → no injection at all
    """

    target_ratio: float = _DEFAULT_TARGET_RATIO
    rolling_window: int = _DEFAULT_ROLLING_WINDOW
    low_cost_max: float = _DEFAULT_LOW_COST_MAX
    min_samples: int = _DEFAULT_MIN_SAMPLES

    # Track → list of recent shadow flags (True/False per cycle in window)
    _shadow_history: dict[str, list[bool]] = field(default_factory=dict)
    # Track → total shadow count (lifetime)
    _lifetime_counts: dict[str, int] = field(default_factory=dict)

    # ── Public API ───────────────────────────────────────────────────────────

    def should_inject(
        self,
        track_id: str,
        readiness_mode: str,
        budget_state: dict[str, Any],
    ) -> bool:
        """Mode-aware injection decision.

        Args:
            track_id: Target track.
            readiness_mode: One of FULL, DEGRADED_LOW_COST, MAINTENANCE_ONLY, BLOCKED.
            budget_state: Dict with at least ``remaining_fraction`` key.

        Returns:
            True if a shadow task should be injected this cycle.
        """
        if readiness_mode == "BLOCKED":
            return False

        if readiness_mode == "MAINTENANCE_ONLY":
            # Shadows are the primary measurement in maintenance mode.
            return True

        quota = self.get_quota_status(track_id)

        if readiness_mode == "DEGRADED_LOW_COST":
            # Only inject if under-sampled *and* budget has room.
            remaining = budget_state.get("remaining_fraction", 1.0)
            return quota.is_under_sampled and remaining > 0.10

        # FULL mode — use probability boost for under-sampled tracks.
        import random
        return random.random() < quota.injection_probability

    def select_shadow_task(
        self,
        loader: Any,
        track_id: str,
        level: str,
        max_cost: float | None = None,
    ) -> Any | None:
        """Track-filtered shadow selection with optional cost cap.

        Args:
            loader: A TaskLoader instance.
            track_id: Track to select from.
            level: Difficulty level.
            max_cost: Maximum cost in units; applied in DEGRADED mode.

        Returns:
            A task dict/object or None if no suitable shadow found.
        """
        effective_cost_cap = max_cost if max_cost is not None else float("inf")

        tasks = loader.get_tasks_for_track(track_id, level)
        if not tasks:
            return None

        # Filter by cost if cap is set.
        candidates = [
            t for t in tasks
            if getattr(t, "estimated_cost", 0) <= effective_cost_cap
        ]
        if not candidates:
            return None

        # Prefer tasks with fewer prior shadow runs for diversity.
        candidates.sort(key=lambda t: getattr(t, "shadow_run_count", 0))
        return candidates[0]

    def get_quota_status(self, track_id: str) -> QuotaStatus:
        """Rolling-window quota: target vs actual shadow count.

        Boosts injection probability for under-sampled tracks.
        """
        history = self._shadow_history.get(track_id, [])
        window = history[-self.rolling_window:]
        window_size = max(len(window), 1)

        target = int(window_size * self.target_ratio)
        actual = sum(window)
        deficit = max(target - actual, 0)

        # Probability: base target_ratio, boosted by deficit fraction.
        if target > 0 and deficit > 0:
            boost = 1.0 + (deficit / target)
            probability = min(self.target_ratio * boost, 0.95)
        else:
            probability = self.target_ratio

        return QuotaStatus(
            track_id=track_id,
            target_count=target,
            actual_count=actual,
            deficit=deficit,
            injection_probability=probability,
        )

    # ── Internal bookkeeping ─────────────────────────────────────────────────

    def record_cycle(self, track_id: str, was_shadow: bool) -> None:
        """Record whether this cycle was a shadow for quota tracking."""
        self._shadow_history.setdefault(track_id, []).append(was_shadow)
        # Trim to 2× rolling_window to bound memory.
        max_len = self.rolling_window * 2
        if len(self._shadow_history[track_id]) > max_len:
            self._shadow_history[track_id] = self._shadow_history[track_id][-max_len:]
        if was_shadow:
            self._lifetime_counts[track_id] = self._lifetime_counts.get(track_id, 0) + 1
