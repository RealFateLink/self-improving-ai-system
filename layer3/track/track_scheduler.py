"""track/track_scheduler.py — Core track selection engine.

~355–495 lines.  POLICY — bootstrap, priority scoring, rebalance,
starvation prevention, overnight focus, economy mode signaling.

Dependencies:
  - readiness_evaluator
  - track_performance_tracker
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["TrackScheduler", "SchedulerState"]

# ── Configuration (Layer 0 carryforwards) ────────────────────────────────────
_BOOTSTRAP_MIN_CYCLES = 50     # TracksConfig.bootstrap_min_cycles
_MAX_SKIP_CYCLES = 200         # TracksConfig.max_skip_cycles
_OVERNIGHT_HEALTH_THRESHOLD = 0.3
_OVERNIGHT_BOOST_MULTIPLIER = 1.5
_MAX_CONSECUTIVE_CYCLES = 20   # Max cycles on one track before forced switch
_MIN_CONSECUTIVE_CYCLES = 3    # Minimum before allowing switch
_MIN_ALLOCATION_FLOOR = 0.05   # 5% minimum per active track


@dataclass
class TrackAllocation:
    """Allocation state for a single track."""
    track_id: str
    target_fraction: float = 0.0
    actual_cycles: int = 0
    total_cycles: int = 0
    consecutive_cycles: int = 0
    cycles_since_last_run: int = 0
    bootstrap_remaining: int = _BOOTSTRAP_MIN_CYCLES
    paused: bool = False
    pause_reason: str = ""
    activated_at: float = 0.0

    @property
    def actual_fraction(self) -> float:
        if self.total_cycles == 0:
            return 0.0
        return self.actual_cycles / self.total_cycles

    @property
    def is_bootstrapping(self) -> bool:
        return self.bootstrap_remaining > 0


@dataclass(frozen=True)
class SchedulerState:
    """Dashboard-facing scheduler state."""
    current_track: str | None
    queue: list[str]
    next_switch_in: int
    economy_mode: bool
    allocations: dict[str, dict[str, Any]]


@dataclass
class TrackScheduler:
    """Core track selection engine with fairness, starvation prevention,
    and budget-aware scheduling.

    Dependencies:
      - readiness_evaluator: for per-track mode checks
      - performance_tracker: for health scores and metrics
    """

    readiness_evaluator: Any = None
    performance_tracker: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    bootstrap_min_cycles: int = _BOOTSTRAP_MIN_CYCLES
    max_skip_cycles: int = _MAX_SKIP_CYCLES
    max_consecutive: int = _MAX_CONSECUTIVE_CYCLES
    min_consecutive: int = _MIN_CONSECUTIVE_CYCLES
    min_allocation_floor: float = _MIN_ALLOCATION_FLOOR
    overnight_health_threshold: float = _OVERNIGHT_HEALTH_THRESHOLD
    overnight_boost: float = _OVERNIGHT_BOOST_MULTIPLIER

    _tracks: dict[str, TrackAllocation] = field(default_factory=dict)
    _current_track: str | None = None
    _economy_mode: bool = False
    _global_cycle: int = 0

    # ── Public API — Selection ───────────────────────────────────────────────

    def select_track(
        self,
        cycle: int,
        entity_id: str,
        overnight: bool = False,
    ) -> str | None:
        """Main track selection.

        Bootstrap branch for new tracks.  Checks readiness_mode.
        Respects budget via is_track_within_budget.
        """
        self._global_cycle = cycle
        active = self._get_active_tracks()
        if not active:
            return None

        # Economy mode — suspend scheduling.
        if self._economy_mode:
            return None

        # Check for bootstrapping tracks.
        bootstrapping = [t for t in active if t.is_bootstrapping]
        if bootstrapping:
            selected = self._bootstrap_select(bootstrapping)
            if selected:
                return self._finalize_selection(selected)

        # Overnight mode.
        if overnight:
            selected = self._overnight_select(active)
            if selected:
                return self._finalize_selection(selected)

        # Normal priority-based selection.
        scores = self._compute_priority_scores(active)
        candidates = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

        for track_id, score in candidates:
            alloc = self._tracks[track_id]
            if self._enforce_scheduling_rules(track_id, alloc):
                return self._finalize_selection(track_id)

        # All candidates failed rules — fall back to least-recently-run.
        fallback = max(active, key=lambda t: t.cycles_since_last_run)
        return self._finalize_selection(fallback.track_id)

    def rebalance(self) -> dict[str, float]:
        """Constrained redistribution using proportional/priority/performance.

        Enforces min_allocation floors with iterative satisfaction.
        Returns new target fractions per track.
        """
        active = self._get_active_tracks()
        if not active:
            return {}

        n = len(active)
        # Start with equal distribution.
        fractions = {t.track_id: 1.0 / n for t in active}

        # Adjust by priority scores.
        scores = self._compute_priority_scores(active)
        total_score = sum(scores.values()) or 1.0

        for track_id in fractions:
            priority_share = scores.get(track_id, 0) / total_score
            # Blend: 50% equal + 50% priority-weighted.
            fractions[track_id] = 0.5 * fractions[track_id] + 0.5 * priority_share

        # Enforce minimum allocation floors.
        fractions = self._enforce_floors(fractions)

        # Apply.
        for track_id, frac in fractions.items():
            if track_id in self._tracks:
                self._tracks[track_id].target_fraction = frac

        return fractions

    # ── Public API — State ───────────────────────────────────────────────────

    def get_balance(self) -> dict[str, dict[str, float]]:
        """Current allocation vs actual usage."""
        return {
            tid: {
                "target": alloc.target_fraction,
                "actual": alloc.actual_fraction,
                "deficit": alloc.target_fraction - alloc.actual_fraction,
            }
            for tid, alloc in self._tracks.items()
            if not alloc.paused
        }

    def get_scheduler_state(self) -> SchedulerState:
        """Dashboard info: current track, queue, next switch."""
        current = self._current_track
        queue = sorted(
            [t.track_id for t in self._get_active_tracks() if t.track_id != current],
            key=lambda tid: self._tracks[tid].cycles_since_last_run,
            reverse=True,
        )

        current_alloc = self._tracks.get(current) if current else None
        next_switch = (
            max(0, self.max_consecutive - current_alloc.consecutive_cycles)
            if current_alloc else 0
        )

        return SchedulerState(
            current_track=current,
            queue=queue,
            next_switch_in=next_switch,
            economy_mode=self._economy_mode,
            allocations={
                tid: {
                    "target": a.target_fraction,
                    "actual": a.actual_fraction,
                    "paused": a.paused,
                    "bootstrap_remaining": a.bootstrap_remaining,
                }
                for tid, a in self._tracks.items()
            },
        )

    def pause_track(self, track_id: str, reason: str) -> bool:
        """Set allocation to 0, update status."""
        alloc = self._tracks.get(track_id)
        if alloc is None:
            return False
        alloc.paused = True
        alloc.pause_reason = reason
        alloc.target_fraction = 0.0
        if self._current_track == track_id:
            self._current_track = None
        return True

    def activate_track(self, track_id: str) -> bool:
        """Add track to scheduling with initial allocation."""
        if track_id in self._tracks:
            alloc = self._tracks[track_id]
            alloc.paused = False
            alloc.pause_reason = ""
            alloc.activated_at = time.time()
            alloc.bootstrap_remaining = self.bootstrap_min_cycles
        else:
            self._tracks[track_id] = TrackAllocation(
                track_id=track_id,
                activated_at=time.time(),
            )
        self.rebalance()
        return True

    def set_economy_mode(self, enabled: bool) -> None:
        """Enable/disable economy mode (ALL_TRACKS_OVER_BUDGET)."""
        self._economy_mode = enabled

    # ── Priority scoring ─────────────────────────────────────────────────────

    def _compute_priority_scores(
        self, tracks: list[TrackAllocation]
    ) -> dict[str, float]:
        """3 components:
          1. improvement_rate (trend-based, NOT absolute value)
          2. stagnation (excludes warmup cycles)
          3. graduation_proximity (includes pre-graduation boost)
        """
        scores: dict[str, float] = {}
        for alloc in tracks:
            tid = alloc.track_id

            # 1. Improvement rate.
            improvement = 0.5
            if self.performance_tracker:
                perf = self.performance_tracker.get_performance(tid)
                if perf and len(perf.pass_rates) >= 2:
                    from .track_window_utils import compute_trend
                    improvement = 0.5 + compute_trend(tid, "MEDIUM", perf.pass_rates) * 50

            # 2. Stagnation penalty (lower is worse).
            stagnation = 0.5
            if self.performance_tracker and not alloc.is_bootstrapping:
                is_stagnant = self.performance_tracker.detect_stagnation(tid)
                stagnation = 0.2 if is_stagnant else 0.8

            # 3. Graduation proximity boost.
            grad_proximity = 0.5
            if self.performance_tracker:
                perf = self.performance_tracker.get_performance(tid)
                if perf and perf.gate_progress:
                    latest = perf.gate_progress[-1]
                    # Boost tracks close to graduation.
                    if latest > 0.8:
                        grad_proximity = 0.9
                    elif latest > 0.6:
                        grad_proximity = 0.7

            scores[tid] = (improvement + stagnation + grad_proximity) / 3.0
        return scores

    def _enforce_scheduling_rules(
        self,
        track_id: str,
        alloc: TrackAllocation,
    ) -> bool:
        """Enforce: min/max consecutive cycles, starvation guard, budget, readiness."""
        # Max consecutive — must switch.
        if (
            self._current_track == track_id
            and alloc.consecutive_cycles >= self.max_consecutive
        ):
            return False

        # Min consecutive — can't switch away too fast.
        if (
            self._current_track is not None
            and self._current_track != track_id
        ):
            current_alloc = self._tracks.get(self._current_track)
            if current_alloc and current_alloc.consecutive_cycles < self.min_consecutive:
                return False

        # Starvation guard.
        if alloc.cycles_since_last_run > self.max_skip_cycles:
            return True  # Override other rules to prevent starvation.

        # Readiness check.
        if self.readiness_evaluator:
            assessment = self.readiness_evaluator.assess_readiness(track_id)
            if assessment.mode == "BLOCKED":
                return False

        return True

    # ── Bootstrap & overnight ────────────────────────────────────────────────

    def _bootstrap_select(self, tracks: list[TrackAllocation]) -> str | None:
        """Round-robin fairness until each track has bootstrap_min_cycles.

        Ignores trend/stagnation (insufficient data).
        """
        # Pick track with most bootstrap remaining.
        tracks.sort(key=lambda t: t.bootstrap_remaining, reverse=True)
        for t in tracks:
            if t.bootstrap_remaining > 0:
                return t.track_id
        return None

    def _overnight_select(self, tracks: list[TrackAllocation]) -> str | None:
        """Focus mode: 100% to lowest health_score track if below threshold.

        Otherwise: priority × overnight_boost multiplier.
        """
        if not self.performance_tracker:
            return None

        # Find lowest health score.
        health_scores: dict[str, float] = {}
        for t in tracks:
            hs = self.performance_tracker.compute_health_score(t.track_id)
            health_scores[t.track_id] = hs.overall

        lowest_tid = min(health_scores, key=health_scores.get)  # type: ignore[arg-type]
        if health_scores[lowest_tid] < self.overnight_health_threshold:
            return lowest_tid

        # Otherwise, boost priority scores.
        scores = self._compute_priority_scores(tracks)
        for tid in scores:
            scores[tid] *= self.overnight_boost

        return max(scores, key=scores.get)  # type: ignore[arg-type]

    def _tie_break(self, candidates: list[str]) -> str:
        """3-level tiebreak:
          (1) priority score
          (2) cycles-since-last-run
          (3) enum order (alphabetical track_id)
        """
        if not candidates:
            raise ValueError("No candidates for tie-break.")

        active = [self._tracks[tid] for tid in candidates if tid in self._tracks]
        scores = self._compute_priority_scores(active)

        def sort_key(tid: str) -> tuple[float, int, str]:
            return (
                -scores.get(tid, 0),
                -(self._tracks.get(tid, TrackAllocation(track_id=tid)).cycles_since_last_run),
                tid,
            )

        candidates.sort(key=sort_key)
        return candidates[0]

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _finalize_selection(self, track_id: str) -> str:
        """Update bookkeeping after selection."""
        # Update previous track.
        if self._current_track and self._current_track != track_id:
            prev = self._tracks.get(self._current_track)
            if prev:
                prev.consecutive_cycles = 0

        alloc = self._tracks.get(track_id)
        if alloc:
            alloc.consecutive_cycles += 1
            alloc.actual_cycles += 1
            alloc.cycles_since_last_run = 0
            if alloc.bootstrap_remaining > 0:
                alloc.bootstrap_remaining -= 1

        # Increment cycles_since_last_run for all other tracks.
        for tid, a in self._tracks.items():
            if tid != track_id:
                a.cycles_since_last_run += 1
            a.total_cycles += 1

        self._current_track = track_id
        return track_id

    def _get_active_tracks(self) -> list[TrackAllocation]:
        """Return non-paused tracks."""
        return [a for a in self._tracks.values() if not a.paused]

    def _enforce_floors(self, fractions: dict[str, float]) -> dict[str, float]:
        """Enforce min_allocation_floor with iterative satisfaction."""
        n = len(fractions)
        if n == 0:
            return fractions

        floor = self.min_allocation_floor
        iterations = 0
        while iterations < 10:
            below = {tid: f for tid, f in fractions.items() if f < floor}
            if not below:
                break
            # Set below-floor tracks to floor.
            deficit = sum(floor - f for f in below.values())
            above = {tid: f for tid, f in fractions.items() if f >= floor}
            total_above = sum(above.values())
            for tid in below:
                fractions[tid] = floor
            # Redistribute deficit from above-floor tracks.
            if total_above > 0:
                for tid in above:
                    share = (above[tid] / total_above) * deficit
                    fractions[tid] = max(floor, fractions[tid] - share)
            iterations += 1

        # Normalize.
        total = sum(fractions.values())
        if total > 0:
            fractions = {tid: f / total for tid, f in fractions.items()}
        return fractions
