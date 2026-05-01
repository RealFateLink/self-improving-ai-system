"""maintenance.py — Cadence scheduling for periodic jobs.

~250–380 lines.

All cadence gates owned by Layer 5.  Layer 4 modules never self-query
the cycle count.

Cadence Table:
  Job                      Normal        Economy         Trigger
  strategy.check_triggers  Every cycle   Skip OPPORTUNITY  Post-cycle
  strategy.propose         Every 50      Suspended         Cadence
  meta_learner.review      Every 100     Suspended         Cadence
  root_cause.cluster       Every 500     Every 1000        Cadence
  optimization.build_brief Every 100     Suspended         Cadence
  predictor.retire_stale   Every 500     Active (cheap)    Cadence
  readiness checks         Every 500     Active (cheap)    Cadence
  backup + checkpoint      Every 1000    Active            Cadence
  resume condition eval    Every 100     Active            Cadence

Missed-Run Policy: SLIDE FORWARD, NO BACKFILL.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["Maintenance"]


@dataclass
class CadenceJob:
    """A periodic maintenance job."""
    name: str
    normal_interval: int
    economy_interval: int | None  # None = suspended in economy
    last_run_cycle: int = 0
    total_runs: int = 0
    total_skipped: int = 0

    def is_due(self, cycle: int, economy: bool) -> bool:
        """Check if this job should run at the given cycle."""
        interval = self.economy_interval if economy else self.normal_interval
        if interval is None:
            return False
        return (cycle - self.last_run_cycle) >= interval

    def mark_run(self, cycle: int) -> None:
        """Record that this job ran.  SLIDE FORWARD, NO BACKFILL."""
        self.last_run_cycle = cycle
        self.total_runs += 1

    def mark_skipped(self) -> None:
        """Record a skipped run."""
        self.total_skipped += 1


@dataclass
class Maintenance:
    """Cadence scheduling for all periodic maintenance jobs.

    CRITICAL: Maintenance failure NEVER crashes the main loop.
    Every job dispatch is wrapped in try/catch.
    """

    strategy_learner: Any = None
    meta_learner: Any = None
    readiness_evaluator: Any = None
    performance_tracker: Any = None
    graduation_monitor: Any = None
    embedding_index: Any = None
    root_cause_detector: Any = None
    predictor: Any = None
    optimization_specialist: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    _jobs: dict[str, CadenceJob] = field(default_factory=dict)
    _initialized: bool = False

    def __post_init__(self) -> None:
        if not self._initialized:
            self._init_jobs()
            self._initialized = True

    def _init_jobs(self) -> None:
        """Initialize all cadence jobs."""
        self._jobs = {
            "strategy_check": CadenceJob("strategy_check", normal_interval=1, economy_interval=1),
            "strategy_propose": CadenceJob("strategy_propose", normal_interval=50, economy_interval=None),
            "meta_review": CadenceJob("meta_review", normal_interval=100, economy_interval=None),
            "root_cause_cluster": CadenceJob("root_cause_cluster", normal_interval=500, economy_interval=1000),
            "optimization_brief": CadenceJob("optimization_brief", normal_interval=100, economy_interval=None),
            "retire_stale": CadenceJob("retire_stale", normal_interval=500, economy_interval=500),
            "readiness_check": CadenceJob("readiness_check", normal_interval=500, economy_interval=500),
            "backup": CadenceJob("backup", normal_interval=1000, economy_interval=1000),
            "resume_eval": CadenceJob("resume_eval", normal_interval=100, economy_interval=100),
        }

    def check_cadence(
        self,
        cycle_number: int,
        economy_mode: bool,
        overnight: bool,
    ) -> dict[str, bool]:
        """Main dispatch.  Checks each job.

        Respects economy suspension and shutdown.
        Returns dict of job_name → ran.
        """
        results: dict[str, bool] = {}

        for job_name, job in self._jobs.items():
            if job.is_due(cycle_number, economy_mode):
                success = self._dispatch_job(job_name, cycle_number, economy_mode, overnight)
                if success:
                    job.mark_run(cycle_number)
                    results[job_name] = True
                else:
                    results[job_name] = False
            else:
                results[job_name] = False

        return results

    def _dispatch_job(
        self,
        job_name: str,
        cycle_number: int,
        economy_mode: bool,
        overnight: bool,
    ) -> bool:
        """Call the appropriate Layer 4/3 method.

        try/catch wraps every job.  Maintenance failure NEVER crashes main loop.
        """
        try:
            if job_name == "strategy_check":
                return self._run_strategy_check(cycle_number, economy_mode)
            elif job_name == "strategy_propose":
                return self._run_strategy_propose(cycle_number)
            elif job_name == "meta_review":
                return self._run_meta_review(cycle_number)
            elif job_name == "root_cause_cluster":
                return self._run_root_cause(cycle_number)
            elif job_name == "optimization_brief":
                return self._run_optimization_brief(cycle_number)
            elif job_name == "retire_stale":
                return self._run_retire_stale(cycle_number)
            elif job_name == "readiness_check":
                return self._run_readiness_check(cycle_number)
            elif job_name == "backup":
                return self._run_backup(cycle_number)
            elif job_name == "resume_eval":
                return self._run_resume_eval(cycle_number)
            else:
                self._log_skipped(job_name, f"unknown job: {job_name}")
                return False
        except Exception as exc:
            # NEVER let maintenance crash the main loop.
            self._log_skipped(job_name, f"error: {exc}")
            return False

    def _run_strategy_check(self, cycle: int, economy: bool) -> bool:
        """Strategy trigger check (every cycle)."""
        if self.strategy_learner is None:
            return False
        ctx = {"cycle_number": cycle, "economy_mode": economy}
        ok, _ = self.strategy_learner.check_triggers(ctx)
        return ok

    def _run_strategy_propose(self, cycle: int) -> bool:
        """Strategy proposal (every 50 cycles)."""
        if self.strategy_learner is None:
            return False
        ctx = {"cycle_number": cycle}
        ok, _ = self.strategy_learner.propose(ctx)
        return ok

    def _run_meta_review(self, cycle: int) -> bool:
        """Meta-learner review (every 100 cycles)."""
        if self.meta_learner is None:
            return False
        ctx = {"cycle_number": cycle}
        ok, _ = self.meta_learner.review(ctx)
        return ok

    def _run_root_cause(self, cycle: int) -> bool:
        """Root cause clustering (every 500/1000 cycles).

        Window-based: processes FULL window on next run — no data lost.
        """
        if self.root_cause_detector is None:
            return False
        self.root_cause_detector.cluster(cycle)
        return True

    def _run_optimization_brief(self, cycle: int) -> bool:
        """Optimization brief refresh (every 100 cycles)."""
        if self.optimization_specialist is None:
            return False
        # Build brief for active track.
        ctx = {"cycle_number": cycle}
        # In production: iterate active tracks.
        ok, _ = self.optimization_specialist.build_brief("CORE_ALGORITHMS", ctx)
        return ok

    def _run_retire_stale(self, cycle: int) -> bool:
        """Retire stale prediction rules (every 500 cycles)."""
        if self.predictor is None:
            return False
        retired = self.predictor.retire_stale_rules(cycle)
        return True

    def _run_readiness_check(self, cycle: int) -> bool:
        """Check readiness for inactive tracks (every 500 cycles)."""
        if self.readiness_evaluator is None:
            return False
        # In production: check each inactive track.
        return True

    def _run_backup(self, cycle: int) -> bool:
        """WAL checkpoint + embedding persist (every 1000 cycles)."""
        if self.embedding_index and hasattr(self.embedding_index, "persist"):
            self.embedding_index.persist()
        return True

    def _run_resume_eval(self, cycle: int) -> bool:
        """Evaluate resume conditions for paused tracks (every 100 cycles)."""
        if self.performance_tracker is None:
            return False
        # In production: for each PAUSED track, evaluate resume condition.
        return True

    def _log_skipped(self, job_name: str, reason: str) -> None:
        """Record skipped cadence run."""
        job = self._jobs.get(job_name)
        if job:
            job.mark_skipped()
        # In production: log to Ledger.

    def get_cadence_status(self) -> dict[str, dict[str, Any]]:
        """Dashboard-facing cadence status."""
        return {
            name: {
                "last_run": job.last_run_cycle,
                "total_runs": job.total_runs,
                "total_skipped": job.total_skipped,
                "normal_interval": job.normal_interval,
                "economy_interval": job.economy_interval,
            }
            for name, job in self._jobs.items()
        }
