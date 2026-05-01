"""orchestrator.py — Main cycle loop, track + entity selection, pipeline dispatch.

~700–1,000 lines.

15-step main cycle loop:
  1. Check pending config changes
  2. Check economy mode
  3. Select track
  4. Select entity
  5. Build CycleContext
  6. Select task (curriculum_sampler)
  7. Plan
  8. Generate candidates
  9. Static review
 10. Dynamic verify
 11. Semantic critique (skip in economy)
 12. Select winner
 13. Promote/handle failure
 14. Post-cycle maintenance
 15. Record + update

Envelope routing, signal arbitration, track lifecycle management,
economy mode entry/exit, crash recovery coordination.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["Orchestrator"]

# CycleContext fields (~11).
_CYCLE_CONTEXT_KEYS = frozenset({
    "cycle_number", "domain_track", "language", "entity_id",
    "entity_type", "readiness_mode", "generation_intensity",
    "economy_mode", "overnight", "is_benchmark", "collaboration_mode",
})


@dataclass
class Orchestrator:
    """Main cycle loop orchestrator.

    Coordinates Layer 2–4 services.  Owns cadence control via maintenance.py.
    Owns track lifecycle management.  Owns economy mode transitions.

    The ONLY Layer 5 decisions:
      (A) Signal arbitration when modules emit conflicting lifecycle signals
      (B) Retry/recovery behavior on failure
    """

    config: dict[str, Any] = field(default_factory=dict)
    db_path: str = "data/main.db"
    gym_path: str = "gym_data"
    overnight: bool = False
    max_cycles: int | None = None

    # Layer 2 services.
    _ledger: Any = None
    _llm_client: Any = None
    _budget: Any = None
    _sandbox: Any = None

    # Layer 3 services.
    _track_scheduler: Any = None
    _context_assembler: Any = None
    _recovery_manager: Any = None
    _task_gen_service: Any = None
    _skill_tracker: Any = None
    _feature_extractor: Any = None
    _embedding_index: Any = None
    _readiness_evaluator: Any = None
    _performance_tracker: Any = None
    _graduation_monitor: Any = None

    # Layer 4 modules.
    _intent_interpreter: Any = None
    _curriculum_sampler: Any = None
    _planner: Any = None
    _generator: Any = None
    _static_reviewer: Any = None
    _dynamic_verifier: Any = None
    _semantic_critic: Any = None
    _selector: Any = None
    _optimization_specialist: Any = None
    _promotion_manager: Any = None
    _failure_analyzer: Any = None
    _strategy_learner: Any = None
    _meta_learner: Any = None

    # Maintenance + overnight.
    _maintenance: Any = None
    _overnight_session: Any = None

    # State.
    _running: bool = False
    _shutdown_requested: bool = False
    _economy_mode: bool = False
    _current_cycle: int = 0
    _accumulated_signals: list[dict[str, Any]] = field(default_factory=list)

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """16-step startup sequence."""
        # Step 5: Open database.
        # Step 6: Initialize logger.
        # Step 7: Initialize Layer 2.
        self._init_layer2()
        # Step 8: Initialize sandboxes.
        # Step 9: Initialize Layer 3 (8-step order).
        self._init_layer3()
        # Step 10: Seed track definitions.
        # Step 11: Initialize Layer 4.
        self._init_layer4()
        # Step 12: Recovery check.
        self._run_recovery()
        # Step 13–15: Config checks, drift detection, startup event.
        self._record_startup()

        # Initialize maintenance.
        from .maintenance import Maintenance
        self._maintenance = Maintenance(
            strategy_learner=self._strategy_learner,
            meta_learner=self._meta_learner,
            readiness_evaluator=self._readiness_evaluator,
            performance_tracker=self._performance_tracker,
            graduation_monitor=self._graduation_monitor,
            embedding_index=self._embedding_index,
            config=self.config,
        )

        # Initialize overnight if requested.
        if self.overnight:
            from .overnight import OvernightSession
            self._overnight_session = OvernightSession(
                budget=self._budget,
                config=self.config,
            )
            self._overnight_session.start_session(self.config)

    def run(self) -> int:
        """Main cycle loop.  Returns exit code."""
        self._running = True

        while self._running and not self._shutdown_requested:
            if self.max_cycles and self._current_cycle >= self.max_cycles:
                break

            # Check overnight session limits.
            if self._overnight_session and not self._overnight_session.is_active():
                break

            try:
                self._run_cycle()
            except Exception as exc:
                # BaseException (InvariantViolation) propagates up.
                self._handle_cycle_error(exc)

            self._current_cycle += 1

        return 0

    def shutdown(self) -> None:
        """9-step shutdown sequence."""
        self._running = False

        # Step 2: Current cycle already completed.
        # Step 3: Skip pending maintenance.
        # Step 4: End overnight session.
        if self._overnight_session:
            self._overnight_session.end_session()

        # Step 5: Persist embedding index.
        if self._embedding_index and hasattr(self._embedding_index, "persist"):
            try:
                self._embedding_index.persist()
            except Exception:
                pass

        # Step 6: WAL checkpoint.
        # Step 7: Record shutdown event.
        self._record_shutdown()
        # Step 8: Close database.
        # Step 9: Close logger.

    def request_shutdown(self) -> None:
        """Signal handler target — ONLY sets flag."""
        self._shutdown_requested = True

    # ── Main Cycle (15 steps) ────────────────────────────────────────────────

    def _run_cycle(self) -> None:
        """Execute one learning cycle."""
        self._accumulated_signals.clear()

        # Step 1: Check pending config changes.
        self._check_config_changes()

        # Step 2: Check economy mode.
        if self._check_economy_mode():
            return  # In economy monitoring loop.

        # Step 3: Select track.
        track_selection = self._select_track()
        if track_selection is None:
            return
        track_id = track_selection.get("track_id", "")
        readiness_mode = track_selection.get("readiness_mode", "FULL")

        # Step 4: Select entity.
        entity_id = self._select_entity()

        # Step 5: Build CycleContext.
        ctx = self._build_cycle_context(track_id, entity_id, readiness_mode)

        # Step 6: Select task.
        ok, task_result = self._curriculum_sampler.sample_next(ctx)
        if not ok:
            self._handle_module_error("curriculum_sampler", task_result)
            return
        task = task_result.primary.task
        self._route_envelope(task_result)

        # Pool depletion check.
        for w in task_result.warnings:
            if w.get("type") == "POOL_DEPLETION":
                self._trigger_generation(track_id)

        # Step 7: Plan.
        ok, plan_result = self._planner.build_plan(
            task_result.primary.task if hasattr(task_result.primary, "task") else task,
            ctx,
        )
        if not ok:
            self._handle_module_error("planner", plan_result)
            return
        plan = plan_result.primary
        self._route_envelope(plan_result)

        # Step 8: Generate candidates.
        context = self._assemble_context(task, track_id, ctx)
        ok, gen_result = self._generator.generate_candidates(
            task_result.primary.task if hasattr(task_result.primary, "task") else task,
            plan, context, ctx,
        )
        if not ok:
            self._handle_module_error("generator", gen_result)
            return
        candidates = gen_result.primary
        self._route_envelope(gen_result)

        # Step 9: Static review.
        ok, review_result = self._static_reviewer.review_batch(candidates, ctx)
        if not ok:
            self._handle_module_error("static_reviewer", review_result)
            return
        reviews = review_result.primary
        self._route_envelope(review_result)

        # Step 10: Dynamic verify.
        ok, verify_result = self._dynamic_verifier.verify_batch(candidates, task, ctx)
        if not ok:
            if verify_result.error_type == "INFRASTRUCTURE":
                self._handle_infrastructure_failure(track_id, verify_result)
                return
            self._handle_module_error("dynamic_verifier", verify_result)
            return
        verifications = verify_result.primary
        self._route_envelope(verify_result)

        # Step 11: Semantic critique (skip in economy).
        critiques = []
        if not self._economy_mode:
            for candidate in candidates:
                ok, critique_result = self._semantic_critic.critique(candidate, ctx)
                if ok:
                    critiques.append(critique_result.primary)
                    self._route_envelope(critique_result)

        # Step 12: Select winner.
        ok, select_result = self._selector.select(
            candidates, verifications, reviews, critiques, ctx,
        )
        if not ok:
            self._handle_module_error("selector", select_result)
            return
        selection = select_result.primary
        self._route_envelope(select_result)

        # Step 13: Promote/handle failure.
        ok, promo_result = self._promotion_manager.promote(
            selection, candidates, task, ctx,
        )
        if ok:
            self._route_envelope(promo_result)
            if selection.all_failed:
                self._failure_analyzer.analyze_failure(candidates, verifications, task, ctx)
            else:
                winner = next(
                    (c for c in candidates if getattr(c, "candidate_id", "") == selection.winner_id),
                    None,
                )
                if winner:
                    self._failure_analyzer.analyze_success(winner, task, ctx)

        # Step 14: Post-cycle maintenance.
        if self._maintenance:
            self._maintenance.check_cadence(
                self._current_cycle, self._economy_mode,
                self.overnight,
            )

        # Step 15: Record + update.
        self._record_cycle(track_id, selection, ctx)

        # Signal arbitration.
        self._arbitrate_signals(track_id)

        # Overnight session tracking.
        if self._overnight_session:
            self._overnight_session.record_cycle_outcome(
                passed=not selection.all_failed,
                severity="normal",
            )

    # ── Envelope routing ─────────────────────────────────────────────────────

    def _route_envelope(self, result: Any) -> None:
        """Route ModuleResult envelope: proposals, warnings, signals."""
        if result is None:
            return

        # Proposals.
        for proposal in getattr(result, "proposals", []):
            is_safe = proposal.get("safe", True)
            if is_safe:
                pass  # Auto-apply safe proposals.
            else:
                pass  # Queue dangerous proposals for human approval.

        # Warnings.
        for warning in getattr(result, "warnings", []):
            severity = warning.get("severity", "INFO")
            if severity == "CRITICAL":
                pass  # → approval queue
            elif severity == "CAUTION":
                pass  # → dashboard
            # INFO → log only.

        # Lifecycle signals.
        for signal_data in getattr(result, "lifecycle_signals", []):
            self._accumulated_signals.append(signal_data)

    def _handle_module_error(self, module_name: str, error: Any) -> None:
        """Handle module error with retry/recovery logic."""
        error_type = getattr(error, "error_type", "FATAL")
        is_retryable = getattr(error, "is_retryable", False)

        # Route partial envelope even on error.
        partial = getattr(error, "partial_envelope", None)
        if partial:
            self._route_envelope(partial)

        if error_type == "RECOVERABLE" and is_retryable:
            pass  # Retry logic (once).
        elif error_type == "INFRASTRUCTURE":
            pass  # Route to recovery_manager.
        # FATAL: log, mark cycle failed, continue.

    def _handle_infrastructure_failure(self, track_id: str, error: Any) -> None:
        """Handle infrastructure failure — skip learning, increment crash count."""
        if self._performance_tracker:
            self._performance_tracker.record_cycle(track_id, {
                "pass_rate": 0.0, "cost": 0.0, "crashed": True,
            })

    # ── Signal arbitration ───────────────────────────────────────────────────

    def _arbitrate_signals(self, track_id: str) -> None:
        """Arbitrate accumulated lifecycle signals.

        Precedence (1 = highest):
          1. PAUSE
          2. ECONOMY_ENTER
          3. GRADUATION_TRIGGER
          4. READINESS_CHANGE
          5. ALLOCATION_ADJUST
        """
        if not self._accumulated_signals:
            return

        # Sort by precedence.
        precedence = {
            "PAUSE": 1,
            "ECONOMY_ENTER": 2,
            "GRADUATION_TRIGGER": 3,
            "READINESS_CHANGE": 4,
            "ALLOCATION_ADJUST": 5,
        }
        sorted_signals = sorted(
            self._accumulated_signals,
            key=lambda s: precedence.get(s.get("signal_type", ""), 99),
        )

        # Dedup by (track_id, signal_type).
        seen: set[tuple[str, str]] = set()
        for signal_data in sorted_signals:
            sig_type = signal_data.get("signal_type", "")
            sig_track = signal_data.get("track_id", track_id)
            key = (sig_track, sig_type)

            if key in seen:
                continue
            seen.add(key)

            self._execute_signal(sig_type, sig_track, signal_data)

    def _execute_signal(self, sig_type: str, track_id: str, data: dict[str, Any]) -> None:
        """Execute a single lifecycle signal."""
        if sig_type == "PAUSE":
            if self._track_scheduler:
                self._track_scheduler.pause_track(track_id, data.get("detail", "signal"))
        elif sig_type == "ECONOMY_ENTER":
            self._economy_mode = True
            if self._track_scheduler:
                self._track_scheduler.set_economy_mode(True)
        elif sig_type == "GRADUATION_TRIGGER":
            if self._graduation_monitor:
                self._graduation_monitor.should_start_exam(track_id)
        elif sig_type == "READINESS_CHANGE":
            if self._readiness_evaluator:
                self._readiness_evaluator.assess_readiness(track_id)
        elif sig_type == "ALLOCATION_ADJUST":
            if self._track_scheduler:
                self._track_scheduler.rebalance()

    # ── Track lifecycle management ───────────────────────────────────────────

    def activate_track(self, track_id: str) -> None:
        """Activation flow: readiness → proposal → approval → activate."""
        if self._track_scheduler:
            self._track_scheduler.activate_track(track_id)

    def pause_track(self, track_id: str, reason: str) -> None:
        """Pause flow."""
        if self._track_scheduler:
            self._track_scheduler.pause_track(track_id, reason)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _select_track(self) -> dict[str, Any] | None:
        """Step 3: Select track via Layer 3."""
        if self._track_scheduler is None:
            return {"track_id": "CORE_ALGORITHMS", "readiness_mode": "FULL"}
        try:
            track_id = self._track_scheduler.select_track(
                self._current_cycle, "MAIN", self.overnight,
            )
            if track_id is None:
                return None
            return {"track_id": track_id, "readiness_mode": "FULL"}
        except Exception:
            return None

    def _select_entity(self) -> str:
        """Step 4: Select entity."""
        return "MAIN"

    def _build_cycle_context(
        self,
        track_id: str,
        entity_id: str,
        readiness_mode: str,
    ) -> dict[str, Any]:
        """Step 5: Build CycleContext."""
        return {
            "cycle_number": self._current_cycle,
            "domain_track": track_id,
            "language": self.config.get("default_language", "python"),
            "entity_id": entity_id,
            "entity_type": "GENERALIST",
            "readiness_mode": readiness_mode,
            "generation_intensity": "NORMAL",
            "economy_mode": self._economy_mode,
            "overnight": self.overnight,
            "is_benchmark": False,
            "collaboration_mode": "SOLO",
        }

    def _assemble_context(
        self,
        task: Any,
        track_id: str,
        ctx: dict[str, Any],
    ) -> Any:
        """Assemble context via Layer 3."""
        if self._context_assembler:
            return self._context_assembler.assemble_context(
                task, track_id, self.config,
                ctx.get("readiness_mode", "FULL"),
                ctx.get("generation_intensity", "NORMAL"),
            )
        return None

    def _check_config_changes(self) -> None:
        """Step 1: Check pending config changes."""
        pass  # In production: Layer 1 change_manager check.

    def _check_economy_mode(self) -> bool:
        """Step 2: Check and handle economy mode."""
        if self._economy_mode:
            # Health check every 10 minutes equivalent.
            time.sleep(0.01)  # Placeholder.
            return True
        return False

    def _trigger_generation(self, track_id: str) -> None:
        """Trigger task generation on pool depletion."""
        if self._task_gen_service:
            self._task_gen_service.trigger_generation_if_needed(track_id)

    def _record_cycle(
        self,
        track_id: str,
        selection: Any,
        ctx: dict[str, Any],
    ) -> None:
        """Step 15: Record cycle results."""
        if self._performance_tracker:
            self._performance_tracker.record_cycle(track_id, {
                "pass_rate": 1.0 if not getattr(selection, "all_failed", True) else 0.0,
                "cost": 0.0,
                "agent_score": getattr(selection, "confidence", 0.0),
            })

    def _run_recovery(self) -> None:
        """Step 12: Recovery check on startup."""
        if self._recovery_manager:
            self._recovery_manager.cleanup_stale_sessions(self._current_cycle)

    def _record_startup(self) -> None:
        """Record startup event."""
        pass

    def _record_shutdown(self) -> None:
        """Record shutdown event."""
        pass

    def _handle_cycle_error(self, exc: Exception) -> None:
        """Handle unexpected cycle error."""
        pass  # Log and continue.

    # ── Initialization helpers ───────────────────────────────────────────────

    def _init_layer2(self) -> None:
        """Initialize Layer 2 services."""
        pass  # In production: Ledger, LLM, Budget, Sandbox.

    def _init_layer3(self) -> None:
        """Initialize Layer 3 services (8-step order)."""
        pass  # In production: full 8-step initialization.

    def _init_layer4(self) -> None:
        """Initialize Layer 4 modules."""
        # Import and wire up modules.
        from ..layer4.core.intent_interpreter import IntentInterpreter
        from ..layer4.core.curriculum_sampler import CurriculumSampler
        from ..layer4.core.planner import Planner
        from ..layer4.core.generator import Generator
        from ..layer4.core.static_reviewer import StaticReviewer
        from ..layer4.core.dynamic_verifier import DynamicVerifier
        from ..layer4.core.semantic_critic import SemanticCritic
        from ..layer4.core.selector import Selector
        from ..layer4.core.optimization_specialist import OptimizationSpecialist
        from ..layer4.core.promotion_manager import PromotionManager
        from ..layer4.core.failure_analyzer import FailureAnalyzer
        from ..layer4.core.strategy_learner import StrategyLearner
        from ..layer4.core.meta_learner import MetaLearner

        self._intent_interpreter = IntentInterpreter(config=self.config)
        self._curriculum_sampler = CurriculumSampler(config=self.config)
        self._planner = Planner(llm_client=self._llm_client, config=self.config)
        self._generator = Generator(llm_client=self._llm_client, config=self.config)
        self._static_reviewer = StaticReviewer(config=self.config)
        self._dynamic_verifier = DynamicVerifier(sandbox=self._sandbox, config=self.config)
        self._semantic_critic = SemanticCritic(llm_client=self._llm_client, config=self.config)
        self._selector = Selector(config=self.config)
        self._optimization_specialist = OptimizationSpecialist(
            performance_tracker=self._performance_tracker,
            llm_client=self._llm_client,
            config=self.config,
        )
        self._promotion_manager = PromotionManager(ledger=self._ledger, config=self.config)
        self._failure_analyzer = FailureAnalyzer(config=self.config)
        self._strategy_learner = StrategyLearner(
            performance_tracker=self._performance_tracker,
            skill_tracker=self._skill_tracker,
            config=self.config,
        )
        self._meta_learner = MetaLearner(
            performance_tracker=self._performance_tracker,
            skill_tracker=self._skill_tracker,
            config=self.config,
        )
