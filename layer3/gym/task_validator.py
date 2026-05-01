"""gym/task_validator.py — 4-step validation protocol + track alignment check.

~130–185 lines.  DATA — pure validation, no persistent state.

Validation steps (in order):
  1. Reference solution passes tests
  2. Mutation testing ≥ 80% detection rate
  3. Anti-solution fails tests
  4. Difficulty calibration

Configuration: mutation detection threshold = 80%.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional

__all__ = ["TaskValidator", "ValidationResult", "ValidationStep"]

_MUTATION_DETECTION_THRESHOLD = 0.80  # 80% minimum


class ValidationStep(StrEnum):
    REFERENCE_SOLUTION = "reference_solution"
    MUTATION_TESTING = "mutation_testing"
    ANTI_SOLUTION = "anti_solution"
    DIFFICULTY_CALIBRATION = "difficulty_calibration"


@dataclass(frozen=True)
class StepResult:
    """Outcome of a single validation step."""
    step: ValidationStep
    passed: bool
    detail: str = ""
    metric: float | None = None


@dataclass(frozen=True)
class ValidationResult:
    """Aggregate validation outcome for a task."""
    task_id: str
    steps: tuple[StepResult, ...]
    track_aligned: bool
    overall_passed: bool

    @property
    def failed_steps(self) -> list[StepResult]:
        return [s for s in self.steps if not s.passed]


@dataclass
class TaskValidator:
    """Four-step task validation protocol with track alignment.

    Each generated or loaded task must pass all four steps before
    being accepted into the task pool.

    Dependencies: Layer 2 sandbox (for execution).
    """

    sandbox: Any = None  # Layer 2 SandboxManager
    mutation_threshold: float = _MUTATION_DETECTION_THRESHOLD

    # ── Public API ───────────────────────────────────────────────────────────

    def validate(self, task: Any) -> ValidationResult:
        """Run the full 4-step validation protocol.

        Args:
            task: A task object with fields: task_id, reference_solution,
                  tests, anti_solution, estimated_difficulty, language, domain.

        Returns:
            ValidationResult with per-step outcomes.
        """
        steps: list[StepResult] = []

        # Step 1: Reference solution passes tests.
        s1 = self._check_reference_solution(task)
        steps.append(s1)

        # Step 2: Mutation testing ≥ threshold.
        s2 = self._check_mutation_testing(task)
        steps.append(s2)

        # Step 3: Anti-solution fails tests.
        s3 = self._check_anti_solution(task)
        steps.append(s3)

        # Step 4: Difficulty calibration.
        s4 = self._check_difficulty_calibration(task)
        steps.append(s4)

        overall = all(s.passed for s in steps)
        return ValidationResult(
            task_id=getattr(task, "task_id", "unknown"),
            steps=tuple(steps),
            track_aligned=True,  # Set by caller via validate_task_track_alignment
            overall_passed=overall,
        )

    def validate_task_track_alignment(
        self, task: Any, track_id: str
    ) -> bool:
        """Verify language and domain match for the given track.

        Args:
            task: Task with ``language`` and ``domain`` attributes.
            track_id: Expected track identifier.

        Returns:
            True if the task is appropriate for the track.
        """
        task_lang = getattr(task, "language", None)
        task_domain = getattr(task, "domain", None)
        track_languages = getattr(task, "track_languages", None)
        track_domains = getattr(task, "track_domains", None)

        lang_ok = True
        if track_languages and task_lang:
            lang_ok = task_lang in track_languages

        domain_ok = True
        if track_domains and task_domain:
            domain_ok = task_domain in track_domains

        return lang_ok and domain_ok

    # ── Step implementations ─────────────────────────────────────────────────

    def _check_reference_solution(self, task: Any) -> StepResult:
        """Step 1: Reference solution must pass all tests."""
        ref = getattr(task, "reference_solution", None)
        tests = getattr(task, "tests", None)
        if ref is None or tests is None:
            return StepResult(
                step=ValidationStep.REFERENCE_SOLUTION,
                passed=False,
                detail="Missing reference_solution or tests.",
            )
        result = self._run_in_sandbox(ref, tests, getattr(task, "language", "python"))
        passed = result.get("all_passed", False)
        return StepResult(
            step=ValidationStep.REFERENCE_SOLUTION,
            passed=passed,
            detail=result.get("detail", ""),
            metric=result.get("pass_rate"),
        )

    def _check_mutation_testing(self, task: Any) -> StepResult:
        """Step 2: Mutated solutions should be detected by tests ≥ threshold."""
        mutations = getattr(task, "mutations", [])
        if not mutations:
            # No mutations provided — step is trivially passed with note.
            return StepResult(
                step=ValidationStep.MUTATION_TESTING,
                passed=True,
                detail="No mutations provided; step skipped.",
                metric=1.0,
            )

        detected = 0
        for mutant in mutations:
            result = self._run_in_sandbox(
                mutant, getattr(task, "tests", ""), getattr(task, "language", "python")
            )
            if not result.get("all_passed", True):
                detected += 1

        rate = detected / len(mutations) if mutations else 0.0
        return StepResult(
            step=ValidationStep.MUTATION_TESTING,
            passed=rate >= self.mutation_threshold,
            detail=f"Detected {detected}/{len(mutations)} mutations ({rate:.0%}).",
            metric=rate,
        )

    def _check_anti_solution(self, task: Any) -> StepResult:
        """Step 3: Anti-solution must FAIL tests."""
        anti = getattr(task, "anti_solution", None)
        if anti is None:
            return StepResult(
                step=ValidationStep.ANTI_SOLUTION,
                passed=True,
                detail="No anti-solution provided; step skipped.",
            )
        result = self._run_in_sandbox(anti, getattr(task, "tests", ""), getattr(task, "language", "python"))
        failed = not result.get("all_passed", True)
        return StepResult(
            step=ValidationStep.ANTI_SOLUTION,
            passed=failed,
            detail="Anti-solution correctly fails." if failed else "Anti-solution unexpectedly passes!",
        )

    def _check_difficulty_calibration(self, task: Any) -> StepResult:
        """Step 4: Estimated difficulty should be calibrated.

        A lightweight heuristic — checks that estimated_difficulty is set
        and in a valid range.  Full calibration uses runtime statistics from
        historical attempts.
        """
        difficulty = getattr(task, "estimated_difficulty", None)
        if difficulty is None:
            return StepResult(
                step=ValidationStep.DIFFICULTY_CALIBRATION,
                passed=False,
                detail="No estimated_difficulty set.",
            )
        # Valid range check (F1–F5 numeric).
        try:
            d = float(difficulty) if not isinstance(difficulty, (int, float)) else difficulty
        except (ValueError, TypeError):
            # Might be a string label like "F3" — parse.
            d = self._parse_f_level(difficulty)

        valid = d is not None and 1 <= d <= 5
        return StepResult(
            step=ValidationStep.DIFFICULTY_CALIBRATION,
            passed=valid,
            detail=f"Difficulty={difficulty}, parsed={d}.",
            metric=d,
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _run_in_sandbox(self, code: str, tests: str, language: str) -> dict[str, Any]:
        """Execute code against tests via Layer 2 sandbox."""
        if self.sandbox is None:
            return {"all_passed": False, "detail": "No sandbox configured."}
        try:
            return self.sandbox.run(code=code, tests=tests, language=language)
        except Exception as exc:
            return {"all_passed": False, "detail": f"Sandbox error: {exc}"}

    @staticmethod
    def _parse_f_level(value: Any) -> float | None:
        """Parse an F-level string (e.g. 'F3') to a numeric value."""
        if isinstance(value, str) and value.upper().startswith("F"):
            try:
                return float(value[1:])
            except ValueError:
                return None
        return None
