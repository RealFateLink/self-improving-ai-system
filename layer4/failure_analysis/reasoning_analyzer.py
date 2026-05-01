"""reasoning_analyzer.py — Creates reasoning corrections.

Failure submodule 2.  Strips task identity in benchmark mode.
Corrections are retrievable immediately via embeddings; stored immediately.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["ReasoningAnalyzer"]


@dataclass(frozen=True)
class ReasoningCorrection:
    """A correction to flawed reasoning."""
    correction_id: str
    flawed_reasoning: str
    corrected_reasoning: str
    applicable_patterns: list[str]
    confidence: float
    track_id: str
    is_benchmark: bool


@dataclass
class ReasoningAnalyzer:
    """Analyzes reasoning flaws and produces corrections.

    Corrections are stored immediately and retrievable via embedding search.
    In benchmark mode, task identity is stripped from corrections.

    Dependencies:
      - llm_client (Layer 2): for reasoning analysis
    """

    llm_client: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    def analyze(
        self,
        candidates: list[Any],
        verifications: list[Any],
        task: Any,
        is_benchmark: bool = False,
    ) -> list[dict[str, Any]]:
        """Analyze reasoning flaws for failed candidates.

        Returns list of correction dicts.
        """
        corrections = []
        verify_map = {getattr(v, "candidate_id", ""): v for v in verifications}

        for candidate in candidates:
            cid = getattr(candidate, "candidate_id", "")
            verification = verify_map.get(cid)

            if verification and getattr(verification, "all_passed", False):
                continue

            correction = self._analyze_reasoning(candidate, verification, task, is_benchmark)
            if correction:
                corrections.append(correction)

        return corrections

    def _analyze_reasoning(
        self,
        candidate: Any,
        verification: Any,
        task: Any,
        is_benchmark: bool,
    ) -> dict[str, Any] | None:
        """Analyze a single candidate's reasoning."""
        code = getattr(candidate, "code", "")
        task_desc = getattr(task, "objective", "") if not is_benchmark else "anonymous task"

        # Identify the flaw.
        failed_tests = []
        if verification:
            outcomes = getattr(verification, "test_outcomes", ())
            failed_tests = [o for o in outcomes if not o.passed]

        if not failed_tests and not code:
            return None

        failure_desc = "; ".join(
            f"{o.test_name}: {o.error[:80]}" for o in failed_tests[:3]
        ) if failed_tests else "Unknown failure."

        # Generate correction.
        if self.llm_client:
            try:
                prompt = (
                    f"The following code was generated for: {task_desc[:200]}\n"
                    f"It failed because: {failure_desc}\n"
                    f"Code: {code[:500]}\n\n"
                    f"What was the flawed reasoning? What should the correct reasoning be?"
                )
                response = self.llm_client.generate(prompt=prompt, max_tokens=300)
                text = getattr(response, "text", str(response))
                parts = text.split("\n", 1)
                flawed = parts[0] if parts else failure_desc
                corrected = parts[1] if len(parts) > 1 else "Apply correct approach."
            except Exception:
                flawed = failure_desc
                corrected = "Review the failing test conditions and adjust logic."
        else:
            flawed = failure_desc
            corrected = "Ensure code handles the test conditions properly."

        return {
            "correction_id": str(uuid.uuid4()),
            "flawed_reasoning": flawed,
            "corrected_reasoning": corrected,
            "applicable_patterns": self._extract_patterns(candidate, task),
            "confidence": 0.5,
            "track_id": getattr(task, "track_id", ""),
            "is_benchmark": is_benchmark,
            "retention_class": "PERMANENT",
        }

    def _extract_patterns(self, candidate: Any, task: Any) -> list[str]:
        """Extract applicable pattern identifiers."""
        patterns = []
        domain = getattr(task, "domain", "")
        if domain:
            patterns.append(f"domain:{domain}")
        skill = getattr(task, "skill", "")
        if skill:
            patterns.append(f"skill:{skill}")
        return patterns
