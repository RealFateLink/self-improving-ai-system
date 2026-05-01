"""narrator.py — Creates failure narratives and canonical lessons.

Failure submodule 1.  Produces structured narratives with applicability tags.
Anonymous prompting for benchmark cycles (CycleContext.is_benchmark=True).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["Narrator"]


@dataclass(frozen=True)
class Narrative:
    """A structured failure narrative."""
    narrative_id: str
    summary: str
    detailed_description: str
    lesson: str
    applicability_tags: list[str]
    track_id: str
    is_benchmark: bool
    confidence: float
    retention_class: str = "PERMANENT"


@dataclass
class Narrator:
    """Creates failure narratives with canonical lessons.

    In benchmark mode, uses anonymous prompting to prevent identity leakage.

    Dependencies:
      - llm_client (Layer 2): for narrative generation
    """

    llm_client: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    def narrate(
        self,
        candidates: list[Any],
        verifications: list[Any],
        task: Any,
        is_benchmark: bool = False,
    ) -> list[dict[str, Any]]:
        """Create narratives for failed candidates.

        Returns list of narrative dicts.
        """
        narratives = []
        verify_map = {getattr(v, "candidate_id", ""): v for v in verifications}

        for candidate in candidates:
            cid = getattr(candidate, "candidate_id", "")
            verification = verify_map.get(cid)

            if verification and getattr(verification, "all_passed", False):
                continue  # Skip passed candidates.

            narrative = self._create_narrative(candidate, verification, task, is_benchmark)
            narratives.append(narrative)

        return narratives

    def _create_narrative(
        self,
        candidate: Any,
        verification: Any,
        task: Any,
        is_benchmark: bool,
    ) -> dict[str, Any]:
        """Create a single failure narrative."""
        code = getattr(candidate, "code", "")[:500]
        cid = getattr(candidate, "candidate_id", "")
        task_id = getattr(task, "task_id", "")

        # Build failure description.
        failure_info = ""
        if verification:
            outcomes = getattr(verification, "test_outcomes", ())
            failed_tests = [o for o in outcomes if not o.passed]
            failure_info = "; ".join(
                f"{o.test_name}: {o.error[:100]}" for o in failed_tests[:3]
            )

        if is_benchmark:
            # Anonymous: strip task identity.
            task_desc = "benchmark task"
            code = "[code redacted for benchmark isolation]"
        else:
            task_desc = getattr(task, "objective", task_id)[:200]

        # Generate narrative via LLM or heuristic.
        if self.llm_client:
            try:
                prompt = (
                    f"Analyze this failure and extract a canonical lesson.\n"
                    f"Task: {task_desc}\n"
                    f"Failures: {failure_info}\n"
                    f"Code snippet: {code[:300]}\n"
                    f"Provide: 1-sentence summary, detailed description, and lesson."
                )
                response = self.llm_client.generate(prompt=prompt, max_tokens=300)
                text = getattr(response, "text", str(response))
                parts = text.split("\n", 2)
                summary = parts[0] if parts else "Failure occurred."
                detail = parts[1] if len(parts) > 1 else ""
                lesson = parts[2] if len(parts) > 2 else summary
            except Exception:
                summary = f"Candidate {cid} failed."
                detail = failure_info
                lesson = f"Avoid approach that led to: {failure_info[:100]}"
        else:
            summary = f"Candidate {cid} failed verification."
            detail = failure_info or "No specific failure information."
            lesson = f"Review approach for task type: {getattr(task, 'domain', 'unknown')}"

        tags = self._extract_applicability_tags(candidate, verification, task)

        return {
            "narrative_id": str(uuid.uuid4()),
            "summary": summary,
            "detailed_description": detail,
            "lesson": lesson,
            "applicability_tags": tags,
            "candidate_id": cid,
            "is_benchmark": is_benchmark,
            "confidence": 0.5,
            "retention_class": "PERMANENT",
        }

    def _extract_applicability_tags(
        self,
        candidate: Any,
        verification: Any,
        task: Any,
    ) -> list[str]:
        """Extract tags for lesson applicability filtering."""
        tags = []
        domain = getattr(task, "domain", "")
        language = getattr(task, "language", "")
        difficulty = getattr(task, "difficulty", "")

        if domain:
            tags.append(f"domain:{domain}")
        if language:
            tags.append(f"language:{language}")
        if difficulty:
            tags.append(f"difficulty:{difficulty}")

        # Tag by failure type.
        if verification:
            if getattr(verification, "is_infrastructure_failure", False):
                tags.append("type:infrastructure")
            else:
                tags.append("type:logic")

        return tags
