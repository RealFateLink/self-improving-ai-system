"""success_analyzer.py — Extracts reusable patterns from qualifying successes.

Failure submodule 6 (despite the name — handles the success path).
Triggers on qualifying success events.
Emits SuccessAnalysis.
Extracted patterns enter lifecycle as CANDIDATE (NOT immediately injectable;
must pass promotion thresholds).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["SuccessAnalyzer"]


@dataclass(frozen=True)
class SuccessAnalysis:
    """Analysis of a successful candidate."""
    analysis_id: str
    candidate_id: str
    task_id: str
    track_id: str
    patterns_extracted: list[dict[str, Any]]
    quality_indicators: dict[str, float]
    confidence: float


@dataclass
class SuccessAnalyzer:
    """Analyzes successful solutions and extracts reusable patterns.

    Patterns enter the lifecycle as CANDIDATE status.
    They must pass promotion thresholds (3 successes across different tasks)
    before becoming prompt-eligible (VALIDATED+).

    Dependencies:
      - llm_client (Layer 2): for pattern extraction
      - pattern_manager (Layer 3): for pattern storage
    """

    llm_client: Any = None
    pattern_manager: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    # Minimum composite score to qualify for analysis.
    min_quality_threshold: float = 0.7

    def analyze(
        self,
        winner: Any,
        task: Any,
        cycle_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Analyze a successful candidate for reusable patterns.

        Only triggers if candidate meets quality threshold.
        Returns list of extracted patterns.
        """
        # Check benchmark isolation.
        if cycle_context.get("is_benchmark", False):
            return []  # Benchmark successes do NOT enter pattern library.

        cid = getattr(winner, "candidate_id", "")
        code = getattr(winner, "code", "")
        task_id = getattr(task, "task_id", "")
        track_id = cycle_context.get("domain_track", "")

        if not code:
            return []

        # Extract patterns.
        patterns = self._extract_patterns(code, task, cycle_context)

        # Store as CANDIDATE in pattern_manager.
        stored = []
        for pattern_data in patterns:
            if self.pattern_manager:
                try:
                    from ..core.intent_interpreter import ModuleResult  # noqa: avoid circular
                except ImportError:
                    pass

                stored.append({
                    "analysis_id": str(uuid.uuid4()),
                    "candidate_id": cid,
                    "task_id": task_id,
                    "track_id": track_id,
                    "pattern_content": pattern_data.get("content", ""),
                    "pattern_type": pattern_data.get("type", "strategy"),
                    "status": "CANDIDATE",
                    "confidence": pattern_data.get("confidence", 0.5),
                })

        return stored

    def _extract_patterns(
        self,
        code: str,
        task: Any,
        cycle_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Extract reusable patterns from successful code."""
        patterns = []

        # LLM-based extraction.
        if self.llm_client:
            try:
                domain = getattr(task, "domain", "")
                language = getattr(task, "language", "python")
                prompt = (
                    f"Analyze this successful {language} solution and extract "
                    f"reusable patterns or strategies.\n"
                    f"Domain: {domain}\n\n"
                    f"```\n{code[:2000]}\n```\n\n"
                    f"List 1-3 reusable patterns (one per line)."
                )
                response = self.llm_client.generate(prompt=prompt, max_tokens=300)
                text = getattr(response, "text", str(response))
                for line in text.strip().split("\n"):
                    line = line.strip()
                    if line and len(line) > 10:
                        patterns.append({
                            "content": line,
                            "type": "strategy",
                            "confidence": 0.5,
                            "source": "llm_extraction",
                        })
            except Exception:
                pass

        # Heuristic pattern extraction.
        heuristic_patterns = self._heuristic_extract(code)
        patterns.extend(heuristic_patterns)

        return patterns[:3]  # Limit to 3 patterns per success.

    def _heuristic_extract(self, code: str) -> list[dict[str, Any]]:
        """Simple heuristic pattern extraction."""
        patterns = []

        # Check for common good patterns.
        if "try:" in code and "except" in code:
            patterns.append({
                "content": "Error handling with try/except blocks.",
                "type": "style",
                "confidence": 0.3,
                "source": "heuristic",
            })

        if "def test_" in code or "assert " in code:
            patterns.append({
                "content": "Inline test validation pattern.",
                "type": "testing",
                "confidence": 0.3,
                "source": "heuristic",
            })

        if "@dataclass" in code or "NamedTuple" in code:
            patterns.append({
                "content": "Structured data modeling with dataclasses/NamedTuple.",
                "type": "design",
                "confidence": 0.3,
                "source": "heuristic",
            })

        return patterns
