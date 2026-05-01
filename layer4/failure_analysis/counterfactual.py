"""counterfactual.py — Generates counterfactual patches.

Failure submodule 4.  Uses anonymous sandboxing for benchmark workflows.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["Counterfactual"]


@dataclass(frozen=True)
class CounterfactualPatch:
    """A counterfactual: what-if the code had been different."""
    patch_id: str
    candidate_id: str
    original_snippet: str
    patched_snippet: str
    hypothesis: str
    would_pass: bool | None  # None if not sandbox-verified
    confidence: float


@dataclass
class Counterfactual:
    """Generates counterfactual patches for failed candidates.

    In benchmark mode, uses anonymous sandboxing (no identity leakage).

    Dependencies:
      - llm_client (Layer 2): for patch generation
      - sandbox (Layer 2): for verification
    """

    llm_client: Any = None
    sandbox: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    def generate(
        self,
        candidates: list[Any],
        task: Any,
        is_benchmark: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate counterfactual patches for failed candidates.

        Returns list of patch dicts.
        """
        patches = []

        for candidate in candidates:
            code = getattr(candidate, "code", "")
            cid = getattr(candidate, "candidate_id", "")

            if not code:
                continue

            patch = self._generate_patch(candidate, task, is_benchmark)
            if patch:
                patches.append(patch)

        return patches

    def _generate_patch(
        self,
        candidate: Any,
        task: Any,
        is_benchmark: bool,
    ) -> dict[str, Any] | None:
        """Generate a single counterfactual patch."""
        code = getattr(candidate, "code", "")
        cid = getattr(candidate, "candidate_id", "")
        task_desc = "[anonymous]" if is_benchmark else getattr(task, "objective", "")[:200]

        # Generate hypothesis and patch via LLM.
        if self.llm_client:
            try:
                prompt = (
                    f"This code failed for: {task_desc}\n\n"
                    f"```\n{code[:1000]}\n```\n\n"
                    f"What minimal change would fix it? Provide:\n"
                    f"1. The flawed section\n"
                    f"2. The corrected section\n"
                    f"3. Why this would work"
                )
                response = self.llm_client.generate(prompt=prompt, max_tokens=400)
                text = getattr(response, "text", str(response))
                parts = text.split("\n", 2)
                original = parts[0][:200] if parts else code[:200]
                patched = parts[1][:200] if len(parts) > 1 else "# corrected version"
                hypothesis = parts[2][:200] if len(parts) > 2 else "Fix identified."
            except Exception:
                return None
        else:
            # Heuristic: suggest common fixes.
            original = code[:100]
            patched = "# TODO: apply correction"
            hypothesis = "Address the failing condition."

        # Optionally verify the patch in sandbox.
        would_pass = None
        if self.sandbox and not is_benchmark:
            would_pass = self._verify_patch(patched, task)

        return {
            "patch_id": str(uuid.uuid4()),
            "candidate_id": cid,
            "original_snippet": original,
            "patched_snippet": patched,
            "hypothesis": hypothesis,
            "would_pass": would_pass,
            "confidence": 0.4 if would_pass is None else (0.8 if would_pass else 0.2),
            "is_benchmark": is_benchmark,
        }

    def _verify_patch(self, patched_code: str, task: Any) -> bool | None:
        """Verify if the patched code would pass tests."""
        tests = getattr(task, "tests", None)
        language = getattr(task, "language", "python")
        if not tests or not self.sandbox:
            return None
        try:
            result = self.sandbox.run(code=patched_code, tests=tests, language=language)
            return result.get("all_passed", False) if isinstance(result, dict) else bool(result)
        except Exception:
            return None
