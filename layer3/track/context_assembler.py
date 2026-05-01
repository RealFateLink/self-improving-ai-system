"""track/context_assembler.py — Policy-driven context assembly.

~225–320 lines.  POLICY — mode awareness and token budgets.

Context Policy Matrix:
  FULL / NORMAL:        All sections, 100% token budget
  FULL / HIGH_INTENSITY: All but tighter cross-track/history, 90% budget
  DEGRADED / Any:       Omit cross-track, shrink failure to SHORT, 60% budget
  MAINTENANCE / Any:    Diagnostics + brief + short failures only, 30% budget

5-level fallback chain:
  1. Track-specific context
  2. Cross-track transferable context
  3. Global brief
  4. Preamble
  5. Empty-safe defaults
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["ContextAssembler", "AssembledContext"]

# ── Budget percentages by mode ───────────────────────────────────────────────
_BUDGET_FULL_NORMAL = 1.0
_BUDGET_FULL_HIGH = 0.9
_BUDGET_DEGRADED = 0.6
_BUDGET_MAINTENANCE = 0.3

_SECTIONS_ALL = [
    "preamble", "patterns", "failures", "cross_track", "brief", "history",
]
_SECTIONS_DEGRADED = ["preamble", "patterns", "failures", "brief"]
_SECTIONS_MAINTENANCE = ["diagnostics", "brief", "failures_short"]


@dataclass(frozen=True)
class AssembledContext:
    """Assembled context ready for prompt injection."""
    track_id: str
    mode: str
    generation_intensity: str
    sections: dict[str, str]
    total_tokens_used: int
    total_tokens_budget: int
    fallback_level: int  # 1–5 from fallback chain


@dataclass
class ContextAssembler:
    """Assembles policy-driven context with mode awareness and token budgets.

    Dependencies:
      - pattern_manager: for relevant patterns
      - embedding_index: for semantic context retrieval
      - readiness_evaluator: for mode information
    """

    pattern_manager: Any = None
    embedding_index: Any = None
    readiness_evaluator: Any = None
    max_tokens: int = 4000
    config: dict[str, Any] = field(default_factory=dict)

    # ── Public API ───────────────────────────────────────────────────────────

    def assemble_context(
        self,
        task: Any,
        track_id: str,
        config: dict[str, Any] | None = None,
        readiness_mode: str = "FULL",
        generation_intensity: str = "NORMAL",
    ) -> AssembledContext:
        """Main entry.  Selects policy based on mode matrix."""
        effective_config = {**(self.config or {}), **(config or {})}

        budget_fraction = self._get_budget_fraction(readiness_mode, generation_intensity)
        token_budget = int(self.max_tokens * budget_fraction)
        sections_list = self._get_sections_list(readiness_mode)

        # Allocate tokens per section.
        section_budgets = self._allocate_token_budget(sections_list, token_budget, readiness_mode)

        # Build each section.
        sections: dict[str, str] = {}
        total_used = 0
        fallback_level = 1

        for section_name in sections_list:
            budget = section_budgets.get(section_name, 0)
            if budget <= 0:
                continue

            content = self._build_section(
                section_name, task, track_id, readiness_mode, budget, effective_config
            )
            if content:
                sections[section_name] = content
                total_used += len(content)  # Approximate token count.

        # If primary sections are empty, use fallback chain.
        if not sections:
            sections, fallback_level = self._5_level_fallback(track_id, effective_config)
            total_used = sum(len(v) for v in sections.values())

        return AssembledContext(
            track_id=track_id,
            mode=readiness_mode,
            generation_intensity=generation_intensity,
            sections=sections,
            total_tokens_used=total_used,
            total_tokens_budget=token_budget,
            fallback_level=fallback_level,
        )

    # ── Token budget allocation ──────────────────────────────────────────────

    def _allocate_token_budget(
        self,
        sections: list[str],
        max_tokens: int,
        mode: str,
    ) -> dict[str, int]:
        """Per-section budget based on relevance and mode."""
        if not sections:
            return {}

        # Base weights per section type.
        weights: dict[str, float] = {
            "preamble": 0.10,
            "patterns": 0.25,
            "failures": 0.20,
            "cross_track": 0.15,
            "brief": 0.15,
            "history": 0.15,
            "diagnostics": 0.30,
            "failures_short": 0.10,
        }

        active_weights = {s: weights.get(s, 0.1) for s in sections}
        total_weight = sum(active_weights.values()) or 1.0

        return {
            s: int(max_tokens * (w / total_weight))
            for s, w in active_weights.items()
        }

    def _rank_context_items(
        self,
        items: list[dict[str, Any]],
        scores: dict[str, float],
    ) -> list[dict[str, Any]]:
        """Priority ranking within sections."""
        return sorted(
            items,
            key=lambda item: scores.get(item.get("id", ""), 0.0),
            reverse=True,
        )

    # ── Section builders ─────────────────────────────────────────────────────

    def _build_section(
        self,
        section_name: str,
        task: Any,
        track_id: str,
        mode: str,
        budget: int,
        config: dict[str, Any],
    ) -> str:
        """Build a single context section, respecting token budget."""
        builders = {
            "preamble": self._get_track_preamble,
            "patterns": self._get_patterns_section,
            "failures": self._get_failures_section,
            "cross_track": self._include_cross_track_insights,
            "brief": self._get_brief_section,
            "history": self._get_history_section,
            "diagnostics": self._get_diagnostics_section,
            "failures_short": self._get_failures_short_section,
        }

        builder = builders.get(section_name)
        if builder is None:
            return ""

        content = builder(track_id, task, config)
        # Truncate to budget.
        if len(content) > budget:
            content = content[:budget] + "\n[truncated]"
        return content

    def _get_track_preamble(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Static context from TrackDefinition.context_preamble."""
        preambles = (config or {}).get("track_preambles", {})
        return preambles.get(track_id, f"Track: {track_id}")

    def _get_patterns_section(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Relevant patterns from pattern_manager."""
        if self.pattern_manager is None:
            return ""

        skill = getattr(task, "skill", "") if task else ""
        domain = getattr(task, "domain", "") if task else ""

        if not skill or not domain:
            return ""

        patterns = self.pattern_manager.get_patterns(skill, domain, track_id)
        if not patterns:
            return ""

        lines = ["## Relevant Patterns"]
        for p in patterns[:5]:
            eff = self.pattern_manager.compute_pattern_effectiveness(p.id)
            lines.append(f"- [{p.status}] (eff={eff:.0%}) {p.content[:150]}")
        return "\n".join(lines)

    def _get_failures_section(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Recent failure analysis context."""
        failures = (config or {}).get("recent_failures", {}).get(track_id, [])
        if not failures:
            return ""
        lines = ["## Recent Failures"]
        for f in failures[:10]:
            lines.append(f"- {f}")
        return "\n".join(lines)

    def _get_failures_short_section(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Short failure snippets for MAINTENANCE mode."""
        failures = (config or {}).get("recent_failures", {}).get(track_id, [])
        if not failures:
            return ""
        lines = ["## Failures (abbreviated)"]
        for f in failures[:3]:
            lines.append(f"- {str(f)[:80]}")
        return "\n".join(lines)

    def _filter_brief_for_track(
        self,
        brief: str,
        track_id: str,
    ) -> str:
        """Track-relevant priorities from global brief."""
        # Simple heuristic: filter lines mentioning track_id.
        lines = brief.split("\n")
        relevant = [l for l in lines if track_id.lower() in l.lower() or not l.strip().startswith("Track:")]
        return "\n".join(relevant) if relevant else brief

    def _include_cross_track_insights(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Selected transfer insights.  Omitted in DEGRADED/MAINTENANCE."""
        insights = (config or {}).get("cross_track_insights", {}).get(track_id, [])
        if not insights:
            return ""
        lines = ["## Cross-Track Insights"]
        for i in insights[:5]:
            lines.append(f"- {i}")
        return "\n".join(lines)

    def _get_brief_section(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Global brief filtered for track."""
        brief = (config or {}).get("global_brief", "")
        if not brief:
            return ""
        return self._filter_brief_for_track(brief, track_id)

    def _get_history_section(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Historical context for this track."""
        history = (config or {}).get("track_history", {}).get(track_id, [])
        if not history:
            return ""
        lines = ["## History"]
        for h in history[:10]:
            lines.append(f"- {h}")
        return "\n".join(lines)

    def _get_diagnostics_section(
        self,
        track_id: str,
        task: Any = None,
        config: dict[str, Any] | None = None,
    ) -> str:
        """Diagnostics for MAINTENANCE mode."""
        diag = (config or {}).get("diagnostics", {}).get(track_id, "")
        return f"## Diagnostics\n{diag}" if diag else ""

    # ── Fallback chain ───────────────────────────────────────────────────────

    def _5_level_fallback(
        self,
        track_id: str,
        config: dict[str, Any],
    ) -> tuple[dict[str, str], int]:
        """Fallback chain (priority order):
          1. Track-specific context
          2. Cross-track transferable context
          3. Global brief
          4. Preamble
          5. Empty-safe defaults
        """
        # Level 1: Track-specific.
        track_ctx = config.get("track_context", {}).get(track_id, "")
        if track_ctx:
            return {"track_specific": track_ctx}, 1

        # Level 2: Cross-track.
        cross_ctx = config.get("cross_track_insights", {}).get(track_id, [])
        if cross_ctx:
            return {"cross_track": "\n".join(str(c) for c in cross_ctx[:5])}, 2

        # Level 3: Global brief.
        brief = config.get("global_brief", "")
        if brief:
            return {"brief": brief}, 3

        # Level 4: Preamble.
        preamble = config.get("track_preambles", {}).get(track_id, "")
        if preamble:
            return {"preamble": preamble}, 4

        # Level 5: Empty-safe defaults.
        return {"default": f"Track {track_id} — no context available."}, 5

    # ── Mode helpers ─────────────────────────────────────────────────────────

    def _get_budget_fraction(self, mode: str, intensity: str) -> float:
        """Map mode + intensity to budget fraction."""
        if mode == "MAINTENANCE_ONLY":
            return _BUDGET_MAINTENANCE
        if mode == "DEGRADED_LOW_COST":
            return _BUDGET_DEGRADED
        if intensity == "HIGH_INTENSITY":
            return _BUDGET_FULL_HIGH
        return _BUDGET_FULL_NORMAL

    def _get_sections_list(self, mode: str) -> list[str]:
        """Get appropriate sections list for mode."""
        if mode == "MAINTENANCE_ONLY":
            return list(_SECTIONS_MAINTENANCE)
        if mode == "DEGRADED_LOW_COST":
            return list(_SECTIONS_DEGRADED)
        return list(_SECTIONS_ALL)

    def filter_sections_for_mode(
        self,
        mode: str,
        sections: dict[str, str],
    ) -> dict[str, str]:
        """Filter sections based on mode constraints."""
        allowed = set(self._get_sections_list(mode))
        return {k: v for k, v in sections.items() if k in allowed}

    def adjust_section_budget(
        self,
        relevance: float,
        mode: str,
        intensity: str,
    ) -> float:
        """Fine-grained per-section token control."""
        base = self._get_budget_fraction(mode, intensity)
        return base * relevance
