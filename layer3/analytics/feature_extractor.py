"""analytics/feature_extractor.py — ~50 named features from code + evaluation.

~120–170 lines.  PURE / stateless — no multi-track changes.
No internal state; callable from anywhere.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["FeatureExtractor"]


@dataclass(frozen=True)
class FeatureVector:
    """Immutable container for extracted features."""

    features: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def get(self, name: str, default: float = 0.0) -> float:
        return self.features.get(name, default)

    def keys(self) -> list[str]:
        return list(self.features.keys())


class FeatureExtractor:
    """Stateless feature extractor — ~50 named features from code and evaluation results.

    Features are grouped into categories:
      - code_structural: line count, function count, class count, etc.
      - code_quality: cyclomatic complexity, nesting depth, etc.
      - test_signals: pass rate, test count, edge case coverage, etc.
      - runtime_signals: execution time, memory usage, scaling behavior, etc.
      - meta_signals: attempt number, task level, language, etc.
    """

    # Standard feature names (50 features)
    FEATURE_NAMES: tuple[str, ...] = (
        # Code structural (10)
        "line_count", "function_count", "class_count", "import_count",
        "comment_ratio", "blank_line_ratio", "max_function_length",
        "avg_function_length", "parameter_count_max", "nesting_depth_max",
        # Code quality (10)
        "cyclomatic_complexity", "cognitive_complexity", "duplication_ratio",
        "magic_number_count", "dead_code_lines", "type_annotation_ratio",
        "docstring_coverage", "lint_warning_count", "lint_error_count",
        "maintainability_index",
        # Test signals (10)
        "test_pass_rate", "test_count", "visible_test_pass_rate",
        "hidden_test_pass_rate", "edge_case_pass_rate", "mutation_score",
        "assertion_density", "test_coverage_estimate", "timeout_count",
        "error_count",
        # Runtime signals (10)
        "execution_time_ms", "memory_peak_mb", "scaling_exponent",
        "gc_collections", "io_operations", "cpu_time_ms",
        "wall_time_ms", "output_size_bytes", "exit_code", "retry_count",
        # Meta signals (10)
        "attempt_number", "task_level_numeric", "language_index",
        "candidate_index", "temperature_used", "token_count_prompt",
        "token_count_completion", "generation_cost_usd", "plan_reuse",
        "pattern_count_applied",
    )

    def extract(
        self,
        code: str,
        evaluation: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> FeatureVector:
        """Extract features from source code, evaluation results, and metadata."""
        features: dict[str, float] = {}
        eval_data = evaluation or {}
        meta = metadata or {}

        # Code structural features
        lines = code.split("\n")
        non_empty = [ln for ln in lines if ln.strip()]
        features["line_count"] = float(len(lines))
        features["function_count"] = float(len(re.findall(r"^\s*def\s+", code, re.MULTILINE)))
        features["class_count"] = float(len(re.findall(r"^\s*class\s+", code, re.MULTILINE)))
        features["import_count"] = float(len(re.findall(r"^\s*(?:import|from)\s+", code, re.MULTILINE)))

        comment_lines = sum(1 for ln in lines if ln.strip().startswith("#"))
        features["comment_ratio"] = comment_lines / max(1, len(non_empty))
        blank_lines = sum(1 for ln in lines if not ln.strip())
        features["blank_line_ratio"] = blank_lines / max(1, len(lines))

        # Function lengths
        func_starts = [i for i, ln in enumerate(lines) if re.match(r"\s*def\s+", ln)]
        func_lengths = []
        for idx, start in enumerate(func_starts):
            end = func_starts[idx + 1] if idx + 1 < len(func_starts) else len(lines)
            func_lengths.append(end - start)
        features["max_function_length"] = float(max(func_lengths)) if func_lengths else 0.0
        features["avg_function_length"] = (
            sum(func_lengths) / len(func_lengths) if func_lengths else 0.0
        )

        # Parameter counts
        params = re.findall(r"def\s+\w+\((.*?)\)", code, re.DOTALL)
        param_counts = [len([p for p in sig.split(",") if p.strip()]) for sig in params]
        features["parameter_count_max"] = float(max(param_counts)) if param_counts else 0.0

        # Nesting depth
        max_indent = 0
        for ln in lines:
            if ln.strip():
                indent = len(ln) - len(ln.lstrip())
                max_indent = max(max_indent, indent // 4)
        features["nesting_depth_max"] = float(max_indent)

        # Code quality features (from evaluation or heuristic)
        features["cyclomatic_complexity"] = float(eval_data.get("cyclomatic_complexity", 0))
        features["cognitive_complexity"] = float(eval_data.get("cognitive_complexity", 0))
        features["duplication_ratio"] = float(eval_data.get("duplication_ratio", 0.0))
        features["magic_number_count"] = float(len(re.findall(r"(?<!\w)\d{2,}(?!\w)", code)))
        features["dead_code_lines"] = float(eval_data.get("dead_code_lines", 0))
        features["type_annotation_ratio"] = float(eval_data.get("type_annotation_ratio", 0.0))
        features["docstring_coverage"] = float(eval_data.get("docstring_coverage", 0.0))
        features["lint_warning_count"] = float(eval_data.get("lint_warnings", 0))
        features["lint_error_count"] = float(eval_data.get("lint_errors", 0))
        features["maintainability_index"] = float(eval_data.get("maintainability_index", 50.0))

        # Test signals
        features["test_pass_rate"] = float(eval_data.get("test_pass_rate", 0.0))
        features["test_count"] = float(eval_data.get("test_count", 0))
        features["visible_test_pass_rate"] = float(eval_data.get("visible_test_pass_rate", 0.0))
        features["hidden_test_pass_rate"] = float(eval_data.get("hidden_test_pass_rate", 0.0))
        features["edge_case_pass_rate"] = float(eval_data.get("edge_case_pass_rate", 0.0))
        features["mutation_score"] = float(eval_data.get("mutation_score", 0.0))
        features["assertion_density"] = float(eval_data.get("assertion_density", 0.0))
        features["test_coverage_estimate"] = float(eval_data.get("test_coverage_estimate", 0.0))
        features["timeout_count"] = float(eval_data.get("timeout_count", 0))
        features["error_count"] = float(eval_data.get("error_count", 0))

        # Runtime signals
        for rt_key in (
            "execution_time_ms", "memory_peak_mb", "scaling_exponent",
            "gc_collections", "io_operations", "cpu_time_ms",
            "wall_time_ms", "output_size_bytes", "exit_code", "retry_count",
        ):
            features[rt_key] = float(eval_data.get(rt_key, 0.0))

        # Meta signals
        features["attempt_number"] = float(meta.get("attempt_number", 1))
        features["task_level_numeric"] = float(meta.get("task_level_numeric", 1))
        features["language_index"] = float(meta.get("language_index", 0))
        features["candidate_index"] = float(meta.get("candidate_index", 0))
        features["temperature_used"] = float(meta.get("temperature", 0.7))
        features["token_count_prompt"] = float(meta.get("prompt_tokens", 0))
        features["token_count_completion"] = float(meta.get("completion_tokens", 0))
        features["generation_cost_usd"] = float(meta.get("cost_usd", 0.0))
        features["plan_reuse"] = 1.0 if meta.get("plan_reused") else 0.0
        features["pattern_count_applied"] = float(meta.get("patterns_applied", 0))

        return FeatureVector(features=features, metadata=meta)

    def get_feature_names(self) -> list[str]:
        """Return the canonical list of feature names."""
        return list(self.FEATURE_NAMES)
