"""root_cause_detector.py — Clusters failures into chains, supports drift detection.

Failure submodule 3.  Runs on Layer 5-controlled cadence
(every 500 cycles normal, every 1000 in economy).
"""
from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["RootCauseDetector"]


@dataclass(frozen=True)
class FailureCluster:
    """A cluster of related failures."""
    cluster_id: str
    root_cause: str
    failure_count: int
    representative_ids: list[str]
    drift_detected: bool
    confidence: float
    first_seen_cycle: int
    last_seen_cycle: int


@dataclass
class RootCauseDetector:
    """Clusters failures and detects failure drift.

    Processes the full failure window on each run (window-based job,
    no data lost even if cadence is missed).

    Dependencies:
      - embedding_index (Layer 3): for failure similarity
    """

    embedding_index: Any = None
    config: dict[str, Any] = field(default_factory=dict)

    similarity_threshold: float = 0.80
    min_cluster_size: int = 3

    _failure_buffer: list[dict[str, Any]] = field(default_factory=list)
    _clusters: list[FailureCluster] = field(default_factory=list)

    def detect(
        self,
        candidates: list[Any],
        verifications: list[Any],
        task: Any,
    ) -> list[dict[str, Any]]:
        """Record failures for later clustering.

        This is the per-cycle entry: just buffers failures.
        Actual clustering happens in cluster() on cadence.
        """
        verify_map = {getattr(v, "candidate_id", ""): v for v in verifications}

        for candidate in candidates:
            cid = getattr(candidate, "candidate_id", "")
            v = verify_map.get(cid)
            if v and not getattr(v, "all_passed", False):
                self._failure_buffer.append({
                    "candidate_id": cid,
                    "task_id": getattr(task, "task_id", ""),
                    "code_snippet": getattr(candidate, "code", "")[:200],
                    "failure_info": self._extract_failure_info(v),
                    "track_id": getattr(task, "track_id", ""),
                })

        return []  # Per-cycle: no clusters emitted.

    def cluster(self, cycle: int) -> list[dict[str, Any]]:
        """Run full clustering on the failure buffer.

        Called on cadence by Layer 5 (every 500/1000 cycles).
        Processes the FULL window — no data lost on missed runs.
        """
        if len(self._failure_buffer) < self.min_cluster_size:
            return []

        # Simple clustering: group by failure signature similarity.
        clusters = self._build_clusters()
        self._clusters = clusters

        # Detect drift.
        drift_clusters = self._detect_drift(clusters)

        results = []
        for cluster in clusters:
            results.append({
                "cluster_id": cluster.cluster_id,
                "root_cause": cluster.root_cause,
                "failure_count": cluster.failure_count,
                "drift_detected": cluster.drift_detected,
                "confidence": cluster.confidence,
                "first_seen": cluster.first_seen_cycle,
                "last_seen": cluster.last_seen_cycle,
            })

        # Clear processed buffer.
        self._failure_buffer.clear()
        return results

    def _build_clusters(self) -> list[FailureCluster]:
        """Build failure clusters by signature similarity."""
        if not self._failure_buffer:
            return []

        # Extract failure signatures.
        signatures: dict[str, list[dict[str, Any]]] = {}
        for failure in self._failure_buffer:
            sig = self._compute_signature(failure)
            signatures.setdefault(sig, []).append(failure)

        clusters = []
        for sig, failures in signatures.items():
            if len(failures) >= self.min_cluster_size:
                clusters.append(FailureCluster(
                    cluster_id=str(uuid.uuid4()),
                    root_cause=sig,
                    failure_count=len(failures),
                    representative_ids=[f.get("candidate_id", "") for f in failures[:5]],
                    drift_detected=False,
                    confidence=min(0.9, 0.3 + len(failures) * 0.05),
                    first_seen_cycle=0,
                    last_seen_cycle=0,
                ))

        return clusters

    def _detect_drift(self, clusters: list[FailureCluster]) -> list[FailureCluster]:
        """Detect failure drift — new failure patterns emerging."""
        # Compare current clusters with previous.
        prev_causes = {c.root_cause for c in self._clusters}
        drifted = []
        for cluster in clusters:
            if cluster.root_cause not in prev_causes:
                drifted.append(FailureCluster(
                    cluster_id=cluster.cluster_id,
                    root_cause=cluster.root_cause,
                    failure_count=cluster.failure_count,
                    representative_ids=cluster.representative_ids,
                    drift_detected=True,
                    confidence=cluster.confidence,
                    first_seen_cycle=cluster.first_seen_cycle,
                    last_seen_cycle=cluster.last_seen_cycle,
                ))
        return drifted

    def _compute_signature(self, failure: dict[str, Any]) -> str:
        """Compute a failure signature for clustering."""
        info = failure.get("failure_info", "")
        # Simple approach: use first error keyword.
        keywords = info.lower().split()[:5]
        return " ".join(sorted(set(keywords))) if keywords else "unknown"

    def _extract_failure_info(self, verification: Any) -> str:
        """Extract failure description from verification result."""
        outcomes = getattr(verification, "test_outcomes", ())
        failed = [o for o in outcomes if not o.passed]
        if not failed:
            return "unknown_failure"
        return "; ".join(f"{o.test_name}:{o.error[:50]}" for o in failed[:3])
