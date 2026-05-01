"""analytics/embedding_index.py — Semantic search with track filtering.

~305–430 lines.  STATEFUL — maintains in-memory index.

CRITICAL: Novelty is 3-dimensional.  Each dimension prevents a different
gaming vector.  Do not collapse to a single scalar.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = ["EmbeddingIndex", "NoveltyResult", "SearchResult"]


@dataclass(frozen=True)
class SearchResult:
    """A single result from a semantic search query."""

    record_id: str
    record_type: str
    similarity: float
    track_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NoveltyResult:
    """3-dimensional novelty check result.

    Each dimension prevents a different gaming vector:
      - track_local: within-track near-duplicate detection
      - global_novelty: across all tracks/languages (catches language variants)
      - structural: test signature similarity (catches paraphrases)
    """

    track_local: float = 1.0
    global_novelty: float = 1.0
    structural: float = 1.0
    is_novel: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def composite(self) -> float:
        """Informational composite — do NOT use as sole gating criterion."""
        return min(self.track_local, self.global_novelty, self.structural)


@dataclass
class _EmbeddingRecord:
    """Internal record stored in the index."""

    record_id: str
    record_type: str
    track_id: Optional[str]
    embedding: list[float]
    text_hash: str
    test_signature_hash: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class EmbeddingIndex:
    """FAISS/numpy semantic search with track filtering and multi-dimensional
    novelty checking.

    Uses a simple cosine-similarity approach.  In production, replace the
    brute-force search with FAISS HNSW for scalability.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.85,
        novelty_track_threshold: float = 0.80,
        novelty_global_threshold: float = 0.75,
        novelty_structural_threshold: float = 0.90,
    ) -> None:
        self._records: list[_EmbeddingRecord] = []
        self._similarity_threshold = similarity_threshold
        self._novelty_track_threshold = novelty_track_threshold
        self._novelty_global_threshold = novelty_global_threshold
        self._novelty_structural_threshold = novelty_structural_threshold
        self._dirty_count = 0
        self._rebuild_threshold = 5000

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(
        self,
        text: str,
        record_type: Optional[str] = None,
        k: int = 10,
        track_id: Optional[str] = None,
    ) -> list[SearchResult]:
        """Semantic search with optional track filter."""
        if not self._records:
            return []

        query_emb = self._embed(text)
        scored: list[tuple[float, _EmbeddingRecord]] = []

        for rec in self._records:
            if record_type and rec.record_type != record_type:
                continue
            if track_id and rec.track_id and rec.track_id != track_id:
                continue
            sim = self._cosine_similarity(query_emb, rec.embedding)
            scored.append((sim, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sim, rec in scored[:k]:
            results.append(
                SearchResult(
                    record_id=rec.record_id,
                    record_type=rec.record_type,
                    similarity=sim,
                    track_id=rec.track_id,
                    metadata=rec.metadata,
                )
            )
        return results

    def check_novelty(
        self,
        candidate_text: str,
        track_id: str,
        thresholds: Optional[dict[str, float]] = None,
        test_signature: Optional[str] = None,
    ) -> NoveltyResult:
        """3-dimensional novelty check (composite verdict, NOT a single scalar).

        Dimensions:
          1. track_local: within-track near-duplicate detection
          2. global_novelty: across all tracks/languages
          3. structural: test signature similarity (catches paraphrases)
        """
        th_track = (thresholds or {}).get("track", self._novelty_track_threshold)
        th_global = (thresholds or {}).get("global", self._novelty_global_threshold)
        th_struct = (thresholds or {}).get("structural", self._novelty_structural_threshold)

        candidate_emb = self._embed(candidate_text)
        candidate_hash = self._text_hash(candidate_text)
        sig_hash = self._text_hash(test_signature) if test_signature else None

        # Dimension 1: Track-local
        track_max_sim = 0.0
        for rec in self._records:
            if rec.track_id == track_id:
                sim = self._cosine_similarity(candidate_emb, rec.embedding)
                track_max_sim = max(track_max_sim, sim)
        track_local = 1.0 - track_max_sim

        # Dimension 2: Global (all tracks)
        global_max_sim = 0.0
        for rec in self._records:
            sim = self._cosine_similarity(candidate_emb, rec.embedding)
            global_max_sim = max(global_max_sim, sim)
        global_novelty = 1.0 - global_max_sim

        # Dimension 3: Structural (test signature)
        structural = 1.0
        if sig_hash:
            for rec in self._records:
                if rec.test_signature_hash == sig_hash:
                    structural = 0.0  # Exact test signature match
                    break
                if rec.test_signature_hash:
                    # Partial match via embedding
                    sim = self._cosine_similarity(candidate_emb, rec.embedding)
                    if sim > th_struct:
                        structural = min(structural, 1.0 - sim)

        is_novel = (
            track_local >= (1.0 - th_track)
            and global_novelty >= (1.0 - th_global)
            and structural >= (1.0 - th_struct)
        )

        return NoveltyResult(
            track_local=track_local,
            global_novelty=global_novelty,
            structural=structural,
            is_novel=is_novel,
            details={
                "track_max_similarity": track_max_sim,
                "global_max_similarity": global_max_sim,
                "thresholds": {"track": th_track, "global": th_global, "structural": th_struct},
            },
        )

    def add(
        self,
        record_id: str,
        text: str,
        record_type: str,
        track_id: Optional[str] = None,
        test_signature: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Embed and index a new record.  Uses delta loading on restart."""
        embedding = self._embed(text)
        rec = _EmbeddingRecord(
            record_id=record_id,
            record_type=record_type,
            track_id=track_id,
            embedding=embedding,
            text_hash=self._text_hash(text),
            test_signature_hash=self._text_hash(test_signature) if test_signature else None,
            metadata=metadata or {},
        )
        self._records.append(rec)
        self._dirty_count += 1
        if self._dirty_count >= self._rebuild_threshold:
            self._check_rebuild_needed()

    def rebuild_all(self, records: list[dict[str, Any]]) -> int:
        """Full rebuild from database records.  Returns count of indexed records."""
        self._records.clear()
        self._dirty_count = 0
        for rec_data in records:
            self.add(
                record_id=rec_data["record_id"],
                text=rec_data["text"],
                record_type=rec_data["record_type"],
                track_id=rec_data.get("track_id"),
                test_signature=rec_data.get("test_signature"),
                metadata=rec_data.get("metadata", {}),
            )
        return len(self._records)

    def persist(self) -> dict[str, Any]:
        """Serialize the index for persistence.  Returns metadata dict."""
        return {
            "record_count": len(self._records),
            "dirty_count": self._dirty_count,
        }

    def get_stats(self) -> dict[str, Any]:
        """Return index health statistics."""
        track_counts: dict[str, int] = {}
        type_counts: dict[str, int] = {}
        for rec in self._records:
            track_counts[rec.track_id or "global"] = (
                track_counts.get(rec.track_id or "global", 0) + 1
            )
            type_counts[rec.record_type] = type_counts.get(rec.record_type, 0) + 1
        return {
            "total_records": len(self._records),
            "dirty_count": self._dirty_count,
            "by_track": track_counts,
            "by_type": type_counts,
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _embed(self, text: str) -> list[float]:
        """Compute embedding vector for text.

        Placeholder: uses a simple hash-based pseudo-embedding.
        In production, replace with a real embedding model call.
        """
        h = hashlib.sha256(text.encode()).digest()
        # Create a 64-dimension pseudo-embedding from hash bytes
        vec = [float(b) / 255.0 for b in h[:32]]
        vec.extend([float(b) / 255.0 for b in h[16:48]])
        # Normalize
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b) or not a:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _text_hash(text: str) -> str:
        """SHA-256 hex digest of text."""
        return hashlib.sha256(text.encode()).hexdigest()

    def _check_rebuild_needed(self) -> None:
        """HNSW quality monitoring — trigger rebuild if needed."""
        self._dirty_count = 0
        # In production: check HNSW recall quality, trigger full rebuild if degraded
