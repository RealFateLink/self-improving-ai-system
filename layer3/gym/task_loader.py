"""gym/task_loader.py — Loads tasks from disk with auto-detection.

~225–320 lines.  DATA — loads from filesystem.

Auto-detects layout mode:
  - LEGACY: gym_data/{language}/{level}/
  - MULTITRACK: gym_data/{track}/{language}/{level}/
  - MIXED_INVALID: both → error unless migration_mode flag is set.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Optional

__all__ = ["TaskLoader", "LayoutMode"]


class LayoutMode(StrEnum):
    LEGACY = "legacy"
    MULTITRACK = "multitrack"
    MIXED_INVALID = "mixed_invalid"


@dataclass
class TaskLoader:
    """Loads tasks from the gym_data/ directory hierarchy.

    Supports LEGACY and MULTITRACK layouts.  Auto-detects which is in use
    and raises on MIXED_INVALID unless migration_mode is enabled.
    """

    gym_path: Path
    config: Any = None
    migration_mode: bool = False
    _layout: Optional[LayoutMode] = None
    _tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    _by_track: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gym_path = Path(self.gym_path)
        self._layout = self._detect_layout()
        if self._layout == LayoutMode.MIXED_INVALID and not self.migration_mode:
            raise ValueError(
                f"MIXED_INVALID layout detected at {self.gym_path}. "
                "Both track dirs and language dirs found at top level. "
                "Set migration_mode=True to load multi-track first and ignore legacy duplicates."
            )
        self._load_all()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_tasks(
        self,
        skill: Optional[str] = None,
        domain: Optional[str] = None,
        level: Optional[str] = None,
        track_id: Optional[str] = None,
        language: Optional[str] = None,
        exclude: Optional[set[str]] = None,
    ) -> list[dict[str, Any]]:
        """Fully filtered retrieval."""
        exclude = exclude or set()
        results = []
        for task_id, task in self._tasks.items():
            if task_id in exclude:
                continue
            if track_id and task.get("track_id") != track_id:
                continue
            if skill and skill not in task.get("skill_tags", []):
                continue
            if domain and task.get("domain") != domain:
                continue
            if level and task.get("level") != level:
                continue
            if language and task.get("language") != language:
                continue
            results.append(task)
        return results

    def get_tasks_for_track(
        self, track_id: str, level: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Convenience method — filters by track and optional level."""
        return self.get_tasks(track_id=track_id, level=level)

    def get_existing_code(self, task_id: str) -> Optional[str]:
        """For F3+ tasks — retrieve existing code from task metadata."""
        task = self._tasks.get(task_id)
        if task and "existing_code" in task:
            return task["existing_code"]
        return None

    def get_task(self, task_id: str) -> Optional[dict[str, Any]]:
        return self._tasks.get(task_id)

    def get_all_task_ids(self) -> list[str]:
        return list(self._tasks.keys())

    def get_track_task_ids(self, track_id: str) -> list[str]:
        return list(self._by_track.get(track_id, []))

    @property
    def layout(self) -> LayoutMode:
        return self._layout or LayoutMode.LEGACY

    @property
    def task_count(self) -> int:
        return len(self._tasks)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _detect_layout(self) -> LayoutMode:
        """Detect directory layout by checking top-level children."""
        if not self.gym_path.exists():
            return LayoutMode.LEGACY

        children = {d.name for d in self.gym_path.iterdir() if d.is_dir()}
        # Known track names (from EngineeringTrack enum)
        known_tracks = {
            "core_algorithms", "ai_ml", "web_dev", "api_microservices",
            "data_engineering", "security", "networking", "game_dev",
            "devops", "os", "embedded_systems", "compiler_design",
            "distributed_systems", "database_internals", "mobile_dev",
        }
        # Known language names
        known_languages = {
            "python", "javascript", "typescript", "rust", "go",
            "java", "c", "cpp", "kotlin", "swift", "bash", "sql",
        }

        has_tracks = bool(children & known_tracks)
        has_languages = bool(children & known_languages)

        if has_tracks and has_languages:
            return LayoutMode.MIXED_INVALID
        if has_tracks:
            return LayoutMode.MULTITRACK
        return LayoutMode.LEGACY

    def _load_all(self) -> None:
        """Load all tasks from the detected layout."""
        if self._layout == LayoutMode.MULTITRACK or (
            self._layout == LayoutMode.MIXED_INVALID and self.migration_mode
        ):
            self._load_multitrack()
        else:
            self._load_legacy()

    def _load_multitrack(self) -> None:
        """Load from gym_data/{track}/{language}/{level}/"""
        for track_dir in sorted(self.gym_path.iterdir()):
            if not track_dir.is_dir():
                continue
            track_id = track_dir.name
            for lang_dir in sorted(track_dir.iterdir()):
                if not lang_dir.is_dir():
                    continue
                language = lang_dir.name
                for level_dir in sorted(lang_dir.iterdir()):
                    if not level_dir.is_dir():
                        continue
                    level = level_dir.name
                    self._load_tasks_from_dir(
                        level_dir, track_id=track_id, language=language, level=level
                    )

    def _load_legacy(self) -> None:
        """Load from gym_data/{language}/{level}/"""
        default_track = "core_algorithms"
        for lang_dir in sorted(self.gym_path.iterdir()):
            if not lang_dir.is_dir():
                continue
            language = lang_dir.name
            for level_dir in sorted(lang_dir.iterdir()):
                if not level_dir.is_dir():
                    continue
                level = level_dir.name
                self._load_tasks_from_dir(
                    level_dir, track_id=default_track, language=language, level=level
                )

    def _load_tasks_from_dir(
        self,
        directory: Path,
        track_id: str,
        language: str,
        level: str,
    ) -> None:
        """Load task JSON files from a directory."""
        for task_file in sorted(directory.glob("*.json")):
            try:
                with open(task_file) as f:
                    task_data = json.load(f)
                task_id = task_data.get("task_id", task_file.stem)
                task_data.setdefault("task_id", task_id)
                task_data.setdefault("track_id", track_id)
                task_data.setdefault("language", language)
                task_data.setdefault("level", level)
                task_data["_source_path"] = str(task_file)
                self._tasks[task_id] = task_data
                self._by_track.setdefault(track_id, []).append(task_id)
            except (json.JSONDecodeError, OSError):
                pass  # Skip malformed files
