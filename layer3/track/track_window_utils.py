"""track/track_window_utils.py — Shared track-relative windowing abstraction.

~60–85 lines.  PURE — no state, no dependencies beyond Layer 2.

CRITICAL CONSTRAINT: All track services MUST use these named window constants.
Direct cycle-count queries bypass this layer and risk metric drift between
services.  This is a hard implementation rule.
"""
from __future__ import annotations

from typing import Any, Sequence

__all__ = [
    "SHORT",
    "MEDIUM",
    "LONG",
    "get_track_window",
    "compute_trend",
    "compute_rolling_average",
    "cycles_since_improvement",
]

# ── Named window constants ───────────────────────────────────────────────────
SHORT: int = 100    # Track cycles
MEDIUM: int = 500   # Track cycles
LONG: int = 2000    # Track cycles


def get_track_window(
    track_id: str,
    window_name: str,
    metric: Sequence[float],
) -> list[float]:
    """Return data slice for the named window.

    Args:
        track_id: Track identifier (for logging/context).
        window_name: One of 'SHORT', 'MEDIUM', 'LONG'.
        metric: Full metric history (oldest → newest).

    Returns:
        Tail slice of ``metric`` corresponding to the window size.
    """
    size = _resolve_window(window_name)
    return list(metric[-size:])


def compute_trend(
    track_id: str,
    window_name: str,
    metric: Sequence[float],
) -> float:
    """Slope / improvement score over the window.

    Uses simple linear regression slope over the windowed data.
    Returns 0.0 if insufficient data (< 2 points).
    """
    data = get_track_window(track_id, window_name, metric)
    n = len(data)
    if n < 2:
        return 0.0

    # Simple least-squares slope.
    x_mean = (n - 1) / 2.0
    y_mean = sum(data) / n
    numerator = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(data))
    denominator = sum((i - x_mean) ** 2 for i in range(n))
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def compute_rolling_average(
    track_id: str,
    window_size: int,
    metric: Sequence[float],
) -> float:
    """Track-relative rolling average over the last ``window_size`` entries.

    Returns 0.0 if no data.
    """
    if not metric:
        return 0.0
    window = metric[-window_size:]
    return sum(window) / len(window)


def cycles_since_improvement(
    track_id: str,
    metric: Sequence[float],
    threshold: float = 0.01,
) -> int:
    """Count cycles since the metric improved by at least ``threshold``.

    Scans from newest to oldest.  Returns len(metric) if no improvement found.
    """
    if len(metric) < 2:
        return len(metric)

    for i in range(len(metric) - 1, 0, -1):
        if metric[i] - metric[i - 1] >= threshold:
            return len(metric) - 1 - i
    return len(metric)


# ── Internal ─────────────────────────────────────────────────────────────────

def _resolve_window(name: str) -> int:
    """Map window name to constant."""
    _map = {"SHORT": SHORT, "MEDIUM": MEDIUM, "LONG": LONG}
    result = _map.get(name.upper())
    if result is None:
        raise ValueError(f"Unknown window name {name!r}. Use SHORT, MEDIUM, or LONG.")
    return result
