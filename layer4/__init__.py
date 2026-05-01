"""Layer 4 — Core Module Layer.

Execution + interpretation pipeline.  Sits above Layer 3 services and below
Layer 5 orchestration.  Contains the 13-stage learning pipeline plus 6 failure
analysis submodules.

Key rule: Layer 4 interprets Layer 3 measurements and emits proposals —
it cannot override Layer 3 outputs directly.
"""
from __future__ import annotations
