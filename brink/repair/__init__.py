"""Repair: what Brink does when safety drift is detected.

In-training (Brink): alarm-triggered policies (halt, rollback to the last safe LoRA snapshot, erosion guard)
in `controller`, and the erosion guard (gradient surgery against the monitor's objective J) in `guard`.
Baseline: refusal-direction anchoring (ProCon) in `anchor`.
Post-hoc (SafeTune baselines): ReSta and reference-direction steering in `posthoc` (needs `safetune`).
"""

from brink.repair.anchor import RefusalAnchor
from brink.repair.controller import POLICIES, RepairController, SnapshotBuffer
from brink.repair.guard import ErosionGuard

__all__ = ["POLICIES", "ErosionGuard", "RefusalAnchor", "RepairController", "SnapshotBuffer"]
