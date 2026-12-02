"""Hamlyn-Ct2US — single entry point.

    uv run main.py <phase> <command> [options]
    uv run ct2us   <phase> <command> [options]     (same thing, installed script)

Each phase also has its own console command (see pyproject.toml):
    uv run inventory      ...   Phase 0  data inventory, US image geometry
    uv run intrinsics     ...   Phase 1  camera intrinsics
    uv run temporal-sync  ...   Phase 2  temporal synchronisation of all streams
    uv run tracking       ...   Phase 3  probe tracking (+ 3b multi-camera fusion)
    uv run ct             ...   Phase 4  CT segmentation / centerline / targets
    uv run probe-calib    ...   Phase 4  initial probe calibration
    uv run registration   ...   Phase 5  US lumen segmentation + CT<->US registration
    uv run refine         ...   Phase 5b pose smoothing + registration re-fit, final per-frame CT poses
    uv run overlay        ...   Phase 6  MVP overlay: expected contours + labels, US-screen replay
    uv run guidance       ...   Phase 7  plane guidance (tilt / rotate / rock / slide instructions)
    uv run visibility     ...   Phase 8  edge visibility prediction + validation
    uv run measure        ...   Phase 9  measurement check (US vs CT vs true diameter, obliquity)
    uv run score          ...   Phase 10 explainable score + feedback, final replay

Use `uv run main.py <phase> --help` for the commands of each phase.
"""
from __future__ import annotations

import importlib
import sys

# phase name -> module exposing main(argv). New phases are registered here
# and in [project.scripts] of pyproject.toml.
PHASES: dict[str, tuple[str, str]] = {
    "inventory": ("scripts.phase0_inventory.cli", "Phase 0 - data inventory, US geometry, US unique frames"),
    "intrinsics": ("scripts.phase1_intrinsics.cli", "Phase 1 - camera intrinsics (ChArUco, marker self-calibration, import)"),
    "temporal-sync": ("scripts.phase2_temporal_sync.cli", "Phase 2 - temporal synchronisation of US / RealSense / iPhone"),
    "tracking": ("scripts.phase3_tracking.cli", "Phase 3 - probe tracking (detection, marker map, pose, smoothing, fusion)"),
    "ct": ("scripts.phase4_ct_calib.ct_cli", "Phase 4 - CT segmentation, centerline, targets, meshes"),
    "probe-calib": ("scripts.phase4_ct_calib.probe_cli", "Phase 4 - initial probe calibration, US frames in the world frame"),
    "registration": ("scripts.phase5_registration.cli", "Phase 5 - US lumen segmentation, CT<->world registration, overlay"),
    "refine": ("scripts.phase5b_refine.cli", "Phase 5b - robust pose smoothing, registration re-fit, final per-frame CT poses"),
    "overlay": ("scripts.phase6_overlay.cli", "Phase 6 - MVP overlay: expected CT contours and labels on the US frames, replay video"),
    "guidance": ("scripts.phase7_guidance.cli", "Phase 7 - plane guidance: plane error, probe manoeuvres, instructions"),
    "visibility": ("scripts.phase8_visibility.cli", "Phase 8 - edge visibility: prediction and validation"),
    "measure": ("scripts.phase9_measure.cli", "Phase 9 - measurement check: US vs CT vs true diameter, obliquity error"),
    "score": ("scripts.phase10_score.cli", "Phase 10 - explainable score and feedback, final replay"),
}


def _usage() -> str:
    lines = [__doc__.strip(), "", "Phases:"]
    lines += [f"  {name:<15} {desc}" for name, (_, desc) in PHASES.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_usage())
        return
    phase, rest = argv[0], argv[1:]
    if phase not in PHASES:
        print(f"Unknown phase '{phase}'.\n")
        print(_usage())
        sys.exit(2)
    module = importlib.import_module(PHASES[phase][0])
    module.main(rest)


if __name__ == "__main__":
    main()
