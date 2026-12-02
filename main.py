"""Hamlyn-Ct2US — single entry point.

    uv run main.py <phase> <command> [options]
    uv run ct2us   <phase> <command> [options]     (same thing, installed script)

Each phase also has its own console command (see pyproject.toml):
    uv run inventory      ...   Phase 0  data inventory, US image geometry
    uv run intrinsics     ...   Phase 1  camera intrinsics
    uv run temporal-sync  ...   Phase 2  temporal synchronisation of all streams
    uv run tracking       ...   Phase 3  probe tracking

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
    "tracking": ("scripts.phase3_tracking.cli", "Phase 3 - probe tracking (detection, marker map, pose, smoothing)"),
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
