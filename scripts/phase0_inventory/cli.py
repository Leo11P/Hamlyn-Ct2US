"""Phase 0 CLI — `uv run inventory <command>`.

Commands
  scan          metadata + timeline of every file in DATA/
  us-geometry   US sector geometry (apex, radii, px/mm) for one/all sessions
  us-frames     unique-frame detection on the US capture (60 fps -> ~14 Hz)
  all           everything above, for all sessions
"""
from __future__ import annotations

import argparse
import json

from ..common.config import add_config_arg, load_config
from ..common.streams import session_streams


def _session_args(p):
    p.add_argument("--session", default="all", help="session name from config.toml, or 'all' (default)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="inventory", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan", help="metadata + timeline of all recordings")
    _session_args(sub.add_parser("us-geometry", help="US sector geometry"))
    _session_args(sub.add_parser("us-frames", help="US unique-frame detection"))
    sub.add_parser("all", help="scan + us-geometry + us-frames for all sessions")
    return ap


def cmd_scan(cfg):
    from . import inventory

    inv = inventory.scan(cfg)
    for p in inventory.write_reports(cfg, inv):
        print(f"wrote {p}")
    bad = [e["file"] for e in inv["files"] if str(e.get("status", "")).startswith("error")]
    if bad:
        print("[warn] unreadable files (still syncing?):", *bad, sep="\n  ")


def cmd_us_geometry(cfg, session):
    from . import us_geometry

    for s in cfg.session_names(session):
        st = session_streams(cfg, s, only=["us"]).get("us")
        if st is None:
            continue
        g = us_geometry.run(cfg, st, s)
        print(f"[{s}] apex={[round(v, 1) for v in g['apex_px']]}  r_top={g['r_top_px']:.1f}px  r_bottom={g['r_bottom_px']:.1f}px  "
              f"{g['px_per_mm']:.4f} px/mm  probe R={g['probe_radius_mm']:.1f} mm  FOV={g['fov_deg']:.1f} deg")


def cmd_us_frames(cfg, session):
    from . import us_frames

    for s in cfg.session_names(session):
        st = session_streams(cfg, s, only=["us"]).get("us")
        if st is None:
            continue
        summ = us_frames.run(cfg, st, s)
        print(f"[{s}] " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items() if k != "video"}))


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "scan":
        cmd_scan(cfg)
    elif args.cmd == "us-geometry":
        cmd_us_geometry(cfg, args.session)
    elif args.cmd == "us-frames":
        cmd_us_frames(cfg, args.session)
    elif args.cmd == "all":
        cmd_scan(cfg)
        cmd_us_geometry(cfg, "all")
        cmd_us_frames(cfg, "all")


if __name__ == "__main__":
    main()
