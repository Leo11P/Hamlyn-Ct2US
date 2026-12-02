"""Phase 1 CLI — `uv run intrinsics <command>`.

Commands
  list            cameras in config.toml and the intrinsics available for each
  inspect-board   infer a ChArUco layout (squares, marker/square ratio) from a video
  charuco         ChArUco calibration of a camera (default videos from config.toml)
  marker-selfcal  EXPERIMENTAL focal self-calibration from single markers (biased, see README)
  import          import K/dist from a JSON/NPZ file
  manual          type intrinsics in, or derive them from the datasheet FOV
  show            print the active intrinsics (and all saved methods)

Examples
  uv run intrinsics inspect-board --board charuco_5x5
  uv run intrinsics charuco --camera iphone_leo
  uv run intrinsics charuco --camera iphone_leo --video DATA/x.MOV --board charuco_4x4
  uv run intrinsics manual --camera realsense --hfov 69.4 --vfov 42.5   # D435 RGB datasheet
  uv run intrinsics show
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..common.config import Config, add_config_arg, load_config
from ..common.io import load_json, save_json
from . import store


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="intrinsics", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="cameras and available intrinsics")

    p = sub.add_parser("inspect-board", help="infer ChArUco layout from a video")
    p.add_argument("--board", required=True, help="board name in config.toml ([boards.<name>])")
    p.add_argument("--video", help="video path (default: first camera video using this board)")
    p.add_argument("--samples", type=int, default=40, help="frames sampled from the video")
    p.add_argument("--square-mm", type=float, help="true square side, if known")

    p = sub.add_parser("charuco", help="ChArUco calibration")
    p.add_argument("--camera", required=True)
    p.add_argument("--video", action="append", help="video(s) to use (repeatable). Default: cameras.<cam>.charuco_videos")
    p.add_argument("--board", action="append", help="board name for each --video (repeatable, same order)")
    p.add_argument("--step-s", type=float, default=0.2, help="sample one frame every STEP seconds")
    p.add_argument("--all-frames", action="store_true", help="decode every frame (default: key frames only, much faster)")
    p.add_argument("--min-corners", type=int, default=10)
    p.add_argument("--max-views", type=int, default=80, help="views kept after diversity selection")
    p.add_argument("--max-frames", type=int, help="debug: stop after N sampled frames per video")
    p.add_argument("--model", choices=["standard", "k3-fixed", "radial", "rational"], default="radial",
                   help="distortion model: radial=k1,k2 (default, robust with partial coverage); "
                        "k3-fixed=k1,k2,p1,p2; standard=k1,k2,p1,p2,k3; rational=8 coeffs")
    p.add_argument("--no-activate", action="store_true", help="save as history only, do not make it the active intrinsics")

    p = sub.add_parser("marker-selfcal", help="EXPERIMENTAL: focal from single markers (biased low, see README)")
    p.add_argument("--camera", required=True)
    p.add_argument("--video", action="append", help="video(s) (repeatable). Default: cameras.<cam>.selfcal_videos")
    p.add_argument("--every", type=int, default=2, help="use one frame every N")
    p.add_argument("--min-side", type=float, default=14.0, help="min marker side [px]")
    p.add_argument("--f-range", type=float, nargs=2, default=[0.3, 2.5], metavar=("MIN", "MAX"),
                   help="focal search range as a fraction of the image width")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--activate", action="store_true", help="make it the active intrinsics (NOT recommended)")

    p = sub.add_parser("import", help="import intrinsics from a JSON/NPZ file")
    p.add_argument("--camera", required=True)
    p.add_argument("--file", required=True)
    p.add_argument("--method", default="imported")

    p = sub.add_parser("manual", help="type intrinsics in, or derive them from the nominal FOV")
    p.add_argument("--camera", required=True)
    for k in ("fx", "fy", "cx", "cy"):
        p.add_argument(f"--{k}", type=float)
    p.add_argument("--hfov", type=float, help="horizontal FOV [deg] (used if --fx is not given)")
    p.add_argument("--vfov", type=float, help="vertical FOV [deg] (used if --fy is not given; default fy = fx)")
    p.add_argument("--dist", type=float, nargs="*", default=[0, 0, 0, 0, 0])
    p.add_argument("--method", help="label (default: 'manual', or 'nominal-fov' with --hfov)")

    p = sub.add_parser("show", help="print intrinsics")
    p.add_argument("--camera")
    return ap


# ----------------------------------------------------------------------------
def _resolve_board(cfg: Config, name: str) -> dict:
    b = cfg.board(name)
    if all(b.get(k) for k in ("squares_x", "squares_y", "square_mm", "marker_mm")):
        return b
    inferred = cfg.out(store.PHASE_DIR, "boards", f"{name}.json", mkdir=False)
    if not inferred.exists():
        raise SystemExit(f"Board '{name}' is not fully specified in config.toml and has not been inferred yet.\n"
                         f"Run: uv run intrinsics inspect-board --board {name}")
    j = load_json(inferred)
    print(f"[board {name}] using inferred layout {j['squares_x']}x{j['squares_y']} ratio={j['marker_to_square_ratio']} ({j['units']})")
    return {**b, "squares_x": j["squares_x"], "squares_y": j["squares_y"], "square_mm": j["square_mm"],
            "marker_mm": j["marker_mm"], "legacy": j["legacy"], "inferred": True}


def cmd_list(cfg: Config):
    for name, cam in cfg.cameras.items():
        files = sorted(cfg.out(store.PHASE_DIR, mkdir=True).glob(f"{name}__*.json"))
        active = cfg.out(store.PHASE_DIR, f"{name}.json", mkdir=False)
        a = load_json(active)["method"] if active.exists() else "-"
        print(f"{name:<12} kind={cam.get('kind')} {cam.get('width')}x{cam.get('height')}  active={a}  "
              f"available={[f.stem.split('__')[1] for f in files]}")


def cmd_inspect_board(cfg: Config, a):
    from .board_inference import infer

    b = cfg.board(a.board)
    video = a.video
    if not video:
        for cam in cfg.cameras.values():
            for it in cam.get("charuco_videos", []):
                if it["board"] == a.board:
                    video = str(cfg.data_path(it["video"]))
                    break
            if video:
                break
    if not video:
        raise SystemExit("No video given and none associated with this board in config.toml")
    r = infer(video, b["dictionary"], a.samples, a.square_mm)
    out = save_json(cfg.out(store.PHASE_DIR, "boards", f"{a.board}.json"), r)
    print(f"[{a.board}] {r['squares_x']} x {r['squares_y']} squares, marker/square = {r['marker_to_square_ratio']:.2f}, "
          f"legacy={r['legacy']}  (rel. error {r['rel_error']:.4f}; next best {r['candidates'][1]['rel_error']:.3f})")
    print(f"           ChArUco corners detected: median {r['charuco_corners_detected_median']:.0f} / {r['charuco_corners_max']}")
    print(f"wrote {out}\nTo make it permanent, copy into config.toml [boards.{a.board}]: "
          f"squares_x = {r['squares_x']}, squares_y = {r['squares_y']}, legacy = {str(r['legacy']).lower()}, "
          f"square_mm = <measured>, marker_mm = <square_mm * {r['marker_to_square_ratio']:.2f}>")


def cmd_charuco(cfg: Config, a):
    import cv2

    from . import charuco

    cam = cfg.camera(a.camera)
    if a.video:
        boards = a.board or []
        if len(boards) not in (1, len(a.video)):
            raise SystemExit("Give one --board for all videos, or one per --video")
        boards = boards * len(a.video) if len(boards) == 1 else boards
        items = [(str(cfg.data_path(v)), _resolve_board(cfg, b)) for v, b in zip(a.video, boards)]
    else:
        items = [(str(cfg.data_path(it["video"])), _resolve_board(cfg, it["board"])) for it in cam.get("charuco_videos", [])]
    if not items:
        raise SystemExit(f"No ChArUco videos for camera '{a.camera}' (config.toml or --video)")
    r = charuco.calibrate(items, step_s=a.step_s, min_corners=a.min_corners, max_views=a.max_views, model=a.model, max_frames=a.max_frames,
                          keyframes=not a.all_frames)
    views = r.pop("_views")
    res = store.make_result(a.camera, "charuco", r.pop("K"), r.pop("dist"), r.pop("image_size"), **r,
                            boards={b["name"]: {k: b.get(k) for k in ("squares_x", "squares_y", "square_mm", "marker_mm", "legacy", "dictionary", "inferred")} for _, b in items})
    for p in store.save(cfg, res, activate=not a.no_activate):
        print(f"wrote {p}")
    cov = charuco.coverage_image(views, res["image_size"], np.array(res["K"]), np.array(res["dist"]))
    cv2.imwrite(str(cfg.out(store.PHASE_DIR, f"{a.camera}__charuco_coverage.png")), cov)
    print(store.summary_line(res))


def cmd_marker_selfcal(cfg: Config, a):
    from . import marker_selfcal

    cam = cfg.camera(a.camera)
    pm = cfg.section("probe_markers")
    videos = [str(cfg.data_path(v)) for v in (a.video or cam.get("selfcal_videos", []))]
    videos = [v for v in videos if Path(v).exists() and Path(v).stat().st_size > 10_000]
    if not videos:
        raise SystemExit(f"No videos for marker self-calibration of '{a.camera}'")
    r = marker_selfcal.selfcal(videos, dictionary=pm["dictionary"], ids=set(pm["ids"]), length_mm=float(pm["length_mm"]),
                               every=a.every, min_side=a.min_side, f_min_rel=a.f_range[0], f_max_rel=a.f_range[1],
                               bootstrap=a.bootstrap)
    res = store.make_result(a.camera, "marker-selfcal", r.pop("K"), r.pop("dist"), r.pop("image_size"), **r, videos=videos)
    for p in store.save(cfg, res, activate=a.activate):
        print(f"wrote {p}")
    png = cfg.out(store.PHASE_DIR, f"{a.camera}__marker-selfcal_profile.png")
    marker_selfcal.plot_profile(res, png)
    print(store.summary_line(res))
    lo, hi = res["bootstrap"]["f_p05_p95"]
    print(f"bootstrap 5-95%: {lo:.0f}-{hi:.0f} px   HFOV={res['hfov_deg']:.1f} deg   profile plot: {png}")
    print("WARNING: experimental. Validated on the iPhone against ChArUco, this estimator is strongly biased LOW\n"
          "(planar ChArUco markers: 2160 vs 3460 px; probe markers: 1570 vs 3460 px). Do not use it as the active\n"
          "intrinsics: prefer `intrinsics manual --hfov ...` or a ChArUco calibration.")


def cmd_import(cfg: Config, a):
    from .importers import read_file

    K, dist, size, extra = read_file(a.file)
    cam = cfg.camera(a.camera)
    size = size or (cam["width"], cam["height"])
    res = store.make_result(a.camera, a.method, K, dist, size, **extra)
    for p in store.save(cfg, res):
        print(f"wrote {p}")
    print(store.summary_line(res))


def cmd_manual(cfg: Config, a):
    cam = cfg.camera(a.camera)
    W, H = cam["width"], cam["height"]
    fx, fy = a.fx, a.fy
    extra = {}
    if fx is None:
        if a.hfov is None:
            raise SystemExit("Give --fx or --hfov")
        fx = W / 2 / np.tan(np.radians(a.hfov) / 2)
        extra["hfov_deg"] = a.hfov
    if fy is None:
        if a.vfov is not None:
            fy = H / 2 / np.tan(np.radians(a.vfov) / 2)
            extra["vfov_deg"] = a.vfov
        else:
            fy = fx
    method = a.method or ("nominal-fov" if a.hfov is not None and a.fx is None else "manual")
    K = np.array([[fx, 0, a.cx if a.cx is not None else (W - 1) / 2],
                  [0, fy, a.cy if a.cy is not None else (H - 1) / 2], [0, 0, 1]])
    res = store.make_result(a.camera, method, K, a.dist, (W, H), **extra)
    for p in store.save(cfg, res):
        print(f"wrote {p}")
    print(store.summary_line(res))


def cmd_show(cfg: Config, a):
    cams = [a.camera] if a.camera else list(cfg.cameras)
    d = cfg.out(store.PHASE_DIR)
    for c in cams:
        act = d / f"{c}.json"
        if act.exists():
            print("ACTIVE   " + store.summary_line(load_json(act)))
        for f in sorted(d.glob(f"{c}__*.json")):
            print("         " + store.summary_line(load_json(f)))
        if not act.exists():
            print(f"{c:<12} (no intrinsics yet)")


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    {
        "list": lambda: cmd_list(cfg),
        "inspect-board": lambda: cmd_inspect_board(cfg, a),
        "charuco": lambda: cmd_charuco(cfg, a),
        "marker-selfcal": lambda: cmd_marker_selfcal(cfg, a),
        "import": lambda: cmd_import(cfg, a),
        "manual": lambda: cmd_manual(cfg, a),
        "show": lambda: cmd_show(cfg, a),
    }[a.cmd]()


if __name__ == "__main__":
    main()
