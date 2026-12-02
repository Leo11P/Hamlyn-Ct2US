"""Phase 6 - MVP overlay (sweep 2).

For every posed US frame the CT lumen mesh (and the outer wall) is intersected with the US image plane
and the expected contours are drawn on the US image with their labels (main vessel, trifurcation and its
branches, side branches); the CBCT is resliced on the same plane.

  slice    expected contours of every posed frame -> contours.npz, contours_index.csv
  render   montage (render.png) and, with --video, the replay video in the US-screen layout (replay.mp4)
  run      slice + render --video

Examples:
  uv run overlay run
  uv run overlay render --frames 1034 1199
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from ..common.config import add_config_arg, load_config
from ..common.io import read_csv_columns, save_json, write_csv
from ..common.streams import session_streams
from ..common.video import iter_frames
from .scene import PHASE, Scene, load_contours, save_contours


def _session(cfg, a):
    return a.session if getattr(a, "session", None) not in (None, "all") else cfg.session_names("all")[0]


def new_frames(cfg, session) -> tuple[np.ndarray, np.ndarray]:
    c = read_csv_columns(cfg.out("phase0_inventory", "us_frames", f"{session}.csv", mkdir=False))
    f = np.asarray(c["frame"], float).astype(int)
    t = np.asarray(c["unix_time"], float)
    new = np.asarray(c["is_new"], float).astype(bool)
    return f[new], t[new]


def status_lines(S, k) -> list:
    if k is None:
        return [("no pose", (0, 0, 255))]
    w = float(S.weight[k])
    return [(f"US frame {S.frames[k]}   t = {S.t[k] - S.t[0]:5.1f} s", (255, 255, 255)),
            ("tracking OK" if w >= 0.5 else "tracking glitch: pose interpolated", (0, 255, 0) if w >= 0.5 else (0, 165, 255))]


def cmd_slice(cfg, a):
    session = _session(cfg, a)
    S = Scene(cfg, session)
    allc, rows = [], []
    for k in range(len(S.frames)):
        cs = S.contours(k)
        allc += cs
        for c in cs:
            rows.append([c.frame, c.kind, c.label, c.branch, int(c.closed), round(c.eq_diameter_mm, 2), round(float(c.inside.mean()), 3), len(c.xy)])
    d = cfg.out(PHASE, session)
    save_contours(d / "contours.npz", allc)
    write_csv(d / "contours_index.csv", ["us_frame", "kind", "label", "branch", "closed", "eq_diameter_mm", "fraction_in_sector", "n_points"], rows)
    lum = [r for r in rows if r[1] == "lumen"]
    by = {}
    for r in lum:
        by.setdefault(r[2], set()).add(r[0])
    summ = {"posed_frames": len(S.frames), "frames_with_lumen": len({r[0] for r in lum}),
            "frames_per_label": {k: len(v) for k, v in sorted(by.items())}}
    save_json(d / "contours_summary.json", summ)
    print(f"[overlay] expected contours in {summ['frames_with_lumen']}/{len(S.frames)} posed frames; per label: {summ['frames_per_label']} "
          f"-> {d / 'contours.npz'}")


def cmd_render(cfg, a):
    from .display import Screen

    session = _session(cfg, a)
    S = Scene(cfg, session, need_cbct=True)
    C = load_contours(cfg.out(PHASE, session, "contours.npz", mkdir=False))
    scr = Screen(S)
    d = cfg.out(PHASE, session)
    render_replay(cfg, session, S, scr, C, d / "replay.mp4" if a.video else None, d / "render.png",
                  lambda k: status_lines(S, k), frames_montage=a.frames)


def render_replay(cfg, session, S, scr, C, video_path, montage_path, lines_fn, *, point_colors_fn=None, extra_fn=None,
                  panels_fn=None, frames_montage=None, fps=None, size=(1280, 720)):
    """Iterate over the unique US frames, compose the US-screen view, write the video and a montage."""
    nf, nt = new_frames(cfg, session)
    keep = set(nf.tolist())
    if frames_montage:
        sel = set(int(f) for f in frames_montage)
    else:
        lum_frames = sorted(f for f, cs in C.items() if any(c.kind == "lumen" and c.inside.mean() > 0.5 for c in cs))
        sel = set(lum_frames[j] for j in np.linspace(0, len(lum_frames) - 1, min(8, len(lum_frames))).astype(int))
    vw = None
    if video_path is not None:
        fps = fps or max(5.0, (len(nf) - 1) / (nt[-1] - nt[0]))
        vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    tiles = []
    st = session_streams(cfg, session, ["us"])["us"]
    for i, _, g in iter_frames(st.video, gray=True):
        if i not in keep or (vw is None and i not in sel):
            continue
        k = S.pos.get(int(i))
        cs = C.get(int(i), []) if k is not None else []
        pc = point_colors_fn(k, cs) if (point_colors_fn and k is not None) else None
        ex = (lambda im, k=k, cs=cs: extra_fn(im, k, cs)) if (extra_fn and k is not None) else None
        pn = None
        if panels_fn:
            if k is not None:
                pn = panels_fn(k)
            else:                                          # no pose: hold the last tracked pose (if any)
                j = int(np.searchsorted(S.frames, int(i))) - 1
                pn = panels_fn(j if j >= 0 else None, held=True)
        img = scr.compose(g, k, cs, point_colors=pc, lines=lines_fn(k), extra=ex, panels=pn)
        if vw is not None:
            vw.write(cv2.resize(img, size, interpolation=cv2.INTER_AREA))
        if i in sel:
            tiles.append(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
    if vw is not None:
        vw.release()
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(montage_path), np.vstack([np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)]))
    print(f"[render] montage -> {montage_path}" + (f"; replay video -> {video_path}" if vw is not None else ""))


def build_parser():
    ap = argparse.ArgumentParser(prog="overlay", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("slice", "render", "run"):
        q = sub.add_parser(c)
        q.add_argument("--session", default="all")
        q.add_argument("--video", action="store_true", help="render: also write the replay video")
        q.add_argument("--frames", type=int, nargs="*", help="render: US frames for the montage (default: 8 spread over the sweep)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "run":
        a.video = True
        cmd_slice(cfg, a)
        cmd_render(cfg, a)
        return
    {"slice": cmd_slice, "render": cmd_render}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
