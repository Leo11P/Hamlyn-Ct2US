"""Phase 2 CLI — `uv run temporal-sync <command>`.

Commands
  signals   compute activity signals for every stream of a session (cached .npz)
  align     estimate the clock offset of every stream w.r.t. the reference (default: us)
  table     frame-correspondence table (unique US frames -> nearest camera frames)
  run       signals + align + table
  show      print the current offsets

Offset convention:  t_reference = t_stream_nominal + offset_s

Examples
  uv run temporal-sync run --session sweep2
  uv run temporal-sync signals --session sweep2 --markers      # also probe-marker speed (slower)
  uv run temporal-sync align --session sweep1 --max-lag 10
  uv run temporal-sync align --session sweep1 --set iphone_leo=0.85   # manual override
"""
from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np

from ..common.config import Config, add_config_arg, load_config
from ..common.io import load_json, save_json
from ..common.streams import session_streams
from . import align, signals, table


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="temporal-sync", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--session", default="all", help="session name or 'all' (default)")
        p.add_argument("--streams", nargs="*", help="restrict to these streams")

    def sig_opts(p):
        p.add_argument("--markers", action="store_true", help="also compute probe-marker speed on cameras (slower)")
        p.add_argument("--force", action="store_true", help="recompute signals even if cached")

    def align_opts(p):
        p.add_argument("--reference", default="us")
        p.add_argument("--max-lag", type=float, default=8.0, help="search window ± seconds around the nominal clocks")
        p.add_argument("--highpass", type=float, default=4.0, help="moving-median high-pass window [s] (0 = off)")
        p.add_argument("--set", nargs="*", default=[], metavar="STREAM=OFFSET", help="manual offsets [s]")

    p = sub.add_parser("signals", help="compute activity signals")
    common(p)
    sig_opts(p)
    p = sub.add_parser("align", help="estimate offsets")
    common(p)
    align_opts(p)
    p = sub.add_parser("table", help="frame correspondence table")
    common(p)
    p = sub.add_parser("run", help="signals + align + table")
    common(p)
    sig_opts(p)
    align_opts(p)
    p = sub.add_parser("show", help="print offsets")
    common(p)
    return ap


def _sync_path(cfg: Config, session: str):
    return cfg.out("phase2_temporal_sync", session, "sync.json")


def cmd_signals(cfg, session, a):
    streams = session_streams(cfg, session, a.streams)
    todo = {k: v for k, v in streams.items() if a.force or signals.load(cfg, session, k) is None
            or (a.markers and v.kind != "us" and "marker_t" not in signals.load(cfg, session, k))}
    for k in set(streams) - set(todo):
        print(f"[{session}/{k}] cached signal (use --force to recompute)")
    signals.compute(cfg, session, todo, markers=a.markers)


def cmd_align(cfg, session, a):
    streams = session_streams(cfg, session, a.streams)
    ref = a.reference
    if ref not in streams:
        raise SystemExit(f"Reference '{ref}' not in session '{session}'")
    sig = {k: signals.load(cfg, session, k) for k in streams}
    missing = [k for k, v in sig.items() if v is None]
    if missing:
        raise SystemExit(f"Missing signals for {missing}: run `uv run temporal-sync signals --session {session}`")
    manual = {}
    for s in a.set:
        k, v = s.split("=")
        manual[k] = float(v)

    pairs = {}
    # every pair, motion signal; marker speed for camera pairs when available
    for x, y in combinations(streams, 2):
        for kind in ("motion", "marker"):
            if kind == "motion":
                sx, sy = (sig[x]["t"], sig[x]["motion"]), (sig[y]["t"], sig[y]["motion"])
            else:
                if "marker_t" not in sig[x] or "marker_t" not in sig[y] or len(sig[x]["marker_t"]) < 30 or len(sig[y]["marker_t"]) < 30:
                    continue
                sx, sy = (sig[x]["marker_t"], sig[x]["marker_speed"]), (sig[y]["marker_t"], sig[y]["marker_speed"])
            try:
                r = align.estimate(sx, sy, a.max_lag, a.highpass)
            except ValueError as e:
                print(f"[{session}] {x}<-{y} ({kind}): {e}")
                continue
            if r["offset_s"] is None:
                print(f"[{session}] {x:<11}<- {y:<11} {kind:<6} no usable overlap")
                continue
            pairs[(x, y, kind)] = r
            print(f"[{session}] {x:<11}<- {y:<11} {kind:<6} offset={r['offset_s']:+.3f}s  ncc={r['peak_ncc']:.3f}  "
                  f"2nd/1st={r['peak_ratio'] if r['peak_ratio'] is None else round(r['peak_ratio'], 2)}")

    def get(x, y, kind="motion"):
        if (x, y, kind) in pairs:
            return pairs[(x, y, kind)]["offset_s"]
        if (y, x, kind) in pairs and pairs[(y, x, kind)]["offset_s"] is not None:
            return -pairs[(y, x, kind)]["offset_s"]
        return None

    def conf(x, y, kind):
        r = pairs.get((x, y, kind)) or pairs.get((y, x, kind))
        if not r or r["offset_s"] is None or r["peak_ncc"] is None:
            return None
        ratio = r["peak_ratio"] if r["peak_ratio"] is not None else 0.5
        return max(0.0, r["peak_ncc"] * (1.0 - ratio))   # high, isolated peak -> confident

    offsets = {ref: {"offset_s": 0.0, "method": "reference"}}
    for k in streams:
        if k == ref:
            continue
        routes = []   # (confidence, offset, description)
        c = conf(ref, k, "motion")
        if c is not None:
            routes.append((c, get(ref, k), f"direct {ref}<-{k} [motion]"))
        for m in streams:
            if m in (ref, k):
                continue
            c1 = conf(ref, m, "motion")
            for kind in ("motion", "marker"):
                c2 = conf(m, k, kind)
                if c1 is not None and c2 is not None:
                    routes.append((min(c1, c2), get(ref, m) + get(m, k, kind), f"chain {ref}<-{m} [motion] + {m}<-{k} [{kind}]"))
        routes.sort(key=lambda r: -r[0])
        best = routes[0] if routes else (None, None, "none")
        entry = {"offset_s": best[1], "method": best[2], "confidence": best[0],
                 "alternatives": [{"offset_s": o, "route": d, "confidence": cf} for cf, o, d in routes[1:]]}
        r = pairs.get((ref, k, "motion")) or pairs.get((k, ref, "motion"))
        entry["direct_peak_ncc"] = r["peak_ncc"] if r else None
        if k in manual:
            entry.update(offset_s=manual[k], method="manual", estimated_offset_s=best[1])
        offsets[k] = entry
        if best[1] is not None:
            print(f"[{session}] => {k:<11} offset {best[1]:+.3f}s via {best[2]} (confidence {best[0]:.3f})"
                  + (f"  [MANUAL {manual[k]:+.3f}s]" if k in manual else ""))
    # closure checks through each third stream
    closures = []
    for k in streams:
        for m in streams:
            if len({ref, k, m}) < 3:
                continue
            for kind in ("motion", "marker"):
                okm = get(m, k, kind)
                orm = get(ref, m)
                ork = get(ref, k)
                if None not in (okm, orm, ork):
                    closures.append({"stream": k, "via": m, "camera_pair_signal": kind,
                                     "direct_s": ork, "chained_s": orm + okm, "closure_s": ork - (orm + okm)})
    for c in closures:
        print(f"[{session}] closure {c['stream']} via {c['via']} ({c['camera_pair_signal']}): "
              f"direct {c['direct_s']:+.3f}s vs chained {c['chained_s']:+.3f}s -> {c['closure_s'] * 1000:+.0f} ms")
    res = {"session": session, "reference": ref, "convention": "t_reference = t_stream_nominal + offset_s",
           "offsets": offsets, "closures": closures,
           "pairs": {f"{x}<-{y}:{kd}": {k2: v for k2, v in r.items() if k2 not in ("curve", "_pre")} for (x, y, kd), r in pairs.items()},
           "params": {"max_lag_s": a.max_lag, "highpass_s": a.highpass, "fs_hz": align.FS}}
    p = save_json(_sync_path(cfg, session), res)
    _plot(cfg, session, pairs)
    print(f"wrote {p}")


def _plot(cfg, session, pairs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not pairs:
        return
    n = len(pairs)
    fig, ax = plt.subplots(n, 2, figsize=(14, 2.6 * n), squeeze=False, gridspec_kw={"width_ratios": [1, 2.5]})
    for row, ((x, y, kind), r) in enumerate(pairs.items()):
        c = r["curve"]
        ax[row, 0].plot(c["offset_s"], c["ncc"], color="tab:blue")
        if r["offset_s"] is not None:
            ax[row, 0].axvline(r["offset_s"], color="k", lw=0.8)
        ax[row, 0].set_title(f"{x} <- {y} [{kind}]  o={r['offset_s']:+.3f}s", fontsize=9)
        ax[row, 0].set_xlabel("offset [s]")
        ax[row, 0].set_ylabel("NCC")
        (tr, yr), (to, yo) = r["_pre"]
        t0 = tr[0]
        ax[row, 1].plot(tr - t0, yr, lw=0.8, label=x)
        if r["offset_s"] is not None:
            ax[row, 1].plot(to + r["offset_s"] - t0, yo, lw=0.8, alpha=0.8, label=f"{y} (shifted)")
        ax[row, 1].set_xlabel(f"time on {x} clock [s]")
        ax[row, 1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    out = cfg.out("phase2_temporal_sync", session, "sync.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


def cmd_table(cfg, session, a):
    p = _sync_path(cfg, session)
    if not p.exists():
        raise SystemExit(f"No sync.json for {session}: run align first")
    streams = session_streams(cfg, session, a.streams)
    out, stats = table.build(cfg, session, streams, load_json(p))
    for k, s in stats.items():
        print(f"[{session}] {k}: period {s['frame_period_ms']:.1f} ms, matched {s['valid_fraction']:.0%}, "
              f"median |dt| {s['abs_dt_ms_median']} ms")
    print(f"wrote {out}")


def cmd_show(cfg, session, a):
    p = _sync_path(cfg, session)
    if not p.exists():
        print(f"[{session}] not synchronised yet")
        return
    s = load_json(p)
    for k, v in s["offsets"].items():
        o = v.get("offset_s")
        extra = f"confidence={v['confidence']:.3f}" if v.get("confidence") is not None else ""
        print(f"[{session}] {k:<12} {('%+.3f s' % o) if o is not None else '   n/a  '}  {v['method']}  {extra}")


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    for s in cfg.session_names(a.session):
        if a.cmd == "signals":
            cmd_signals(cfg, s, a)
        elif a.cmd == "align":
            cmd_align(cfg, s, a)
        elif a.cmd == "table":
            cmd_table(cfg, s, a)
        elif a.cmd == "run":
            cmd_signals(cfg, s, a)
            cmd_align(cfg, s, a)
            cmd_table(cfg, s, a)
        elif a.cmd == "show":
            cmd_show(cfg, s, a)


if __name__ == "__main__":
    main()
