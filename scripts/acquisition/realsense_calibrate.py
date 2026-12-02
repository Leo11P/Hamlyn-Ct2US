#!/usr/bin/env python3
"""Intrinsic calibration of an Intel RealSense (color stream) with a checkerboard.

Move the checkerboard (or the camera) through many different poses: tilted,
close, far, near the image corners. Views are captured automatically when the
board is detected AND its pose is different enough from the ones already taken.

Examples:
    # live from the RealSense (inner corners 9x6, squares of 25 mm)
    python realsense_calibrate.py --cols 9 --rows 6 --square-size 0.025

    # same, and also record the raw video for later re-use
    python realsense_calibrate.py --cols 9 --rows 6 --square-size 0.025 --record calib.mp4

    # from an already recorded video (.mp4/.avi) or RealSense .bag file
    python realsense_calibrate.py --source calib.mp4 --cols 9 --rows 6 --square-size 0.025

Keys (live mode): SPACE = force-capture the current view, q / ESC = stop and calibrate.

Requirements: pip install opencv-python numpy pyrealsense2
NOTE: --cols/--rows are INNER corners (a board with 10x7 squares has 9x6 inner corners).
"""
import argparse
import json
import sys
import time

import cv2
import numpy as np


# ----------------------------------------------------------------- frame sources
class RealSenseSource:
    def __init__(self, width, height, fps, bag=None):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if bag:
            cfg.enable_device_from_file(bag, repeat_playback=False)
        else:
            cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipe.start(cfg)
        if bag:
            profile.get_device().as_playback().set_real_time(False)
        self.profile = profile
        vsp = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.factory = vsp.get_intrinsics()
        self.size = (self.factory.width, self.factory.height)

    def read(self):
        try:
            frames = self.pipe.wait_for_frames(5000)
        except RuntimeError:
            return None
        color = frames.get_color_frame()
        if not color:
            return None
        return np.asanyarray(color.get_data())

    def close(self):
        self.pipe.stop()

    def factory_intrinsics(self):
        i = self.factory
        K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]])
        return K, np.array(i.coeffs), str(i.model)


class VideoSource:
    def __init__(self, path, step=1):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            sys.exit(f"Cannot open video: {path}")
        self.step = max(1, step)
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.i = 0

    def read(self):
        while True:
            ok, f = self.cap.read()
            if not ok:
                return None
            self.i += 1
            if (self.i - 1) % self.step == 0:
                return f

    def close(self):
        self.cap.release()

    def factory_intrinsics(self):
        return None


# ----------------------------------------------------------------- detection
def find_board(gray, pattern):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def is_new_pose(corners, accepted, min_dist):
    """A view is 'new' if its corners are on average > min_dist px away from every accepted view."""
    a = corners.reshape(-1, 2)
    return all(np.linalg.norm(a - c.reshape(-1, 2), axis=1).mean() > min_dist for c in accepted)


# ----------------------------------------------------------------- calibration
def run_calibration(objpoints, imgpoints, size):
    flags = 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None, flags=flags)
    errs = []
    for o, i, r, t in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1)))))
    return rms, K, dist, errs


def calibrate(objpoints, imgpoints, size, prune=True):
    rms, K, dist, errs = run_calibration(objpoints, imgpoints, size)
    # one pass of outlier rejection: drop views whose error is > 2x the mean (keep at least 10)
    if prune and len(errs) > 10:
        thr = max(2.0 * float(np.mean(errs)), 0.5)
        keep = [k for k, e in enumerate(errs) if e <= thr]
        if 10 <= len(keep) < len(errs):
            print(f"Dropping {len(errs) - len(keep)} outlier view(s) (error > {thr:.2f}px)")
            objpoints = [objpoints[k] for k in keep]
            imgpoints = [imgpoints[k] for k in keep]
            rms, K, dist, errs = run_calibration(objpoints, imgpoints, size)
    return rms, K, dist, errs, imgpoints


def coverage(imgpoints, size, grid=3):
    """Fraction of grid cells of the image that contain at least one detected corner."""
    pts = np.vstack([p.reshape(-1, 2) for p in imgpoints])
    gx = np.clip((pts[:, 0] / size[0] * grid).astype(int), 0, grid - 1)
    gy = np.clip((pts[:, 1] / size[1] * grid).astype(int), 0, grid - 1)
    return len(set(zip(gx, gy))) / grid ** 2


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file or .bag to calibrate from (default: live RealSense)")
    ap.add_argument("--cols", type=int, required=True, help="inner corners along the board width")
    ap.add_argument("--rows", type=int, required=True, help="inner corners along the board height")
    ap.add_argument("--square-size", type=float, required=True, help="side of one square in metres (e.g. 0.025)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--target-views", type=int, default=30, help="stop automatically after this many views (live)")
    ap.add_argument("--min-views", type=int, default=10)
    ap.add_argument("--min-pose-dist", type=float, default=40.0, help="min mean corner shift (px) to accept a new view")
    ap.add_argument("--min-interval", type=float, default=0.7, help="min seconds between auto captures (live)")
    ap.add_argument("--step", type=int, default=5, help="use every Nth frame (video file only)")
    ap.add_argument("--record", help="record the raw live video to this mp4")
    ap.add_argument("--save-frames", help="directory where accepted frames are saved as PNG")
    ap.add_argument("--output", default="realsense_intrinsics.json", help="output JSON (an .npz is written next to it)")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    pattern = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_size

    live = args.source is None
    if live or args.source.lower().endswith(".bag"):
        src = RealSenseSource(args.width, args.height, args.fps, bag=None if live else args.source)
    else:
        src = VideoSource(args.source, args.step)
    size = src.size
    print(f"Image size: {size[0]}x{size[1]} | board: {args.cols}x{args.rows} inner corners, "
          f"square {args.square_size * 1000:.1f} mm")

    writer = None
    if args.record and live:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)

    objpoints, imgpoints = [], []
    last_t = 0.0
    n_frames = 0
    try:
        while True:
            frame = src.read()
            if frame is None:
                break
            n_frames += 1
            if writer:
                writer.write(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_board(gray, pattern)

            key = -1
            vis = frame.copy() if not args.no_show else None
            if corners is not None:
                if vis is not None:
                    cv2.drawChessboardCorners(vis, pattern, corners, True)
                now = time.time()
                forced = False
                if not args.no_show:
                    key = cv2.waitKey(1) & 0xFF
                    forced = key == ord(" ")
                auto = (is_new_pose(corners, imgpoints, args.min_pose_dist)
                        and (not live or now - last_t >= args.min_interval))
                if auto or forced:
                    imgpoints.append(corners)
                    objpoints.append(objp)
                    last_t = now
                    print(f"  view {len(imgpoints)} captured (frame {n_frames})")
                    if args.save_frames:
                        import os
                        os.makedirs(args.save_frames, exist_ok=True)
                        cv2.imwrite(os.path.join(args.save_frames, f"view_{len(imgpoints):03d}.png"), frame)
            elif not args.no_show:
                key = cv2.waitKey(1) & 0xFF

            if vis is not None:
                cv2.putText(vis, f"views: {len(imgpoints)}/{args.target_views}  (SPACE=force, q=finish)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("RealSense calibration", vis)
            if key in (ord("q"), 27):
                break
            if live and len(imgpoints) >= args.target_views:
                print("Target number of views reached.")
                break
    finally:
        src.close()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    if len(imgpoints) < args.min_views:
        sys.exit(f"Only {len(imgpoints)} usable views (need >= {args.min_views}). "
                 "Vary the board pose more or lower --min-pose-dist.")

    rms, K, dist, errs, used_pts = calibrate(objpoints, imgpoints, size)
    cov = coverage(used_pts, size)

    print("\n=== Calibration result ===")
    print(f"Views used          : {len(used_pts)}")
    print(f"RMS reprojection err: {rms:.4f} px   (good: < 0.5, acceptable: < 1.0)")
    print(f"Mean per-view error : {np.mean(errs):.4f} px  (max {np.max(errs):.4f})")
    print(f"Image coverage      : {cov * 100:.0f}% of a 3x3 grid")
    if cov < 0.8:
        print("  -> low coverage: also place the board near the image corners/edges")
    print(f"fx={K[0, 0]:.3f} fy={K[1, 1]:.3f} cx={K[0, 2]:.3f} cy={K[1, 2]:.3f}")
    print(f"distortion (k1,k2,p1,p2,k3) = {dist.ravel().round(6).tolist()}")

    result = {
        "image_width": size[0], "image_height": size[1],
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
        "rms_reprojection_error_px": rms,
        "per_view_errors_px": errs,
        "num_views": len(used_pts),
        "board_inner_corners": [args.cols, args.rows],
        "square_size_m": args.square_size,
    }

    factory = src.factory_intrinsics()
    if factory:
        Kf, df, model = factory
        print("\n=== RealSense factory intrinsics (for comparison) ===")
        print(f"fx={Kf[0, 0]:.3f} fy={Kf[1, 1]:.3f} cx={Kf[0, 2]:.3f} cy={Kf[1, 2]:.3f}  model={model}")
        print(f"coeffs = {df.round(6).tolist()}")
        result["factory"] = {"camera_matrix": Kf.tolist(), "dist_coeffs": df.tolist(), "model": model}

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    npz = args.output.rsplit(".", 1)[0] + ".npz"
    np.savez(npz, camera_matrix=K, dist_coeffs=dist, image_size=np.array(size), rms=rms)
    print(f"\nSaved: {args.output} and {npz}")
    print("The .npz is directly usable by detect_aruco.py (--calib).")


if __name__ == "__main__":
    main()
