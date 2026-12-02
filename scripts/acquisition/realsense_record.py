#!/usr/bin/env python3
"""Record a video from an Intel RealSense connected via USB.

Examples:
    python realsense_record.py --list-devices
    python realsense_record.py                              # preview, press R to start/stop recording
    python realsense_record.py --auto-start --duration 60   # record 60 s right away
    python realsense_record.py --output calib.mp4 --width 1920 --height 1080 --fps 30
    python realsense_record.py --depth                      # also save a colorized depth video
    python realsense_record.py --bag session.bag            # also save the raw stream (color+depth+IMU-free)

Keys: R = start/stop recording, Q / ESC = quit (the video is finalized).

The color .mp4 can be fed directly to realsense_calibrate.py (--source) and detect_aruco.py.
Requirements: pip install opencv-python numpy pyrealsense2
Tip: use a USB 3 port and cable (blue port), otherwise high resolutions/fps will not be available.
"""
import argparse
import sys
import time
from datetime import datetime

import cv2
import numpy as np


def list_devices(rs):
    devs = rs.context().query_devices()
    if len(devs) == 0:
        print("No RealSense device found. Check the USB cable/port and that no other app is using it.")
        return
    for d in devs:
        usb = d.get_info(rs.camera_info.usb_type_descriptor) if d.supports(rs.camera_info.usb_type_descriptor) else "?"
        print(f"{d.get_info(rs.camera_info.name)} | serial {d.get_info(rs.camera_info.serial_number)} "
              f"| firmware {d.get_info(rs.camera_info.firmware_version)} | USB {usb}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", help="output mp4 (default: realsense_YYYYmmdd_HHMMSS.mp4)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--duration", type=float, help="stop recording after this many seconds")
    ap.add_argument("--auto-start", action="store_true", help="start recording immediately (no key press)")
    ap.add_argument("--depth", action="store_true", help="also record a colorized depth video (<output>_depth.mp4)")
    ap.add_argument("--bag", help="also record the raw streams to a .bag file")
    ap.add_argument("--serial", help="select a specific device by serial number")
    ap.add_argument("--no-show", action="store_true", help="no preview window (needs --duration)")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    try:
        import pyrealsense2 as rs
    except ImportError:
        sys.exit("pyrealsense2 not installed: pip install pyrealsense2")

    if args.list_devices:
        list_devices(rs)
        return
    if args.no_show and not args.duration:
        sys.exit("--no-show requires --duration (otherwise there is no way to stop)")
    if args.no_show:
        args.auto_start = True

    out = args.output or datetime.now().strftime("realsense_%Y%m%d_%H%M%S.mp4")
    if not out.lower().endswith(".mp4"):
        out += ".mp4"
    depth_out = out[:-4] + "_depth.mp4"

    pipe = rs.pipeline()
    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    if args.depth:
        cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    if args.bag:
        cfg.enable_record_to_file(args.bag)

    try:
        profile = pipe.start(cfg)
    except RuntimeError as e:
        print(f"Could not start the camera: {e}")
        print("Try: --list-devices, a USB 3 port, a lower --width/--height/--fps, or close other apps using the camera.")
        sys.exit(1)

    dev = profile.get_device()
    print(f"Connected: {dev.get_info(rs.camera_info.name)} (serial {dev.get_info(rs.camera_info.serial_number)})")
    align = rs.align(rs.stream.color) if args.depth else None
    colorizer = rs.colorizer() if args.depth else None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # let auto-exposure / white balance settle
    for _ in range(30):
        pipe.wait_for_frames(10000)

    writer = dwriter = None
    recording = False
    t_start = 0.0
    n = 0

    def start_rec():
        nonlocal writer, dwriter, recording, t_start, n
        writer = cv2.VideoWriter(out, fourcc, args.fps, (args.width, args.height))
        if args.depth:
            dwriter = cv2.VideoWriter(depth_out, fourcc, args.fps, (args.width, args.height))
        recording, t_start, n = True, time.time(), 0
        print(f"Recording -> {out}")

    def stop_rec():
        nonlocal writer, dwriter, recording
        if writer:
            writer.release()
        if dwriter:
            dwriter.release()
        writer = dwriter = None
        recording = False
        el = time.time() - t_start
        print(f"Stopped: {n} frames in {el:.1f}s (~{n / max(el, 1e-6):.1f} fps) saved to {out}")

    if args.auto_start:
        start_rec()

    try:
        while True:
            frames = pipe.wait_for_frames(10000)
            if align:
                frames = align.process(frames)
            color = frames.get_color_frame()
            if not color:
                continue
            img = np.asanyarray(color.get_data())

            if recording:
                writer.write(img)
                if dwriter:
                    d = frames.get_depth_frame()
                    if d:
                        dwriter.write(np.asanyarray(colorizer.colorize(d).get_data()))
                n += 1
                if args.duration and time.time() - t_start >= args.duration:
                    stop_rec()
                    break

            if not args.no_show:
                vis = img.copy()
                if recording:
                    cv2.circle(vis, (30, 30), 12, (0, 0, 255), -1)
                    cv2.putText(vis, f"REC {time.time() - t_start:5.1f}s", (55, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                else:
                    cv2.putText(vis, "R = start recording, Q = quit", (15, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow("RealSense record", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    if recording:
                        stop_rec()
                    else:
                        start_rec()
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        print(f"Stream error (camera disconnected or USB bandwidth problem?): {e}")
    finally:
        if recording:
            stop_rec()
        pipe.stop()
        cv2.destroyAllWindows()
        if args.bag:
            print(f"Raw stream saved to {args.bag}")


if __name__ == "__main__":
    main()
