"""Record an ultrasound system (via Magewell USB Capture HDMI Plus) and, optionally,
an Intel RealSense at the same time.

The Magewell USB Capture devices are UVC/UAC class devices, so no SDK is
needed: Windows exposes them like a webcam (Media Foundation / DirectShow).

Recording modes:
  opencv  - live preview windows, keyboard control, per-frame timestamp CSV.
            Can record the Magewell (ultrasound), the RealSense, or both together.
            Video only (OpenCV cannot capture audio).
  ffmpeg  - headless H.264/AAC recording of the Magewell only, with audio.

Synchronisation (opencv mode, --realsense): one key press (or --autostart) starts and
stops BOTH recordings; both files share the same timestamp in their name, and both
CSVs use the same clocks (unix_time / perf_counter, taken in the same process), so
frames can be matched offline. The RealSense CSV also has the camera's own hardware
timestamp (device_timestamp_ms).

Examples:
  python record_magewell.py --list
  python record_magewell.py --device 1                                                 # ultrasound only (native mode)
  python record_magewell.py --device 1 --realsense                                    # ultrasound + RealSense
  python record_magewell.py --device 1 --realsense --duration 120 --autostart
  python record_magewell.py --realsense --no-magewell                                 # RealSense only
  python record_magewell.py --mode ffmpeg --video-name "USB Capture HDMI+" \
      --audio-name "HDMI (USB Capture HDMI+)" --duration 60

Requirements: pip install opencv-python numpy pyrealsense2 imageio-ffmpeg
  (pyrealsense2 only for --realsense; imageio-ffmpeg only if the Magewell needs the DirectShow/ffmpeg
   path, i.e. when OpenCV alone cannot read it but VLC can)
Output files (in --out-dir, default ./recordings):
  capture_magewell_<stamp>.mp4/.csv      ultrasound screen
  capture_realsense_<stamp>.mp4/.csv     RealSense colour stream
"""

from __future__ import annotations

import os
import sys

# Hide OpenCV's very noisy MSMF warnings (use --verbose to see them).
if "--verbose" not in sys.argv:
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import argparse
import csv
import datetime as dt
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


# OpenCV >= 5 pip wheels cannot open DirectShow devices by index, so MSMF is the default.
CV_BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": cv2.CAP_ANY}
# "ffmpeg" = DirectShow through an ffmpeg pipe (works like VLC when OpenCV's own backends fail);
# "auto" = try msmf, dshow, ffmpeg in turn.
BACKEND_CHOICES = ["auto", "ffmpeg", *CV_BACKENDS]


def make_stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def timestamped_path(out_dir: Path, prefix: str, ext: str, stamp: str | None = None) -> Path:
    return out_dir / f"{prefix}_{stamp or make_stamp()}{ext}"


def list_devices(backend: str, max_index: int = 6) -> None:
    print(f"OpenCV device indices ({backend}):")
    for i in range(max_index):
        cap = cv2.VideoCapture(i, CV_BACKENDS.get(backend, cv2.CAP_MSMF))
        if cap.isOpened():
            # Ask for 1080p so the Magewell is distinguishable from a 720p webcam.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ok, _ = cap.read()
            status = "receiving frames" if ok else "NO FRAMES (no HDMI signal or device busy?)"
            print(f"  [{i}] max {w}x{h}, {status}")
        cap.release()
    print("  (the RealSense also appears here as a webcam-like index; it is NOT used via OpenCV,")
    print("   use --realsense instead)")

    print("\nRealSense devices:")
    try:
        import pyrealsense2 as rs
        devs = rs.context().query_devices()
        if len(devs) == 0:
            print("  none found (check USB 3 cable/port)")
        for d in devs:
            print(f"  {d.get_info(rs.camera_info.name)} | serial {d.get_info(rs.camera_info.serial_number)}")
    except ImportError:
        print("  pyrealsense2 not installed (pip install pyrealsense2)")

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        print("\nDirectShow video device names (for --backend ffmpeg / --video-name):")
        for n in list_dshow_names(ffmpeg):
            print(f'  "{n}"')
    else:
        print("\nffmpeg not found: run  pip install imageio-ffmpeg  (or install ffmpeg) to use DirectShow.")


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # pip install imageio-ffmpeg ships a private ffmpeg binary
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def list_dshow_names(ffmpeg: str) -> list[str]:
    res = subprocess.run([ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                         capture_output=True, text=True, errors="replace")
    names, section = [], None
    for line in res.stderr.splitlines():
        if "DirectShow video devices" in line:
            section = "video"
            continue
        if "DirectShow audio devices" in line:
            section = "audio"
            continue
        if "Alternative name" in line:
            continue
        m = re.search(r'"(.+?)"', line)
        if not m:
            continue
        kind = re.search(r"\(([^)]*)\)\s*$", line[m.end():])
        is_video = ("video" in kind.group(1)) if kind else section == "video"
        if is_video:
            names.append(m.group(1))
    return names


class FFmpegCapture:
    """Minimal cv2.VideoCapture look-alike that grabs a DirectShow device through an ffmpeg pipe.

    This is the same API VLC uses on Windows, so it works when OpenCV's MSMF/DSHOW backends don't.
    """

    def __init__(self, ffmpeg: str, video_name: str, width=0, height=0, fps=0, fourcc=""):
        cmd = [ffmpeg, "-hide_banner", "-nostats", "-loglevel", "info",
               "-f", "dshow", "-rtbufsize", "256M"]
        if width and height:
            cmd += ["-video_size", f"{width}x{height}"]
        if fps:
            cmd += ["-framerate", str(fps)]
        f = fourcc.upper()
        if f == "MJPG":
            cmd += ["-vcodec", "mjpeg"]
        elif f == "YUY2":
            cmd += ["-pixel_format", "yuyv422"]
        elif f == "NV12":
            cmd += ["-pixel_format", "nv12"]
        cmd += ["-i", f"video={video_name}", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=10 ** 7)
        self.size: tuple[int, int] | None = None
        self.fps = 0.0
        self.stderr_tail: deque = deque(maxlen=12)
        self._q: queue.Queue = queue.Queue(maxsize=240)
        self.dropped = 0
        self._alive = True
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        t0 = time.time()
        while self.size is None and self.proc.poll() is None and time.time() - t0 < 10:
            time.sleep(0.05)
        if self.size is None:
            tail = " | ".join(self.stderr_tail)
            self.release()
            raise RuntimeError(f"ffmpeg could not open '{video_name}': {tail}")
        threading.Thread(target=self._reader, daemon=True).start()

    def _drain_stderr(self) -> None:
        for raw in self.proc.stderr:
            line = raw.decode(errors="replace").strip()
            if not line:
                continue
            self.stderr_tail.append(line)
            if self.size is None and "Video:" in line and "rawvideo" in line:
                m = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line)
                fps = re.search(r"([\d.]+) fps", line)
                if m:
                    self.fps = float(fps.group(1)) if fps else 0.0
                    self.size = (int(m.group(1)), int(m.group(2)))

    def _reader(self) -> None:
        w, h = self.size
        n = w * h * 3
        while self._alive:
            buf = self.proc.stdout.read(n)
            if len(buf) < n:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                self.dropped += 1

    def isOpened(self) -> bool:
        return self._alive and self.proc.poll() is None

    def read(self):
        try:
            return True, self._q.get(timeout=2.0)
        except queue.Empty:
            return False, None

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.size[0]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.size[1]
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        return 0

    def set(self, *a):
        return False

    def release(self) -> None:
        self._alive = False
        try:
            self.proc.stdin.write(b"q")
            self.proc.stdin.flush()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def _probe(cap, seconds: float):
    """Read a few frames to verify that the device really delivers images."""
    good, shape = 0, None
    deadline = time.time() + seconds
    while time.time() < deadline and good < 5:
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            good += 1
            shape = frame.shape
        else:
            time.sleep(0.05)
    return (shape[1], shape[0]) if good >= 5 else None


def _try(args, backend: str, width: int, height: int, fps: float, fourcc: str):
    if backend == "ffmpeg":
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found: run  pip install imageio-ffmpeg")
        name = args.video_name
        if not name:
            names = list_dshow_names(ffmpeg)
            guess = [n for n in names if re.search(r"magewell|usb capture|hdmi", n, re.I)]
            if not guess:
                raise RuntimeError(f"cannot guess the DirectShow name; available video devices: "
                                   f"{names}. Use --video-name \"...\"")
            name = guess[0]
            print(f"  DirectShow device: \"{name}\"")
        cap = FFmpegCapture(ffmpeg, name, width, height, fps, fourcc)
        size = _probe(cap, 8.0)
    else:
        cap = cv2.VideoCapture(args.device, CV_BACKENDS[backend])
        if not cap.isOpened():
            cap.release()
            return None
        # FOURCC must be set before resolution for the driver to honour it.
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        size = _probe(cap, 3.0)
    if size is None:
        cap.release()
        return None
    return cap, size


def open_capture(args):
    """Try backends/formats in turn until one really delivers frames.

    By default nothing is forced (driver's default mode = the ultrasound's native signal).
    Returns (cap, (w, h), fps).
    """
    backends = ["msmf", "dshow", "ffmpeg"] if args.backend == "auto" else [args.backend]
    attempts = [(b, args.input_fourcc) for b in backends]
    if args.backend in ("auto", "msmf", "dshow", "any") and not args.input_fourcc:
        attempts += [(b, f) for f in ("MJPG", "YUY2", "NV12") for b in backends if b != "ffmpeg"]
    sizes = [(args.width, args.height, args.fps)] if args.width and args.height else []
    sizes.append((0, 0, 0))
    for backend, fmt in attempts:
        for w, h, f in sizes:
            desc = f"{w}x{h}@{f:g}" if w and h else "driver default size"
            print(f"Magewell: trying {backend}, {desc}, format {fmt or 'driver default'} ...", flush=True)
            try:
                res = _try(args, backend, w, h, f, fmt)
            except RuntimeError as e:
                print(f"  -> {e}")
                break  # same backend would fail the same way with other sizes
            if res:
                cap, size = res
                real_fps = cap.get(cv2.CAP_PROP_FPS) or f or 30
                print(f"Magewell OK: {size[0]}x{size[1]} @ ~{real_fps:.0f} fps "
                      f"(backend {backend}, format {fmt or 'driver default'})")
                print(f"  Tip: next time add  --backend {backend}  to skip the search.")
                return cap, size, real_fps
    raise RuntimeError(
        "The Magewell never delivered frames. Check: HDMI signal present on the ultrasound output, "
        "no other app (VLC, OBS, Magewell Capture Utility, browser) using the device, USB 3 port. "
        "Use --list, and --verbose to see the OpenCV messages.")


class FrameWriter(threading.Thread):
    """Writes frames on a background thread so disk I/O never stalls capture."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], codec: str,
                 extra_cols: tuple[str, ...] = ()):
        super().__init__(daemon=True)
        self.path = path
        self.queue: queue.Queue = queue.Queue(maxsize=256)
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {path} with codec {codec}")
        self.csv_file = open(path.with_suffix(".csv"), "w", newline="")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["frame", "unix_time", "perf_counter", *extra_cols])
        self.dropped = 0
        self.written = 0

    def put(self, frame, unix_t: float, perf_t: float, *extra) -> None:
        try:
            self.queue.put_nowait((frame, unix_t, perf_t, extra))
        except queue.Full:
            self.dropped += 1

    def run(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                break
            frame, unix_t, perf_t, extra = item
            self.writer.write(frame)
            self.csv.writerow([self.written, f"{unix_t:.6f}", f"{perf_t:.6f}", *extra])
            self.written += 1

    def stop(self) -> None:
        self.queue.put(None)
        self.join()
        self.writer.release()
        self.csv_file.close()
        print(f"Saved {self.path} ({self.written} frames, {self.dropped} dropped)")


class RealSenseGrabber(threading.Thread):
    """Grabs RealSense colour frames on its own thread, so it runs in parallel to the Magewell.

    When `writer` is set (by the Session), every frame is also pushed to it, stamped with
    the same clocks used for the Magewell frames.
    """

    def __init__(self, width: int, height: int, fps: int, serial: str | None = None):
        super().__init__(daemon=True)
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise RuntimeError("pyrealsense2 not installed: pip install pyrealsense2")
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, int(fps))
        try:
            profile = self.pipe.start(cfg)
        except RuntimeError as e:
            raise RuntimeError(
                f"Could not start the RealSense ({e}). Use a USB 3 port/cable, close other apps "
                f"using it, or lower --rs-width/--rs-height/--rs-fps.")
        vsp = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.size = (vsp.width(), vsp.height())
        self.fps = vsp.fps()
        print(f"RealSense negotiated: {self.size[0]}x{self.size[1]} @ {self.fps} fps")
        self.writer: FrameWriter | None = None
        self.error: str | None = None
        self._latest = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()

    def run(self) -> None:
        timeouts = 0
        while not self._stop_evt.is_set():
            try:
                frames = self.pipe.wait_for_frames(2000)
            except RuntimeError:
                timeouts += 1
                if timeouts >= 5:
                    self.error = "RealSense stopped delivering frames (unplugged / USB bandwidth?)"
                    return
                continue
            timeouts = 0
            color = frames.get_color_frame()
            if not color:
                continue
            perf_t, unix_t = time.perf_counter(), time.time()
            img = np.array(color.get_data())  # copy: the SDK reuses its buffer
            with self._lock:
                self._latest = img
            w = self.writer
            if w is not None:
                w.put(img, unix_t, perf_t, f"{color.get_timestamp():.3f}")

    def latest(self):
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._stop_evt.set()
        if self.is_alive():
            self.join(timeout=3)
        try:
            self.pipe.stop()
        except RuntimeError:
            pass


class Session:
    """One start/stop controls every active recording with a shared timestamp."""

    def __init__(self, args, mw_size, mw_fps, rs_cam: RealSenseGrabber | None):
        self.args = args
        self.mw_size, self.mw_fps = mw_size, mw_fps
        self.rs_cam = rs_cam
        self.mw_writer: FrameWriter | None = None
        self.rs_writer: FrameWriter | None = None
        self.recording = False
        self.start_time = 0.0
        self.mw_ext = ".avi" if args.codec.upper() == "MJPG" else ".mp4"

    def start(self) -> None:
        a = self.args
        stamp = make_stamp()
        if self.mw_size:
            path = timestamped_path(a.out_dir, a.prefix + "_magewell", self.mw_ext, stamp)
            self.mw_writer = FrameWriter(path, self.mw_fps, self.mw_size, a.codec)
            self.mw_writer.start()
            print(f"Recording ultrasound  -> {path}")
        if self.rs_cam:
            path = timestamped_path(a.out_dir, a.prefix + "_realsense", self.mw_ext, stamp)
            self.rs_writer = FrameWriter(path, self.rs_cam.fps, self.rs_cam.size, a.codec,
                                         extra_cols=("device_timestamp_ms",))
            self.rs_writer.start()
            self.rs_cam.writer = self.rs_writer  # from now on the grabber thread feeds it
            print(f"Recording RealSense   -> {path}")
        self.start_time = time.perf_counter()
        self.recording = True

    def stop(self) -> None:
        if not self.recording:
            return
        self.recording = False
        if self.rs_cam:
            self.rs_cam.writer = None
        for w in (self.mw_writer, self.rs_writer):
            if w:
                w.stop()
        self.mw_writer = self.rs_writer = None

    def toggle(self) -> None:
        self.stop() if self.recording else self.start()


def overlay_and_show(name: str, img, scale: float, rec_elapsed: float | None) -> None:
    view = cv2.resize(img, None, fx=scale, fy=scale)
    if rec_elapsed is not None:
        cv2.circle(view, (20, 20), 8, (0, 0, 255), -1)
        cv2.putText(view, f"REC {rec_elapsed:6.1f}s", (35, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow(name, view)


def record_opencv(args) -> None:
    cap = None
    rs_cam = None
    try:
        mw_size = mw_fps = None
        if not args.no_magewell:
            cap, mw_size, mw_fps = open_capture(args)
        if args.realsense:
            rs_cam = RealSenseGrabber(args.rs_width, args.rs_height, args.rs_fps, args.rs_serial)
            rs_cam.start()

        session = Session(args, mw_size, mw_fps, rs_cam)
        if args.autostart:
            session.start()
        print("Keys: [r] start/stop recording (all sources)   [s] snapshot   [q]/[Esc] quit")

        fail_count = 0
        while True:
            frame = None
            perf_t = time.perf_counter()
            if cap:
                ok, frame = cap.read()
                perf_t, unix_t = time.perf_counter(), time.time()
                if not ok:
                    fail_count += 1
                    if fail_count > 50:
                        print("No frames from the Magewell (check HDMI signal / cable)."
                              + (" If it worked before the RealSense started, the two may conflict "
                                 "inside one process: tell me and I'll split them." if rs_cam else ""))
                        break
                    continue
                fail_count = 0
                if session.mw_writer:
                    session.mw_writer.put(frame, unix_t, perf_t)
            else:
                time.sleep(0.005)

            if rs_cam and rs_cam.error:
                print(rs_cam.error)
                break

            if session.recording and args.duration and perf_t - session.start_time >= args.duration:
                session.stop()
                if args.autostart:
                    break

            if not args.no_preview:
                elapsed = perf_t - session.start_time if session.recording else None
                rs_frame = rs_cam.latest() if rs_cam else None
                if frame is not None:
                    overlay_and_show("Magewell (ultrasound)", frame, args.preview_scale, elapsed)
                if rs_frame is not None:
                    overlay_and_show("RealSense", rs_frame, args.preview_scale, elapsed)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    session.toggle()
                elif key == ord("s"):
                    stamp = make_stamp()
                    for tag, img in (("magewell", frame), ("realsense", rs_frame)):
                        if img is not None:
                            snap = timestamped_path(args.out_dir, f"{args.prefix}_{tag}_snap", ".png", stamp)
                            cv2.imwrite(str(snap), img)
                            print(f"Snapshot -> {snap}")
    except KeyboardInterrupt:
        pass
    finally:
        try:
            session.stop()
        except NameError:
            pass
        if rs_cam:
            rs_cam.close()
        if cap:
            cap.release()
        cv2.destroyAllWindows()


def record_ffmpeg(args) -> None:
    if args.realsense:
        sys.exit("--realsense is only available in --mode opencv.")
    ffmpeg_exe = find_ffmpeg()
    if not ffmpeg_exe:
        sys.exit("ffmpeg not found: install it or run  pip install imageio-ffmpeg")
    if not args.video_name:
        sys.exit("--video-name is required for ffmpeg mode (see --list).")

    source = f'video={args.video_name}'
    if args.audio_name:
        source += f':audio={args.audio_name}'

    out_path = timestamped_path(args.out_dir, args.prefix, ".mp4")
    cmd = [ffmpeg_exe, "-hide_banner", "-y", "-f", "dshow", "-rtbufsize", "512M"]
    if args.width and args.height:
        cmd += ["-video_size", f"{args.width}x{args.height}"]
    if args.fps:
        cmd += ["-framerate", str(args.fps)]
    if args.input_fourcc.upper() == "MJPG":
        cmd += ["-vcodec", "mjpeg"]
    cmd += ["-i", source]
    if args.duration:
        cmd += ["-t", str(args.duration)]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(args.crf),
            "-pix_fmt", "yuv420p"]
    if args.audio_name:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd.append(str(out_path))

    print("Running:", " ".join(cmd))
    print("Press Ctrl+C to stop.")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        proc.wait()
    except KeyboardInterrupt:
        # Sending 'q' lets ffmpeg finalise the MP4 header properly.
        proc.communicate(b"q")
    print(f"Saved {out_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Record the ultrasound system (Magewell USB Capture HDMI Plus) and, "
                    "optionally, a RealSense at the same time.")
    p.add_argument("--list", action="store_true", help="List capture devices and exit.")
    p.add_argument("--mode", choices=["opencv", "ffmpeg"], default="opencv")
    p.add_argument("--device", type=int, default=1, help="OpenCV device index of the Magewell (see --list).")
    p.add_argument("--backend", choices=BACKEND_CHOICES, default="auto",
                   help="auto = try msmf, dshow, then ffmpeg/DirectShow (like VLC). Default: auto.")
    p.add_argument("--width", type=int, default=0, help="0 = driver default (recommended).")
    p.add_argument("--height", type=int, default=0, help="0 = driver default (recommended).")
    p.add_argument("--fps", type=float, default=0, help="0 = driver default (recommended).")
    p.add_argument("--input-fourcc", default="",
                   help="Format requested from the device: YUY2, NV12 or MJPG "
                        "(default: driver's choice).")
    p.add_argument("--codec", default="mp4v",
                   help="OpenCV output codec: mp4v (.mp4) or MJPG (.avi, larger, faster).")
    p.add_argument("--duration", type=float, default=0, help="Seconds to record (0 = manual).")
    p.add_argument("--autostart", action="store_true", help="Start recording immediately.")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--preview-scale", type=float, default=0.5)
    p.add_argument("--out-dir", type=Path, default=Path("recordings"))
    p.add_argument("--prefix", default="capture")
    p.add_argument("--video-name", help='DirectShow video name, e.g. "USB Capture HDMI+" (auto-detected for --backend ffmpeg if omitted).')
    p.add_argument("--audio-name", help="DirectShow audio name (ffmpeg mode).")
    p.add_argument("--verbose", action="store_true", help="Show OpenCV/MSMF warnings.")
    p.add_argument("--crf", type=int, default=18, help="H.264 quality for ffmpeg mode (lower = better).")
    g = p.add_argument_group("RealSense (opencv mode)")
    g.add_argument("--realsense", action="store_true", help="Also record the RealSense colour stream, in sync.")
    g.add_argument("--no-magewell", action="store_true", help="Do not use the Magewell (RealSense only).")
    g.add_argument("--rs-width", type=int, default=1280)
    g.add_argument("--rs-height", type=int, default=720)
    g.add_argument("--rs-fps", type=int, default=30)
    g.add_argument("--rs-serial", help="RealSense serial number (if several are connected).")
    args = p.parse_args()
    if args.no_magewell and not args.realsense:
        p.error("--no-magewell needs --realsense (nothing to record otherwise)")
    return args


def main():
    args = parse_args()
    if args.list:
        list_devices(args.backend)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "ffmpeg":
        record_ffmpeg(args)
    else:
        if args.no_preview and not args.autostart:
            args.autostart = True
        try:
            record_opencv(args)
        except RuntimeError as e:
            sys.exit(str(e))


if __name__ == "__main__":
    main()
