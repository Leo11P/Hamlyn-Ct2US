#!/usr/bin/env python3
"""Detect ArUco markers in a video.

Esempi:
    python detect_aruco.py video.mp4
    python detect_aruco.py video.mp4 --dict DICT_4X4_50 --output out.mp4 --no-show
    python detect_aruco.py video.mp4 --calib calib.npz --marker-length 0.05

Requisiti: pip install opencv-contrib-python numpy
"""
import argparse
import csv
import sys

import cv2
import numpy as np


def get_detector(dict_name):
    aruco = cv2.aruco
    if not hasattr(aruco, dict_name):
        sys.exit(f"Dizionario sconosciuto: {dict_name}")
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    # OpenCV >= 4.7 usa ArucoDetector, le versioni precedenti le funzioni libere
    if hasattr(aruco, "ArucoDetector"):
        det = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
        return lambda img: det.detectMarkers(img)
    params = aruco.DetectorParameters_create()
    return lambda img: aruco.detectMarkers(img, dictionary, parameters=params)


def estimate_pose(corners, marker_length, K, dist):
    """solvePnP per ogni marker (funziona su tutte le versioni di OpenCV)."""
    h = marker_length / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float32)
    poses = []
    for c in corners:
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2), K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        poses.append((rvec, tvec) if ok else None)
    return poses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="percorso del video in input")
    ap.add_argument("--dict", default="DICT_4X4_50", help="dizionario ArUco (default: DICT_4X4_50)")
    ap.add_argument("--output", help="salva il video annotato")
    ap.add_argument("--csv", help="salva le detection (frame, id, 4 angoli) in CSV")
    ap.add_argument("--no-show", action="store_true", help="non aprire la finestra di anteprima")
    ap.add_argument("--calib", help=".npz con camera_matrix e dist_coeffs (per la posa 3D)")
    ap.add_argument("--marker-length", type=float, help="lato del marker in metri (per la posa 3D)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Impossibile aprire il video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detect = get_detector(args.dict)

    K = dist = None
    if args.calib and args.marker_length:
        data = np.load(args.calib)
        K, dist = data["camera_matrix"], data["dist_coeffs"]

    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    csv_file = csv_writer = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "id"] + [f"{a}{i}" for i in range(4) for a in "xy"])

    frame_idx = 0
    frames_with_markers = 0
    ids_seen = set()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _rejected = detect(gray)

        if ids is not None and len(ids) > 0:
            frames_with_markers += 1
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            poses = estimate_pose(corners, args.marker_length, K, dist) if K is not None else [None] * len(ids)
            for c, i, pose in zip(corners, ids.flatten(), poses):
                ids_seen.add(int(i))
                if csv_writer:
                    csv_writer.writerow([frame_idx, int(i)] + c.reshape(-1).round(2).tolist())
                if pose is not None:
                    rvec, tvec = pose
                    cv2.drawFrameAxes(frame, K, dist, rvec, tvec, args.marker_length * 0.5)
                    print(f"frame {frame_idx} id {int(i)} tvec(m)={tvec.ravel().round(3).tolist()}")
                else:
                    print(f"frame {frame_idx} id {int(i)} centro={c.reshape(4, 2).mean(axis=0).round(1).tolist()}")

        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("ArUco detection (q/ESC per uscire)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    if csv_file:
        csv_file.close()
    cv2.destroyAllWindows()

    print(f"\nFrame processati: {frame_idx}/{n_frames}")
    print(f"Frame con almeno un marker: {frames_with_markers}")
    print(f"ID rilevati: {sorted(ids_seen) if ids_seen else 'nessuno'}")


if __name__ == "__main__":
    main()
