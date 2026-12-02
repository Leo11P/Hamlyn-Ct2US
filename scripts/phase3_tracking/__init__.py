"""Phase 3 — probe tracking.

Pipeline (per session, per camera):
  detect      tuned ArUco detection + ROI up-sampled re-detection + KLT gap filling
  marker-map  pose of every probe marker in the frame of the reference marker (3),
              from co-visible markers, cross-camera simultaneous views and hand-overs
  pose        per-frame probe pose (multi-marker PnP through the map) + quality flags
  smooth      outlier rejection, gap segmentation, kernel smoothing; poses resampled
              at the unique US frames (phase 2 clock)
All lengths in mm, camera frames in the OpenCV convention, probe frame = marker 3 frame.
"""
