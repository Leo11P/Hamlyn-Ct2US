"""Phase 5 — US lumen segmentation, 3D reconstruction and CT <-> world registration with
joint refinement of the probe calibration.

  segment-us  lumen contours on every unique US frame (2D enclosure, as for the CT)
  register    global initialisation (both image left/right hypotheses) + robust refinement of
              T_ct<-world and of the probe calibration T_probe<-image against the CT lumen surface
  validate    temporal cross-validation (fit on one half of the sweep, test on the other)
  overlay     CT lumen contour (cut by the US image plane) drawn on the US frames
"""
