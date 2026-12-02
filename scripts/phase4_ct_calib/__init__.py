"""Phase 4 — CT processing and initial probe calibration.

CT (`uv run ct ...`)
  segment     lumen / vessel wall / other material (posts, platform) from the CBCT
  centerline  skeleton graph of the lumen, radii, branches, junctions
  targets     trifurcation + measurement plane (straight main-vessel segment) with expected diameter
  mesh        STL surfaces (lumen, wall, other) in CT millimetres

Probe calibration (`uv run probe-calib ...`)
  geometry    probe axis / faces from the marker map (four-sided probe)
  preview     camera frames with the predicted probe axis, transducer face and US sector
  build       T_probe<-image (image plane in the marker-3 frame) + US pixel -> mm mapping
  us-world    every unique US frame placed in the world frame through the fused track
"""
