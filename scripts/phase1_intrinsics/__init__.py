"""Phase 1 — camera intrinsics.

Modes
  * charuco         ChArUco video calibration (iPhones)
  * marker-selfcal  self-calibration from the 14 mm probe markers (RealSense, no factory data)
  * import / manual intrinsics from a file or typed in
Results: outputs/phase1_intrinsics/<camera>.json (active) + <camera>__<method>.json (history).
"""
