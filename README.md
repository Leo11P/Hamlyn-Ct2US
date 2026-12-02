# Hamlyn-Ct2US

**CT ↔ intra-operative ultrasound fusion for training.** A vascular phantom (main vessel with a trifurcation) was scanned with CBCT and then imaged with a convex US probe inside a water tank. The probe carries four ArUco markers and was filmed by a RealSense and by iPhones. The goal is to register the CT to every US frame, so that we can:

1. show the expected anatomy (CT contours) on the US screen, which helps recognition;
2. guide the trainee to the optimal measurement plane ("tilt 15°, slide 8 mm");
3. predict which borders will be sharp, using the beam/surface incidence angle and partial-volume effects;
4. check that a measurement is plausible, and give an explainable image-quality score.

The project started at the Hamlyn winter school (PhD) and is organised in phases. Each phase has its own folder and its own console command.

---

## Repository layout

```
Hamlyn-Ct2US/
├── main.py                     # single entry point:  uv run main.py <phase> <command>
├── config.toml                 # data paths, US settings, markers, boards, cameras, sessions
├── pyproject.toml / uv.lock    # dependencies (uv)
├── scripts/
│   ├── common/                 # config, video I/O (PyAV), ArUco helpers, streams, JSON/CSV
│   ├── phase0_inventory/       # metadata + timeline, US sector geometry, US unique frames
│   ├── phase1_intrinsics/      # ChArUco calibration, marker self-calibration, import/manual
│   ├── phase2_temporal_sync/   # activity signals, cross-correlation offsets, frame table
│   ├── phase3_tracking/        # marker detection + KLT, marker map, probe pose, smoothing, fusion (3b)
│   ├── phase4_ct_calib/        # CT segmentation / centerline / targets / meshes + initial probe calibration
│   ├── phase5_registration/    # US lumen + platform segmentation, CT<->world registration, overlay
│   ├── phase5b_refine/         # robust pose smoothing, registration re-fit, final per-frame CT poses
│   ├── phase6_overlay/         # expected CT contours + labels on the US frames, CT reslice, US-screen replay
│   ├── phase7_guidance/        # plane error -> tilt / rotate / rock / slide instructions, convergence
│   ├── phase8_visibility/      # edge visibility prediction (incidence, out-of-plane) + validation
│   ├── phase9_measure/         # US vs CT (same plane) vs true orthogonal diameter, obliquity error
│   ├── phase10_score/          # explainable score + rule-based feedback, final replay
│   └── acquisition/            # recording / quick-look scripts used on the acquisition day
├── DATA/                       # raw data — git-ignored, NEVER committed
└── outputs/                    # everything the pipeline produces — git-ignored
```

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # creates the environment and installs the project + its commands
```

> **OneDrive tip.** The repo lives in OneDrive. To keep the virtual environment from being synced, put it outside OneDrive:
> `setx UV_PROJECT_ENVIRONMENT "%USERPROFILE%\.venvs\hamlyn-ct2us"` (Windows, then open a new terminal),
> or `export UV_PROJECT_ENVIRONMENT=~/.venvs/hamlyn-ct2us` (macOS/Linux).

Data and outputs default to `./DATA` and `./outputs`. You can override them with `CT2US_DATA_DIR` / `CT2US_OUTPUT_DIR` or in `config.toml`.

## Data (`DATA/`, not versioned)

```
DATA/
├── CBCT_softmodel_on_support_platform.nii.gz      # CBCT, 401×565×385, 0.7 mm iso
├── Ultrasound_recordings/US{1,2}.mp4/.csv          # US screen (Magewell), 60 fps capture, per-frame unix_time
├── Video_realsense/Video{1,2}.mp4/.csv             # 1280×720 @30 fps, per-frame unix_time (+ extra capture_* clips)
├── Video_Iphone_Leonardo/{Video1,Video2,Test,Calibration_big,Calibration_small}.MOV   # iPhone 17, 4K HEVC ~60 fps, stored rotated 180°
└── Video_iphone_Lewis/{Video1,Video2,Calibration_big,Calibration_small}.MOV   # iPhone 15, 1080p ~30 fps (NB: Video1 = sweep 2)
```

| session | US | RealSense | iPhone Leonardo | iPhone Lewis |
|---|---|---|---|---|
| `sweep1` | 17:36:08 | 17:36:09 | `Video1` 17:36:08: side view through the tank wall (probe markers not visible) | `Video2` 17:36:10 |
| `sweep2` | 17:38:09 | 17:38:10 | `Video2` 17:38:09: top view, markers 2 and 3 visible | `Video1` 17:38:09: view through the short wall, markers 1/3 |
| calibration | – | – | `Calibration_big` 17:39:50 ChArUco 4X4 · `Calibration_small` 17:40:42 ChArUco 5X5 (paddle) | `Calibration_big` · `Calibration_small` |
| other | – | – | `Test` 17:30:17: side view before the sweeps | – |

## Conventions

- **Pixels:** frames are used exactly as decoded from the file, with no display rotation. Intrinsics and detections all use this convention.
- **Time:** each stream has a nominal absolute clock. For US and RealSense it is the CSV `unix_time` of the recording PC; the two PCs are **not** synchronised. For iPhones it is the QuickTime creation date (1 s resolution) plus the frame PTS. Phase 2 estimates `t_reference = t_stream_nominal + offset_s` (reference = US).
- **US distances:** expressed in scanner millimetres (c = 1540 m/s). `speed_of_sound_scale` (= 1482/1540 in water) converts them to true mm.
- **Outputs:** every phase writes only to `outputs/<phase>/…`.
- **File names** live only in `config.toml` (`[sessions.*.streams]`, `[cameras.*]`). If you rename files in `DATA/`, update them there; a stream can point to a video and a CSV with different names.

## Commands

Every phase is a console command with sub-commands (`--help` at every level). The same commands are also available through `main.py`:

```bash
uv run inventory --help            # == uv run main.py inventory --help
```

### Phase 0 — inventory  (`scripts/phase0_inventory`)

```bash
uv run inventory scan                         # metadata, time intervals, timeline.png, inventory.md
uv run inventory us-geometry --session all    # sector apex/radii, px/mm, probe radius, overlay.png
uv run inventory us-frames --session all      # unique US frames (60 fps capture -> ~14 Hz)
uv run inventory all
```

### Phase 1 — intrinsics  (`scripts/phase1_intrinsics`)

| mode | command | when |
|---|---|---|
| board inference | `uv run intrinsics inspect-board --board charuco_4x4` | board specs unknown: infers squares and marker/square ratio |
| ChArUco | `uv run intrinsics charuco --camera iphone_leo` | phones (uses the videos listed in `config.toml`) |
| nominal FOV | `uv run intrinsics manual --camera realsense --hfov 69.4 --vfov 42.5` | RealSense D435 (factory intrinsics lost): datasheet RGB FOV |
| manual | `uv run intrinsics manual --camera X --fx 910 --cx 640 --cy 360` | values typed in |
| import | `uv run intrinsics import --camera realsense --file intr.json` | JSON/NPZ from `scripts/acquisition/realsense_calibrate.py` or similar |
| marker self-cal | `uv run intrinsics marker-selfcal --camera realsense` | **experimental, biased: do not use** (see below) |
| inspect | `uv run intrinsics list` · `uv run intrinsics show` | |

Results go to `outputs/phase1_intrinsics/<camera>.json` (the active result, read by later phases) and `<camera>__<method>.json` (history).

Notes:

- **Speed.** ChArUco commands decode only the key frames of a video (about 1 per 0.8 s on iPhone clips, more than 10× faster). Use `--all-frames` to decode everything.
- **Board inference.** If a board in `config.toml` still has zeros, `charuco` uses the inferred layout with square = 1 (arbitrary units). This is fine for intrinsics. Fill in `square_mm` and `marker_mm` once they are known.
- **RealSense.** The factory intrinsics were not saved, so we use the D435 RGB datasheet FOV (69.4° × 42.5° → fx ≈ 924 px, principal point at the centre, ±~5 %). The focal length will be refined jointly in later phases, using multi-camera observations of the probe and the CT/US registration.
- **`marker-selfcal` is a negative result.** It estimates the focal length from single markers (pose fitting with a profile likelihood). Validated on the iPhone against ChArUco (fx = 3460 px), it is strongly biased low: 2160 px from planar ChArUco markers, 1570 px from the probe markers, which are glued on a curved surface. It is kept for documentation and never made active unless `--activate` is given.

### Phase 2 — temporal sync  (`scripts/phase2_temporal_sync`)

```bash
uv run temporal-sync run --session all                 # signals + align + table
uv run temporal-sync signals --session sweep2 --markers   # add probe-marker speed (cameras)
uv run temporal-sync align --session sweep1 --set iphone_leo=1.0   # manual override
uv run temporal-sync show
```

How it works:

- **Signals.** On the US, the mean |ΔI| between unique frames inside the sector. On cameras, the frame-difference rate, plus marker speed with `--markers`.
- **Offsets.** Normalised cross-correlation of the signals gives the offset for every pair of streams. For each stream, the most confident route is kept: either direct to the US, or chained through another camera. Closure errors are reported as a consistency check.
- **Outputs** go to `outputs/phase2_temporal_sync/<session>/`:
  - `sync.json`: offsets, confidence, alternative routes;
  - `sync.png`: correlation curves and the aligned signals (**always look at it**);
  - `frame_table.csv`: for each unique US frame, the nearest frame of each camera.

### Phase 3 — probe tracking  (`scripts/phase3_tracking`)

```bash
uv run tracking run                                   # detect + marker-map + pose + smooth + report
uv run tracking detect --session sweep2 --streams iphone_leo --t-start 0 --t-end 25   # long 4K clips can be done in parts
uv run tracking overlay --session sweep2 --camera realsense --seconds 20              # visual check (mp4)
uv run tracking show
```

How it works:

- **Detection.** ArUco with tuned parameters (multi-scale adaptive thresholds, sub-pixel corners). 4K frames are detected at 1920 px and the corners are refined at full resolution. When a recently seen marker goes missing, it is re-detected in a ROI around the probe, up-sampled so that markers are ≥ 40 px. Markers that are still missing are propagated with KLT optical flow (forward–backward check, shape checks, at most 15 frames). Every corner is labelled `det`, `roi` or `klt`.
- **Marker map.** The pose of every probe marker is expressed in the frame of marker 3 (= the probe frame). Links between markers come from three sources:
  - co-visible detections in the same frame (lower weight when KLT is involved);
  - cross-camera simultaneous views, through the camera extrinsics estimated from instants where both cameras see the same marker;
  - hand-overs while the probe is still.
  
  The IPPE ambiguity of small markers is resolved by consensus. A maximum-support spanning tree from marker 3 places the other markers, followed by bundle adjustment. The four-sided geometry is then checked (angles between marker normals ≈ 90°/180°) and gives a cross-section estimate. Only calibrated cameras are used.
- **Pose.** Multi-marker PnP through the map. Single-marker ambiguities are resolved by temporal continuity. Each frame gets quality flags: `det|roi|klt|multi|ambiguous|high_reproj|small|outlier|unmapped_only|untracked|jump`.
- **Smoothing.** Outliers are rejected against the local median. Gaps longer than 0.25 s split the track (no interpolation across them). Translation and rotation (in the tangent space) are smoothed with a weighted local-linear Gaussian kernel. The track is then resampled at the **unique US frames** on the phase-2 clock.
- **Outputs** go to `outputs/phase3_tracking/`:
  - `marker_map.json`;
  - per `<session>/<camera>/`: `detections.npz`, `poses_raw.npz`, `track.csv` (per camera frame: raw + smoothed pose, flags), **`track_us.csv`** (probe pose at every unique US frame, `valid` = 0 where untracked);
  - `coverage.png`, `trajectory_<camera>.png`, `overlay_<camera>.mp4`.

Poses are in mm, in the camera frame (OpenCV convention), probe frame = marker 3. Cameras without intrinsics are only detected.

### Phase 3b — multi-camera fusion and triangulation  (`tracking fuse`)

```bash
uv run tracking fuse --session sweep2                          # extrinsics, fused pose, triangulation, plots
uv run tracking fuse-overlay --session sweep2 --from 16 --seconds 12   # mosaic video (all cameras)
```

- **World frame.** The RealSense camera frame (all cameras are static).
- **Clock refinement.** The phase-2 offsets of every camera are refined by maximising the epipolar consistency of corner correspondences (same marker, same corner) with the RealSense. Only slow instants are used.
- **Extrinsics.** The essential matrix of these correspondences gives the relative pose, with the metric scale taken from the triangulated marker edges (14 mm). Bundle adjustment then refines the extrinsics over the multi-camera instants. `--refine-map` and `--refine-focal` also free the marker map and the RealSense focal, but they are unstable with the current data, so they are off by default.
- **Fused pose.** Multi-camera PnP at every instant. Corners are interpolated in time between the two frames that bracket the instant. A camera that disagrees with the others is dropped for that instant. Errors are expressed in pixels of a virtual f = 1000 px camera, so the 4K iPhone does not dominate the other cameras.
- **Diagnostics:**
  - triangulated marker edge length vs 14 mm;
  - per-camera reprojection of the fused pose;
  - monocular vs fused track (depth / lateral / rotation), with how often each camera was rejected.
- **Outputs** go to `outputs/phase3_tracking/<session>/fused/`:
  - `fusion.json`;
  - `track.csv`, **`track_us.csv`** (fused probe pose at every unique US frame, in the world frame);
  - `cameras_3d.png`, `fused_vs_mono.png`, `triangulation.png`, `mosaic.mp4`.

`[paths].active_sessions` (currently `["sweep2"]`) restricts `--session all` to the sessions being analysed. `[tracking].map_sessions` lets the marker map, which describes the probe geometry, use every sweep.

### Phase 4 — CT and initial probe calibration  (`scripts/phase4_ct_calib`)

```bash
uv run ct run                 # segment + centerline + targets + mesh
uv run probe-calib preview    # camera frames with the probe axis (±, 10 mm ticks) and, once set, the US sector
uv run probe-calib run        # geometry + build + us-world
```

**CT** (`outputs/phase4_ct/`). Coordinates are CT mm from the NIfTI affine.

- **Segmentation.** The CBCT is not in HU, so the material threshold is found automatically (Otsu, ≈1700). The lumen is open at the branch ends, so plain hole filling does not work. Instead, each dark voxel gets an **enclosure** score: the fraction of 26 rays (up to 30 mm) that hit the wall. Lumen = enclosure ≥ 0.8, largest component. The wall is the material within 5 mm of the lumen; the rest (posts, platform) is `other`.
  - Outputs: `lumen/wall/other.nii.gz`, `qc_segmentation_mip*.png`.
- **Centerline.** 3D skeleton → graph of branches and junctions (spurs < 12 mm pruned), with the lumen radius along each branch.
  - Outputs: `centerline.json/csv`.
- **Targets** (`targets.json`, `main_vessel.csv`, `qc_targets_mip*.png`, `qc_measurement_plane.png`):
  - **trifurcation** = the junction cluster with ≥ 4 branches;
  - **measurement plane** = orthogonal to the main-vessel centerline in its straightest 30 mm stretch, with the expected diameter (equivalent, major, minor) of the lumen cut.
- **Meshes.** `meshes/lumen|wall|other.stl` (CT mm), viewable in 3D Slicer or ParaView.

**Probe calibration** (`outputs/phase4_probe_calib/`). It uses the phase-3 marker map and the 3b fusion.

- **From the markers.** The probe long axis is orthogonal to the four face normals. The cross-section is about 45 × 24 mm. Markers 2 and 3 sit on the wide faces (elevation direction), markers 1 and 4 on the narrow faces (lateral direction, along which the convex array runs).
- **Read on the preview** (`[probe_geometry]` in `config.toml`): `tip_sign` and `tip_distance_mm`, i.e. where the transducer face is along the axis. They were read on the RealSense frames with a water-refraction correction (+1, ≈85 mm). `lateral_flip` (image left/right) stays ambiguous until phase 5; `probe_calibration.json` stores both options.
- **`probe_calibration.json`** contains `T_probe<-image` and the US pixel → image-mm mapping: convex geometry from phase 0, radial speed-of-sound correction 1482/1540. Image frame: origin at the centre of the transducer face, x lateral, y depth, z elevation.
- **`sweep2/us_frames_world.npz/csv`** holds `T_world<-image` for every unique US frame, from the fused track. Plot: `us_sectors_world.png`.

Expected accuracy of this initial calibration: about ±10 mm on the face position and ±5–10° in orientation, plus the left/right ambiguity. Phase 5 refines it against the CT.

### Phase 5 — US segmentation and CT↔world registration  (`scripts/phase5_registration`)

Sweep 2 only. Outputs go to `outputs/phase5_registration/` (`ct_plate.json`) and `outputs/phase5_registration/sweep2/`.

```bash
uv run registration segment-us       # dark lumen cross-sections in every unique US frame
uv run registration segment-floor    # support-platform surface (bright floor band) in every posed US frame
uv run registration ct-plate         # support-platform face in the CBCT (plane)
uv run registration register         # CT <-> world rigid registration (constrained by the platform)
uv run registration validate         # 2-fold temporal cross-validation
uv run registration overlay --video  # CT lumen + plate cut drawn on the US frames
uv run registration run              # all of the above
```

**US lumen** (`us_lumen_components.csv`, `us_lumen_points.npz`, `qc_us_segmentation.png`).

- Quarter-resolution frame, Otsu threshold inside the sector, 2D **enclosure** (16 rays up to 30 mm must hit bright tissue), then filters on area, solidity, wall coverage, contrast and depth.
- **Temporal persistence.** Components are linked across nearby frames (≤ 12 US frames, centroid step ≤ 6 mm or 35 % of the diameter, similar size). Only tracks with ≥ 5 members are used for registration. Speckle gaps are isolated and get dropped; real cross-sections move smoothly while the probe slides. Result on sweep 2: 16 tracks, 124 of 852 components.

**Support platform.** The phantom is held on rods above a large flat box (≈ 38 × 21 cm). The box is in the CBCT, and its top face is the bright "floor" band in the US.

- `ct-plate`: uppermost half-maximum crossing of the plate skin, robust plane fit. Inliers 95 %, flatness SD 2.4 mm; the lumen lies 7–133 mm above the plate.
- `segment-floor`: per frame, strongest dark→bright step along 72 radial profiles, RANSAC line in image mm (`us_floor_points.npz`, `qc_us_floor.png`). Found in 334/525 posed frames.
- In world the floor points form a plane with 97 % inliers and **4.3 mm residual SD**. This is an end-to-end check of tracking + calibration along the vertical. The plane normal is only 3.3° from the mean probe axis.

**Registration** (`registration.json`, `us_points_ct.npz`, `registration.png`).

- Unknowns: rigid `T_ct<-world`, plus the lateral flip hypothesis from phase 4.
- Cost: robust (soft-L1, 1.5 mm) distance of the US lumen boundary points to the CT lumen surface (distance map), plus point-to-plane distance of the US floor points to the CBCT plate.
- **Initial search.** The plate fixes tilt and height. A scan over yaw (2°) × horizontal position (centre on CT centreline anchors) × flip, then local refinement of the best 40 candidates.
  - Without the plate, an unconstrained SO(3) search is used, but on this data it is ambiguous (several minima within 0.3 mm). It also wrongly suggested a 25° tilt, because the vessel itself rises and falls above the plate.
- **Result.** All candidates converge to a single solution.
  - Vessel residual: median 4.8 mm, p90 27 mm, 35 % < 3 mm.
  - Floor-to-plate: median 3.3 mm.
  - `lateral_flip = false` is confirmed: the flipped hypothesis is +9.4 mm worse.
- **Probe-calibration refinement** (`refine_calibration`) is **off**. It is not identifiable from these data: it wanted a > 20° change for < 0.2 mm gain and made the held-out error worse. The phase-4 calibration is kept.

**Validation** (`validation.json`). Re-fit on one half of the sweep and test on the other.

- Fit on the first half: held-out vessel median 6.3 mm (full fit: 4.6 mm).
- Fit on the second half: diverges (≈ 90 mm away). With about 8 lumen tracks per half, yaw and the slide along the vessel are not determined.
- So the solution needs the whole sweep. It is the only basin found, but its uncertainty along the vessel axis is not small.

**Overlay** (`overlay_ct_on_us.png`, `overlay_ct_on_us.mp4`, `overlay_agreement.csv`, `overlay_summary.json`). Green = CT lumen cut by the US plane, blue = CT plate cut, red = US lumen tracks.

- The CT lumen is visible in 350/525 posed frames.
- In 54 of the 104 frames with a US lumen track, more than half of the US contour lies within 5 mm of the CT cut.
- Remaining misalignments are mostly per-frame (fast probe motion, tracking jitter). They show up as a rotated plate line or a vessel offset by 1–4 cm.

### Phase 5b — pose smoothing and per-frame refinement  (`scripts/phase5b_refine`)

```bash
uv run refine smooth          # robust temporal smoothing of the tracked poses (bandwidth chosen on the platform)
uv run refine register        # local re-fit of the phase-5 registration on the smoothed poses -> us_frames_ct.npz
uv run refine validate        # all variants + cross-validation of the per-frame correction
uv run refine overlay --video # overlay with the final poses, before/after montage
uv run refine per-frame       # EXPERIMENTAL per-frame correction (not used downstream)
uv run refine run             # smooth + register + validate + overlay
```

Outputs: `outputs/phase5b_refine/sweep2/`. **`us_frames_ct.npz`** (`us_frame`, `t_ref`, `T_ct_image`, `robust_weight`) holds the final pose of every posed US frame in CT mm, and is the input for the later phases.

**Robust smoothing** (`smooth.py`, `smoothing.json/png`, `smoothing_bandwidths.csv`).

- Local-linear regression on SE(3) over a Gaussian window, iteratively reweighted (Tukey biweight). Single-frame glitches (marker flips, bad PnP, camera dropouts) are rejected instead of being smeared into their neighbours.
- **The bandwidth is chosen on the platform residual only** (p90, then SD), so the vessel is an independent check. Chosen h = 0.2 s, which rejects 30 glitch frames.
- Effect:
  - platform residual SD 13.9 → 4.3 mm, p90 7.6 → 6.9 mm;
  - vessel (independent) median 4.72 → 3.95 mm, < 5 mm 52 % → 59 %.
- Re-fitting the global registration on the smoothed poses moves it by only 0.8° / 5.5 mm.

**Overlay.** Frames with > 50 % of the US lumen contour within 5 mm of the CT cut go from 54 to **65 of 104**, and the mean from 49 % to 58 % (`overlay_before_after.png`, `overlay_ct_on_us_refined.mp4`).

**Per-frame correction (experimental, off).** A joint least-squares problem over all frames (`refine.py`):

- one small correction per frame in the image frame;
- residuals: US lumen → CT lumen surface, US floor → CT plate;
- a quadratic size prior and a robust random-walk prior in time.

On sweep 2 it does not generalise:

- with the platform only, the floor fits to 0.65 mm but the vessel gets *worse* (3.95 → 4.19 mm). Floor depth is also affected by speed-of-sound and refraction through the phantom, so it is not purely a pose error;
- with the lumen, 2-fold CV over lumen tracks gives held-out medians 3.71 → 3.97 and 4.16 → 4.47 mm.

A low-dimensional drift model (correction knots every 2.5–45 s) overfits the same way. The lumen data of this sweep (16 tracks) can determine the global registration and nothing more.

Note: the CT distance map is float32, so the finite-difference step is set explicitly (`diff_step=1e-3`). The default step gives a noisy Jacobian. Phase-5 results were re-checked after this fix and are unchanged (4.72 mm).

### Phase 6 — MVP overlay  (`scripts/phase6_overlay`)

```bash
uv run overlay run            # slice + render --video
uv run overlay render --frames 1034 1557
```

- **Expected contours.** For every posed frame, the CT lumen mesh and the outer-wall mesh are intersected with the US image plane (`scene.py`, mesh–plane slicing). Each contour keeps, per vertex, the 3D wall normal in the image frame (used by phases 8–10). Contours are stored in `contours.npz` and listed in `contours_index.csv`.
- **Labels** come from the CT centreline: the main vessel (main path of phase 4), the two small trifurcation branches, side branches, and "trifurcation" near the junction.
- **Display** (`display.py`, shared by phases 7–10), 1920 × 1080 in the US-screen layout:
  - left: the captured machine screen with the contours and labels (lumen solid, wall dashed);
  - right column: the CBCT resliced on the same plane in the same fan geometry, a top view of the phantom with the probe footprint and the target plane, and a text panel.
- **Result.** Expected vessel in 366/525 posed frames (main vessel 296, trifurcation 70, side branches 65, trifurcation branches 26 / 15). Outputs: `render.png`, `replay.mp4`.

### Phase 7 — Module 1: plane guidance  (`scripts/phase7_guidance`)

```bash
uv run guidance run
```

- **Target.** The phase-4 measurement plane (orthogonal to the main vessel in its straightest stretch); a custom plane can be set in `[guidance]`.
- **Target probe pose** (`guidance.py: target_pose`): the pose in which
  - the image plane is the target plane;
  - the target centre lies on the central scan line;
  - the beam is as vertical as possible;
  - the transducer face stays on the current **resting plane** (the horizontal plane through the face; "up" = support-platform normal). If the target would then be shallower than its radius + 10 mm, the probe is lifted.
- **Guidance = current pose → target pose**, shown with two widgets in the right column (`widgets.py`):
  - **Rotation, with the probe model.** A 3D view of the probe now (grey, markers coloured and numbered) and in the target orientation (green ghost outline), drawn at the same place so that only the rotation is visible, with a curved arrow around the rotation axis. The view follows the probe's heading (screen right = marker 1 side) and looks from behind-left and above. Below it: total angle and its split into tilt / rotate / rock.
  - **Translation, with arrows.** A top view of the probe footprint on the resting plane with **up/down** (towards the marker 3 / marker 2 face) and **left/right** (towards the marker 4 / marker 1 side = image left/right) arrows. Arrow length grows with the distance; arrows are hidden within tolerance (5 mm); "lift the probe X mm" when needed.
- **Probe model** (`probe_model.py`). The real probe STL is `DATA/probe/probe_C4-1.stl`, set with `[guidance] probe_stl` (project-relative path; Windows absolute paths must use single quotes in TOML).
  - **Automatic alignment** to the US image frame. The long axis is the principal axis, snapped to the CAD axes when within 15°. The face is the wider end (the head), and the origin is the apex of the convex face. The lateral sign comes from the orientation notch, which by the screen convention is on the image left (`probe_notch_side`).
  - **Check:** `probe_model_qc.png` (three views with the markers and the US sector) and `probe_stl_alignment.json` (transform, marker-to-surface distances 4–9 mm).
  - An explicit pose can be given with `probe_stl_T_image_model`.
  - The mesh is simplified for rendering only (`probe_render_cell_mm`, 16.6k → 2.5k faces). The aligned copy is written to `probe_model_aligned_image_frame.stl`; the user's STL is never overwritten.
  - With `probe_stl = ''` the parametric model is used (`probe_model_parametric.stl`).
- **Per frame** (`guidance.csv`):
  - plane error: angle, signed distance, centroid distance, tilt / rotate / rock / slide;
  - the move on the resting plane: `move_lateral_mm`, `move_elevation_mm`, `lift_mm`;
  - the rotation to the target probe: `rot_total_deg` and its tilt / rotate / rock;
  - the short instructions that go with the widgets, plus the FOV / depth checks. The older marker-based text is kept in `instructions_text`.
- **Timeline** (`guidance_timeline.png`): plane error, moves and rotation over time.
  - Sweep 2 does not converge: it is a sweep, not an attempt to reach this plane.
  - Closest approach at t = 25.7 s: plane 13° from the target and passing through it, but the target is 41 mm to the left; "move 41 mm left (marker 4 side) and lift the probe 17 mm, rotate 14°".
- `replay_guidance.mp4`: the target-plane line on the US image (magenta), the CT reslice and **only the 3D probe box**. No move arrows and no text in the right column. When the probe is not tracked, the box shows only the probe in the **last tracked pose** ("tracking lost: last tracked pose"), with no correction (no green target, no angles). The move on the resting plane is still computed and logged in `guidance.csv`. The final replay of phase 10 keeps both widgets and the score text.

### Phase 8 — Module 2: edge visibility  (`scripts/phase8_visibility`)

```bash
uv run visibility run
```

- **Prediction**, per point of the expected contour:
  - incidence angle θ between the scan line (radial from the convex apex) and the in-plane wall normal;
  - out-of-plane component |n_z| of the 3D wall normal;
  - combined as V = cos²θ · √(1 − n_z²).
- **Measurement.** Max |dI/ds| along the scan line within ±4 mm (tolerates the registration error), normalised by the frame's median gradient. The same is also measured along the wall normal.
- **Validation** (`visibility_validation.json/png`):
  - with the expected (CT) contours: Spearman ρ = 0.16 (incidence alone 0.14, out-of-plane alone 0.06, depth −0.04). This is well above the null in which the pattern is rotated around each contour (0.055 ± 0.012), but weak, because the expected contour is off by ~4 mm;
  - **registration-free check** on the US-segmented lumen contours: ρ = 0.44, and edges hit perpendicularly (θ < 30°) are 2× stronger than tangent ones (θ > 60°): 5.3 vs 2.7.
  - So the incidence physics holds; the CT-based prediction is limited by registration accuracy.
- Display: contour coloured by V (red = tangent / oblique, green = perpendicular), `replay_visibility.mp4`.

### Phase 9 — Module 3: measurement check  (`scripts/phase9_measure`)

```bash
uv run measure run
```

- **Cuts used.** Closed vessel cuts fully inside the sector, crossing the vessel axis (no grazing cuts), α ≤ 70°: 242 cuts in 232 frames.
- **True diameter.** CT cross-section orthogonal to the centreline at the nearest point.
- **CT in the same plane.** The axial caliper (along the scan line, through the centroid), minor/major axis and equivalent diameter.
- **US.** The matching US lumen component, speed-of-sound corrected (1482/1540) and uncorrected (machine calipers: +3.9 %).
- **Obliquity model.** The chord L = D / √(cos²α cos²φ + sin²φ), with φ = caliper vs in-plane vessel axis. It predicts the CT chord with a 3.7 % median error.
  - Because the vessel lies roughly horizontally under a near-vertical probe, the axial caliper often runs across the minor axis (φ ≈ 90°) and is barely affected.
  - The elongation is lateral instead: CT axial vs true is −1.7 / +6.1 / +10.4 / +8.6 % for α < 15 / 15–30 / 30–45 / > 45°.
- **US vs CT.**
  - The segmented dark core underestimates (−39 % vs CT same plane): it excludes the bright inner wall echo.
  - A **sonographer-style edge caliper** (strongest dark→bright transition on each side) gives −15 % vs CT same plane (IQR −26..−6 %) and **−8 % vs true**.
  - The remaining bias mixes registration error (~4 mm) and the CT lumen threshold; a nominal phantom diameter would settle it.
- Outputs: `measurements.csv`, `measure_summary.json`, `measure_obliquity.png`, `render_measure.png` (US caliper red, CT caliper green).

### Phase 10 — Module 4: score and feedback  (`scripts/phase10_score`)

```bash
uv run score run
```

- **Score, per frame with a measurable cut.** A weighted geometric mean (0–100) of:
  - plane error to the target (phase 7);
  - predicted visibility at the two caliper points (phase 8 model);
  - CNR of lumen vs a 1–4 mm wall ring on the US image;
  - measured edge sharpness (phase 8, normalised to the 90th percentile of the sweep).
- **Rule-based feedback** (`score.py`):
  - plane → target instruction;
  - oblique cut of the vessel shown, with the expected caliper error and the tilt/rotate that makes it a cross-section;
  - invisible caliper edge with its clock position and reason, e.g. "edge at 9 o'clock predicted invisible: beam is tangent to the wall (incidence 82 deg); rock ~25 deg (beam towards the marker 4 side)";
  - low CNR → gain / focus depth;
  - soft edges → focus / depth;
  - tracking glitch → feedback unreliable.
- **Result.**
  - 232 frames with a measurable cut; median score 20 (geometric 9: the sweep is far from the target plane most of the time; image 35).
  - Best frames around t = 25.6 s (score ~68): main vessel well visible but cut at ~45°.
- Outputs: `score.csv`, `score_summary.json`, `score_timeline.png`, `render_score.png`, and **`replay_final.mp4`** (all modules together).

## Roadmap

| phase | content | command (planned) |
|---|---|---|
| 0 | data inventory, US geometry | `inventory` ✅ |
| 1 | camera intrinsics | `intrinsics` ✅ |
| 2 | temporal synchronisation | `temporal-sync` ✅ |
| 3 | probe tracking (detection + KLT, marker map, pose, smoothing) | `tracking` ✅ |
| 3b | multi-camera fusion + triangulation (common world frame) | `tracking fuse` ✅ |
| 4 | CT segmentation, centerlines, targets; initial probe calibration | `ct`, `probe-calib` ✅ |
| 5 | US lumen + platform segmentation, CT↔world registration (platform-constrained), CT overlay on US | `registration` ✅ |
| 5b | robust pose smoothing, registration re-fit, final per-frame CT poses (per-frame correction: experimental) | `refine` ✅ |
| 6 | MVP overlay: expected contours + labels, CT reslice, US-screen replay | `overlay` ✅ |
| 7 | plane guidance (tilt / rotate / rock / slide, FOV and depth checks, convergence) | `guidance` ✅ |
| 8 | edge visibility prediction + validation | `visibility` ✅ |
| 9 | measurement check (US vs CT vs true, obliquity) | `measure` ✅ |
| 10 | explainable score + feedback, final replay | `score` ✅ |

Convention for new phases: create `scripts/phaseN_<name>/` with a `cli.py` exposing `main(argv)`, then register it in `main.py` (`PHASES`) and in `[project.scripts]` of `pyproject.toml`.

## Pending inputs

- ChArUco boards: number of squares and sizes (`config.toml → [boards.*]`). Layouts are currently inferred.
- Check that Lewis' ChArUco videos were shot with the same lens/zoom as his sweep video: the calibration gives fx ≈ 864 px at 1080p (HFOV ≈ 96°), which looks wide.
