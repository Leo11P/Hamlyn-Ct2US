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
│   ├── phase3_tracking/        # marker detection + KLT, marker map, probe pose, smoothing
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

## Roadmap

| phase | content | command (planned) |
|---|---|---|
| 0 | data inventory, US geometry | `inventory` ✅ |
| 1 | camera intrinsics | `intrinsics` ✅ |
| 2 | temporal synchronisation | `temporal-sync` ✅ |
| 3 | probe tracking (detection + KLT, marker map, pose, smoothing) | `tracking` ✅ |
| 3b | multi-camera fusion + triangulation (common world frame) | `tracking fuse` ✅ |
| 4 | CT segmentation, centerlines; initial probe calibration | `ct`, `probe-calib` |
| 5 | joint CT↔world registration + calibration refinement (US-based) | `registration` |
| 6 | CT overlay on US frames (replay) | `overlay` |
| 7–10 | plane guidance, edge-visibility prediction, measurement check, score | `guidance`, `visibility`, `measure`, `score` |

Convention for new phases: create `scripts/phaseN_<name>/` with a `cli.py` exposing `main(argv)`, then register it in `main.py` (`PHASES`) and in `[project.scripts]` of `pyproject.toml`.

## Pending inputs

- ChArUco boards: number of squares and sizes (`config.toml → [boards.*]`). Layouts are currently inferred.
- Check that Lewis' ChArUco videos were shot with the same lens/zoom as his sweep video: the calibration gives fx ≈ 864 px at 1080p (HFOV ≈ 96°), which looks wide.
