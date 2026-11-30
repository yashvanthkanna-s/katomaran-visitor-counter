# Visitor Counter (CPU-Optimized) + NOIR / VISION Control Center

> **Demo Video Walkthrough (Loom)**: https://www.loom.com/share/90ed8e2681de4721ab46536fecde3d51

Counts unique visitors in a video file or a live RTSP stream by their faces, and logs when each one enters and leaves.

Each frame goes through: lightweight scene motion probe & adaptive detection scheduling → face detection (`YOLOv8n-face`, with 5 landmarks) → velocity-assisted IoU tracking → track-aware ArcFace embedding (`InsightFace w600k_mbf`, cached across steady frames) → matching against bounded per-visitor gallery, or registering a new visitor → crash-safe entry and exit logging. Everything runs strictly on **CPU** with ONNX Runtime and OpenCV (no CUDA required).

---

## Hardware & Runtime Environment (Verified)

| Component | Verified Specification |
| --- | --- |
| **CPU Model** | `AMD Ryzen 7 7735HS with Radeon Graphics` (8 physical cores / 16 logical cores) |
| **GPU / CUDA** | None used (CPU-only execution; no CUDA dependency) |
| **System RAM** | `15.31 GB` |
| **OS / Python** | Windows, Python `3.14.3` (also compatible with Python `3.11` / `3.12`) |
| **ONNX Runtime Provider** | `CPUExecutionProvider` (`onnxruntime==1.31.1`) |

---

## Architecture & Optimizations

| Stage | Original (`master`) | Optimized (`optimize`) |
| --- | --- | --- |
| **Detector Session** | Recreated `ort.InferenceSession` on every `detect()` call (`263.7 ms/call`) | Persistent session loaded once; physical-core `PAR-2` (`intra=8, inter=2`, `42.4 ms`) |
| **Mirror Fallback** | Copied & resized full 4K/4MP frame on every empty detection cycle | Flips only the already-resized `640×360` buffer; skipped automatically on static empty scenes |
| **Detection Cadence** | Fixed `detection_frame_skip=2` regardless of scene activity | **Adaptive Detection Scheduling** (`2` active/empty-motion → `3` steady → `6` idle, instant wake on pure-NumPy 2×2 motion) |
| **Tracking** | Static-box greedy IoU | Velocity-assisted IoU (`vx, vy` projection) + track overlap detection for crossover safety |
| **Recognition & Gallery** | Ran `align_face` + `Laplacian` + ArcFace on every frame/track; unbounded `embs` bug | Cheap pre-filters before `align_face`, **Track-Aware Embedding Cache** (`84–86%` cached skips), `SEQ` (`7.3 ms`), fixed `del lst[1]` cap |
| **Frame Buffer & I/O** | `PREFETCH_FRAMES=48` (`~1.2 GB` 4K RAM); synchronous 4K PNG writes; DB committed before crop write | `PREFETCH_FRAMES=4` (`1` for RTSP); atomic `.tmp.jpg` write **before** DB commit; bounded async PNG writer |

### Code Structure

```text
run.py                  CLI entry point, execution profile loading & validation, signals, metrics.json
eval.py                 Unmodified official scorecard & baseline comparator
config.json             Centralized configuration with validated execution profiles
vcount/
  source.py             Video file (VideoSource) and RTSP live stream (LiveSource) input
  models.py             CPU physical-core thread tuning and persistent ONNX Runtime sessions
  detector.py           YOLOv8n-face ONNX detector with preallocated blob & resized mirror fallback
  scheduler.py          AdaptiveScheduler + pure-NumPy 2x2 MotionProbe
  align.py              5-landmark ArcFace alignment and crop quality scoring
  recognition.py        ArcFace embedder and bounded cosine-similarity Gallery
  tracker.py            Velocity-assisted IoU tracker and crossing-track overlap detector
  visits.py             Entry/exit state machine with grace period
  pipeline.py           Per-frame pipeline, track-aware recognition cache, Prefetcher
  store.py              Crash-safe SQLite, events.jsonl, events.log, JPEG crops, async PNG frames
  perf.py               Lightweight CPU performance intelligence counters
ui/                     NOIR / VISION Streamlit control center (separate UI dependencies)
tests/                  Automated unit, regression, crash-safety, and simulated RTSP tests
results/                Baseline, optimized, and 23-video benchmark JSON/markdown reports
sample_output/          Genuine sample logs, face crops, and SQLite database from record_20250620_190324.mp4
```

---

## Setup & Installation (CPU-Only)

### 1. Backend Virtual Environment & Dependencies
```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Model Weights Download & SHA-256 Verification
```bash
python scripts/download_models.py    # downloads yolov8n-face.onnx and w600k_mbf.onnx into models/ and verifies sha256
```

### 3. Videos
Download the 23 dataset videos (`22` `record_20250620_*.mp4` and `video_sample1.mp4`) into `data/`. Video files are git-ignored.

### 4. Optional UI Setup (`NOIR / VISION`)
See [UI_README.md](UI_README.md) for separate frontend dependencies (`ui/requirements-ui.txt`) and launch instructions (`streamlit run ui/app.py`).

---

## Running, Evaluation & Testing Commands

### Run on a Video File
```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/demo
```

### Execution Profiles (`--profile`)
```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile accuracy --out out/acc
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile balanced --out out/bal
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile performance --out out/perf
```

### Live RTSP Camera Stream
```bash
python run.py --source rtsp://user:pass@camera-ip:554/stream --config config.json --out out/rtsp_live
```

### Official Scorecard (`eval.py`) & Crash Recovery
```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/eval_190324 --baseline results/baseline_190324.json
python eval.py --source data/video_sample1.mp4 --config config.json --out out/eval_kill --kill-after 3
```

### Automated Regression Tests
```bash
python -m pytest tests -v
```

### NOIR / VISION UI Control Center
```bash
streamlit run ui/app.py
```

---

## Measured Benchmark Highlights (`eval.py`)

| Video | Baseline FPS | Final Optimized FPS (`balanced`) | Speedup | Peak RAM (Orig → Opt) | Visitors (Orig → Opt) |
| --- | ---: | ---: | ---: | ---: | --- |
| `record_20250620_190324.mp4` | `4.88 fps` | **`21.72 fps`** (`47.75 fps` `performance`) | **4.45x** (`9.78x` `performance`) | `956 → 432 MB` (`-54.8%`) | `3 → 3` (PASS) |
| `record_20250620_183903.mp4` | `4.94 fps` | **`24.37 fps`** | **4.93x** | `958 → 432 MB` (`-54.9%`) | `6 → 6` (PASS) |
| `video_sample1.mp4` | `5.87 fps` | **`12.19 fps`** | **2.08x** | `1816 → 815 MB` (`-55.1%`) | `6 → 6` (PASS) |
| `--kill-after 3` (`video_sample1.mp4`) | `FAIL` | **`PASS`** (`14.88 fps`) | Crash-safe | `1818 → 817 MB` | `6 → 6` (PASS) |

See [RESULTS.md](RESULTS.md) and [FINAL_VALIDATION_REPORT.md](FINAL_VALIDATION_REPORT.md) for the complete 23-video evaluation and detailed tables.

---

## Configuration (`config.json`)

All original 10 keys remain intact and backward-compatible (`num_threads`, `detection_frame_skip`, `det_input_size`, `det_conf`, `min_face_px`, `track_max_age_s`, `exit_grace_s`, `registration_min_quality`, `match_threshold`, `models`). Additional validated keys:

| Key | Default | Purpose |
| --- | --- | --- |
| `prefetch_frames` | `4` | File frame prefetch queue depth (`LiveSource` always uses `1`). |
| `adaptive_detection` | `true` | Enables `AdaptiveScheduler` (`false` restores fixed cadence). |
| `adaptive_min_skip` | `2` | Detection cadence during identified track-loss recovery. |
| `adaptive_active_skip` | `3` | Detection cadence when all visible tracks are locked and steady. |
| `adaptive_empty_motion_skip` | `2` | Detection cadence when scene has motion without active tracks (prevents skipping 2-frame glances). |
| `adaptive_idle_skip` | `6` | Maximum cadence during static empty intervals (wakes immediately on motion). |
| `mirror_fallback` | `"auto"` | `"auto"`, `"always"`, or `"never"`. |
| `mirror_interval` | `4` | Empty-motion cycles between mirrored checks in `"auto"` mode. |
| `embedding_cache_enabled` | `true` | Enables track-aware ArcFace caching. |
| `recognition_interval_s` | `1.0` | Maximum seconds between ArcFace refreshes on a locked track. |
| `recognition_cache_margin` | `0.12` | Extra similarity margin above `match_threshold` required before caching. |
| `execution_profile` | `"balanced"` | Default profile preset (`accuracy`, `balanced`, `performance`). |

---

## Assumptions & Limitations

- **CPU-Only Execution**: Runs strictly on CPU via `CPUExecutionProvider`; no GPU acceleration is required or used.
- **4K Video Decoding Ceiling**: Raw H.264 CPU decoding on 3840×2160 (`video_sample1.mp4`) caps out at `46.8 fps`, bounding end-to-end throughput on dense 4K footage.
- **RTSP Verification Scope**: `LiveSource` reconnection, monotonic timestamp stitching, and `depth=1` bounded buffering were verified via mock capture simulation in `tests/test_visitor_counter.py`; live physical RTSP camera hardware was not available for testing.
- **Small Background Faces**: Faces smaller than `40 px` (at `GOOD_FACE_PX=80` and `registration_min_quality=0.5`) are intentionally not registered (e.g. `record_20250620_184605.mp4` yields `0` visitors under both `accuracy` and `balanced`).

---

## Output (`--out` directory)

```text
events.jsonl            one JSON object per event
events.log              human-readable log: tracking, embedding, recognition, registration, entry, exit
visitors.db             SQLite: faces and events
metrics.json            speed, latency, and performance_intelligence stats written at shutdown
logs/entries/YYYY-MM-DD/<face_id>_entry_<video_time_s>.jpg
logs/exits/YYYY-MM-DD/<face_id>_exit_<video_time_s>.jpg
logs/frames/YYYY-MM-DD/<face_id>_<event>_<video_time_s>.png
```

## Model Licences

- `w600k_mbf.onnx` (InsightFace `buffalo_s`): InsightFace's pretrained models are available for **non-commercial research purposes only**. See https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: YOLOv8-face by derronqi (https://github.com/derronqi/yolov8-face), GPL-3.0, built on Ultralytics YOLOv8 (AGPL-3.0). The ONNX export comes from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

This project is a part of a hackathon run by
https://katomaran.com
