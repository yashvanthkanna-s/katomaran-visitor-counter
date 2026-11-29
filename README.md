# Visitor Counter (CPU-Optimized)

Counts unique visitors in a video file or a live RTSP stream by their faces, and logs when each one enters and leaves.

Each frame goes through: lightweight scene motion probe & adaptive detection scheduling → face detection (`YOLOv8n-face`, with 5 landmarks) → velocity-assisted IoU tracking → track-aware ArcFace embedding (`InsightFace w600k_mbf`, cached across steady frames) → matching against bounded per-visitor gallery, or registering a new visitor → crash-safe entry and exit logging. Everything runs strictly on **CPU** with ONNX Runtime and OpenCV (no CUDA required).

---

## Architecture Overview

### Original vs. Optimized Pipeline

| Stage | Original Implementation | Optimized Implementation |
| --- | --- | --- |
| **Detector Session** | Recreated `ort.InferenceSession` on every `detect()` call (`~264 ms/call`) | Persistent session loaded once; physical-core `PAR-2` (`intra=8, inter=2`, `42.4 ms`) |
| **Mirror Fallback** | Copied & resized full 4K/4MP frame on every empty detection cycle | Flips only the already-resized `640×360` buffer; skipped automatically on static empty scenes |
| **Detection Cadence** | Fixed `detection_frame_skip=2` regardless of scene activity | **Adaptive Detection Scheduling** (`2` active → `4` empty motion backoff → `6` idle, instant wake on pure-NumPy 2×2 motion) |
| **Tracking** | Static-box greedy IoU | Velocity-assisted IoU (`vx, vy` projection) + track overlap detection for crossover safety |
| **Recognition & Gallery** | Ran `align_face` + `Laplacian` + ArcFace on every frame/track; unbounded `embs` bug | Cheap pre-filters before `align_face`, **Track-Aware Embedding Cache** (`79–86%` fewer ArcFace calls), `SEQ` (`7.3 ms`), fixed `max_per_id` bound |
| **Frame Buffer & I/O** | `PREFETCH_FRAMES=48` (`~1.2 GB` 4K RAM); synchronous 4K PNG writes; DB committed before crop write | `PREFETCH_FRAMES=4` (`1` for RTSP); atomic `.tmp.jpg` crop write **before** DB commit; bounded async PNG writer |

### Code Layout

```text
run.py                  CLI entry point, execution profile loading & validation, signals, metrics.json
eval.py                 Unmodified official scorecard & baseline comparator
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
tests/
  test_visitor_counter.py  10 unit, regression, crash-safety, and simulated RTSP tests
results/
  baseline_results.json / baseline_report.md
  optimized_results.json / performance_comparison.md
```

---

## Setup (CPU-Only)

Tested on Python `3.14.3` (also compatible with Python `3.11` / `3.12`) on Windows CPU (`CPUExecutionProvider`):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_models.py    # downloads into models/ and verifies sha256
```

## Videos

Download the 23 videos (`22` `record_20250620_*.mp4` and `video_sample1.mp4`) from the shared Drive folder into `data/`. Video files are git-ignored.

---

## Running

### Video File
```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

### Execution Profiles (`--profile`)
Switch between resource-aware presets without duplicating config files (all profiles keep `det_input_size=640` and preserve counting, tracking, recognition, crops, and logs):

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile accuracy --out out/acc/
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile balanced --out out/bal/
python run.py --source data/record_20250620_190324.mp4 --config config.json --profile performance --out out/perf/
```

- **`accuracy`**: Fixed `detection_frame_skip=2`, `mirror_fallback="always"`, `0.4 s` recognition refresh.
- **`balanced`** *(default)*: Adaptive detection (`active=3`, `empty_motion_backoff=4`, `idle=6`), `mirror_fallback="auto"`, `1.0 s` recognition cache.
- **`performance`**: Wider adaptive intervals (`active=4`, `empty_motion_backoff=6`, `idle=10`), `1.5 s` recognition cache.

### Live RTSP Camera Stream
```bash
python run.py --source rtsp://user:pass@camera-ip:554/stream --config config.json --out out/rtsp/
```
- `LiveSource` keeps only the latest frame in a single-slot buffer; `Prefetcher` sets `depth=1` for `LiveSource` to avoid queue latency buildup.
- Automatic reconnection on stream drop (`reconnect_s=1.0`) with strictly increasing timestamps.
- `Ctrl+C` or `SIGTERM` flushes `visitors.db`, `events.jsonl`, `metrics.json`, and drains pending frame writes cleanly.

---

## Evaluation (`eval.py`) & Tests

```bash
# Run official scorecard against a video
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/eval_190324

# Compare against saved unmodified baseline
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/eval_190324 --baseline results/baseline_190324.json

# Crash-recovery test (abrupt kill after DB write, then resume)
python eval.py --source data/video_sample1.mp4 --config config.json --out out/eval_kill --kill-after 3

# Automated unit, regression & simulated RTSP tests
python -m pytest tests -v
```

---

## Benchmark Summary (Measured on 8-Core / 16-Thread Laptop CPU)

| Video | Baseline FPS | Optimized FPS (`balanced`) | Speedup | Baseline Peak RAM | Optimized Peak RAM | Visitors (Orig → Opt) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `record_20250620_190324.mp4` (4MP, 60s) | `4.88 fps` | **`39.78 fps`** (`1.59x` RT; `47.75 fps` on `performance`) | **8.15x** (`+715%`) | `956 MB` | **`432 MB`** (`-54.8%`) | `3 → 3` (PASS) |
| `record_20250620_183903.mp4` (4MP, 60s) | `4.94 fps` | **`30.05 fps`** (`1.20x` RT) | **6.08x** (`+508%`) | `958 MB` | **`432 MB`** (`-54.9%`) | `6 → 6` (PASS) |
| `video_sample1.mp4` (4K, 8s) | `5.87 fps` | **`15.38 fps`** (`21.98 fps` warm) | **2.62x** (`3.74x` warm) | `1816 MB` | **`811 MB`** (`-55.3%`) | `6 → 6` (PASS) |
| `--kill-after 3` (`video_sample1.mp4`) | `FAIL` | **`PASS`** (`22.07 fps`) | Fixed | `1818 MB` | **`817 MB`** | `6 → 6` (PASS) |

See [OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md), [results/performance_comparison.md](results/performance_comparison.md), [TECHNICAL_DEFENSE.md](TECHNICAL_DEFENSE.md), [INTERVIEW_QA.md](INTERVIEW_QA.md), and [DEMO_GUIDE.md](DEMO_GUIDE.md) for full details.

---

## Configuration (`config.json`)

All original 10 keys remain backward-compatible. New optional keys:

| Key | Default | Meaning |
| --- | --- | --- |
| `prefetch_frames` | `4` | File prefetch queue depth (`LiveSource` always uses `1`). |
| `adaptive_detection` | `true` | Enable `AdaptiveScheduler` (`false` restores fixed `detection_frame_skip`). |
| `adaptive_min_skip` | `2` | Detection interval during track-loss recovery. |
| `adaptive_active_skip` | `3` | Detection interval when all active tracks are identified and steady. |
| `adaptive_empty_motion_skip` | `4` | Backoff interval after repeated moving-yet-empty cycles. |
| `adaptive_idle_skip` | `6` | Maximum skip during static empty scenes (wakes immediately on motion). |
| `mirror_fallback` | `"auto"` | `"auto"`, `"always"`, or `"never"`. |
| `mirror_interval` | `4` | Empty-motion cycles between mirrored checks in `"auto"` mode. |
| `embedding_cache_enabled` | `true` | Enable track-aware ArcFace embedding reuse. |
| `recognition_interval_s` | `1.0` | Maximum seconds between ArcFace refreshes on a locked track. |
| `recognition_cache_margin` | `0.12` | Extra similarity margin above `match_threshold` required before caching. |
| `execution_profile` | `"balanced"` | Default profile label (`accuracy`, `balanced`, `performance`). |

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
