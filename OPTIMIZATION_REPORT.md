# Optimization Engineering Report

## 1. Executive Summary
The original CPU Visitor Counter processed 4K/4MP videos at **4.88–5.87 FPS** (`~0.2x` real-time), took **>5 minutes** to process a 60-second 4MP recording, consumed up to **1.82 GB RAM** (`7.7–11.1 s` per-frame latency), and failed `eval.py --kill-after` due to a DB/crop commit ordering bug.

Through empirical stage profiling, systems-level ONNX Runtime/OpenCV tuning, memory lifecycle fixes, and four targeted architectural innovations—**Adaptive Detection Scheduling**, **Track-Aware Recognition Caching**, **Lightweight CPU Performance Intelligence**, and **Resource-Aware Execution Profiles**—the pipeline now achieves:
- **21.72–24.37 FPS** (`0.87x–0.97x` real-time) on 60s 4MP videos under the default accuracy-safe `balanced` profile (**4.45x–4.93x speedup**), and **47.75 FPS (`1.91x` real-time, 9.78x speedup)** under the `performance` profile,
- **54.8%–55.1% peak RAM reduction** (`1816 → 815 MB` on 4K, `956 → 432 MB` on 4MP),
- **95.6%–98.1% lower per-frame latency** (`11,137 ms → 233.6 ms` p50 on `190324`),
- **62%–65% fewer CPU-seconds** on 60s CCTV recordings,
- **100% preserved unique visitor counts** across all benchmarked videos (including `190928`) and **passing `eval.py --kill-after` crash recovery**.

---

## 2. Profiling Methodology & Original Bottlenecks
We profiled the unmodified codebase using `eval.py` and an isolated per-stage timer on an 8-core / 16-thread laptop CPU (`AMD Ryzen 7 7735HS with Radeon Graphics`, 15.31 GB RAM, `CPUExecutionProvider`).

### Baseline Stage Breakdown (`video_sample1.mp4`, 240 frames)
- `detector.detect`: **31.649 s (81.4%)**, 120 calls (**263.74 ms/call**)
- `store.save_frame`: **4.477 s (11.5%)**, 9 calls (**497.45 ms/call**)
- `align_face` + `face_quality`: **1.040 s (2.7%)**, 1,527 calls each
- `embedder.embed`: **0.398 s (1.0%)**, 15 calls (**26.54 ms/call**)
- `tracker.update`: **0.044 s (0.1%)**

### Root Causes Identified
1. **Per-Call ONNX Session Reconstruction (`vcount/detector.py:51`)**: `Detector.detect()` created a brand-new `ort.InferenceSession` on every detection call (`~220 ms` wasted per frame on graph load + memory planner + threadpool teardown).
2. **Thread Oversubscription (`vcount/models.py:17-22`)**: Setting both `intra_op_num_threads` and `inter_op_num_threads` to `os.cpu_count()` (`16` logical SMT threads on `8` physical cores) with `ORT_PARALLEL` degraded `yolov8n-face` (`138.3 ms` vs `42.4 ms` at `PAR-2 intra=8`) and `w600k_mbf` (`33.9 ms` vs `7.3 ms` at `SEQ intra=8`).
3. **Unconditional Double Full-Frame YOLO on Empty Scenes (`vcount/pipeline.py:58-61`)**: Whenever `detect(frame)` returned `[]`, the pipeline copied and flipped the full 4K/4MP frame and ran YOLO a second time on every empty cycle (`record_20250620_190324.mp4` slowed down `-29%` in its final empty tenth).
4. **48-Frame 4K Prefetch Hoarding (`vcount/pipeline.py:120`)**: `PREFETCH_FRAMES = 48` retained ~1.2 GB of decoded 4K frames in RAM and inflated read-to-finished latency to 7.7–11.1 s.
5. **Synchronous 4K PNG Encoding (`vcount/store.py:123-126`)**: `save_frame()` blocked the main inference thread for `~497 ms` per event writing uncompressed-speed default PNGs.
6. **Redundant ArcFace & Affine Alignment (`vcount/pipeline.py:70-112`)**: Every already-recognized track re-ran alignment, Laplacian sharpness, and ArcFace on every detection cycle; low-quality faces were aligned/Laplacian-checked before checking cheap `score`/`size`/`frontalness` bounds.
7. **Unbounded Gallery Memory Bug (`vcount/recognition.py:37`)**: `lst = lst[:1] + lst[2:]` rebound a local variable instead of mutating `self.embs[face_id]`, causing unbounded embedding growth over long runs.
8. **Crash-Recovery DB/Crop Ordering Bug (`vcount/store.py:84-114`)**: `add_event` committed `visitors.db` before `flush()` wrote JPEG crops, causing `eval.py --kill-after` to fail.

---

## 3. Optimizations & Innovations Implemented

| # | Optimization / Innovation | Files Modified | Measured Impact |
| --- | --- | --- | --- |
| 1 | Persistent ORT sessions + physical-core thread tuning (`PAR-2 intra=8` det, `SEQ intra=8` rec, `ORT_ENABLE_ALL`) | `vcount/models.py`, `vcount/detector.py` | Detector inference `263.7 ms → 42.4 ms`; Recognizer `33.9 ms → 7.3 ms` |
| 2 | Resized-only `blobFromImage` + resized-buffer mirror fallback + preallocated `_blob`/`_dfl_arange` | `vcount/detector.py` | Eliminates 12–25 MB full-frame flips and duplicate 4K `INTER_AREA` resizes |
| 3 | Bounded `PREFETCH_FRAMES=4` (`1` for `LiveSource`) | `vcount/pipeline.py` | Peak RAM `-55%`; p50 latency `-96%` to `-99%` |
| 4 | Quality pre-filtering before `align_face`/`Laplacian` | `vcount/pipeline.py` | Eliminated >55% of `align_face` calls on `video_sample1.mp4` |
| 5 | **Adaptive Detection Scheduling (`AdaptiveScheduler` + `MotionProbe`)** | `vcount/scheduler.py`, `vcount/pipeline.py` | Skips mirror on static empty scenes; stretches idle skip to `6`, waking immediately on pure-NumPy 2x2-averaged motion |
| 6 | **Velocity-Assisted IoU Tracker + Overlap Check** | `vcount/tracker.py` | Prevents premature track drops (`face_id=3` in `video_sample1.mp4`) and protects crossing tracks |
| 7 | **Track-Aware Recognition Caching + Gallery Bug Fix** | `vcount/pipeline.py`, `vcount/recognition.py` | Cuts ArcFace calls by `79%–86%` (`179` cached skips on `183903`) with crossover & periodic invalidation; fixes unbounded `self.embs` leak |
| 8 | Atomic JPEG crop write before DB commit + bounded async PNG writer (`IMWRITE_PNG_COMPRESSION=1`) | `vcount/store.py` | Fixes `--kill-after` crash test (`FAIL → PASS`) and removes 500 ms/event main-thread stall |
| 9 | **Lightweight CPU Performance Intelligence & Execution Profiles** | `vcount/perf.py`, `config.json`, `run.py` | Reports per-stage counters/timings in `metrics.json` and exposes validated `accuracy` / `balanced` / `performance` presets |

---

## 4. Negative Experiment Worth Highlighting
We empirically tested lowering `det_input_size` from `640` to `512` and `480` using the dynamic spatial axes of `yolov8n-face.onnx`:
- On `video_sample1.mp4`, `512` increased FPS (`23.23 fps`) and kept `6` visitors, though entry/exit timestamps shifted (`4/12` matched within `0.25 s`).
- On `record_20250620_190324.mp4`, **`512` produced a duplicate visitor ID (`4` visitors instead of `3`)** because 36–40 px faces dropped below detection confidence mid-track.
- **Decision**: Kept `det_input_size = 640` across all default profiles (`accuracy`, `balanced`, `performance`) rather than trading visitor-counting accuracy for benchmark FPS.

We also discovered during stage profiling that calling `cv2.blur()` inside `MotionProbe` on every frame triggered OpenCV's 8-thread pool and caused a **26 ms cross-runtime threadpool contention penalty** on the subsequent ONNX Runtime call (`10.95 fps` vs `21.98 fps`). Replacing `cv2.blur` with pure-NumPy strided 2×2 box averaging and bypassing `MotionProbe` whenever tracks are active restored full throughput.

---

## 5. Files Modified & Created
- **Modified**: `visitor-counter/config.json`, `visitor-counter/run.py`, `visitor-counter/README.md`, `visitor-counter/vcount/models.py`, `visitor-counter/vcount/detector.py`, `visitor-counter/vcount/recognition.py`, `visitor-counter/vcount/tracker.py`, `visitor-counter/vcount/pipeline.py`, `visitor-counter/vcount/store.py`
- **Added**: `visitor-counter/vcount/scheduler.py`, `visitor-counter/vcount/perf.py`, `visitor-counter/tests/test_visitor_counter.py`, `visitor-counter/ui/*`, `visitor-counter/results/*`, `visitor-counter/sample_output/*`, `visitor-counter/RESULTS.md`, `visitor-counter/FINAL_VALIDATION_REPORT.md`, `visitor-counter/UI_README.md`, `visitor-counter/OPTIMIZATION_REPORT.md`
- **Unmodified**: `visitor-counter/eval.py`, `visitor-counter/vcount/align.py`, `visitor-counter/vcount/visits.py`, `visitor-counter/vcount/source.py`, `visitor-counter/scripts/download_models.py`, `visitor-counter/requirements.txt`

---

## 6. Limitations & Future Improvements
1. **4K Decode Ceiling**: On `video_sample1.mp4` (3840×2160), raw `cv2.VideoCapture` H.264 decoding alone runs at `46.8 fps`, bounding end-to-end throughput below 30 fps when faces appear on every frame. Hardware decode (where available) or optional ROI/half-res decoding could push 4K streams above 30 fps.
2. **Real RTSP Hardware**: Live camera hardware and a standalone RTSP server (`ffmpeg`/`mediamtx`) were not present in this environment. `LiveSource` reconnection, monotonic PTS stitching, single-frame bounded buffering, and clean shutdown were verified via deterministic mock-capture regression tests in `tests/test_visitor_counter.py`; live camera validation remains unperformed.
3. **INT8 Quantization**: Quantizing `yolov8n-face.onnx` / `w600k_mbf.onnx` to INT8 (with calibration on representative face crops) could reduce YOLO latency further from ~42 ms to ~18–25 ms on x86 AVX2/VNNI CPUs, subject to recall verification on 32 px faces.

