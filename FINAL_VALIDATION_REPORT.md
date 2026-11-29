# Final Pre-Submission Validation Report

## 1. Environment & Hardware
- **CPU**: `AMD Ryzen 7 7735HS with Radeon Graphics` (8 physical cores / 16 logical cores)
- **GPU**: None used (`CPUExecutionProvider`, no CUDA dependency)
- **RAM**: `15.31 GB`
- **OS / Python**: Windows, Python `3.14.3`
- **Core Packages**: `numpy==2.3.5`, `onnx==1.23.2`, `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `psutil==7.2.2`, `pytest==9.1.1`
- **UI Package Stack**: `streamlit==1.65.0`, `pandas==3.0.5`, `pillow==12.3.0` (`ui/requirements-ui.txt`)

## 2. Original vs. Final Optimized Benchmark Table (`eval.py`)

| Video | Orig FPS | Opt FPS (`balanced`) | Speedup | Orig Time (s) | Opt Time (s) | Orig p50 (ms) | Opt p50 (ms) | Orig RAM (MB) | Opt RAM (MB) | Visitors (Orig → Opt) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `record_20250620_190324.mp4` | 4.88 | **21.72** (`47.75` perf) | **4.45x** (`9.78x` perf) | 309.62 | **71.08** (`33.01` perf) | 11137.2 | **233.6** | 956 | **432** (-54.8%) | `3 → 3` (PASS) |
| `record_20250620_183903.mp4` | 4.94 | **24.37** | **4.93x** | 305.84 | **63.49** | 11175.1 | **207.5** | 958 | **432** (-54.9%) | `6 → 6` (PASS) |
| `video_sample1.mp4` | 5.87 | **12.19** | **2.08x** | 42.90 | **21.71** | 7675.6 | **340.0** | 1816 | **815** (-55.1%) | `6 → 6` (PASS) |

## 3. Complete Dataset Coverage (23 / 23 Videos)
- All **23 / 23** videos in `data/` were evaluated using unmodified `eval.py` (`results/dataset_23_results.json`):
  - **22 / 23** passed `eval.py` (`output_check.passed == true`).
  - **1 / 23** (`record_20250620_184605.mp4`) registered `0` visitors (`no events in events.jsonl`), independently verified as `0` under the non-adaptive `accuracy` profile as well (all detections are ~33 px background faces below `registration_min_quality=0.5`).
  - Full-dataset testing uncovered a real 2-frame face-glance edge case on `record_20250620_190928.mp4` (`f=553–554`), which was resolved by setting `adaptive_empty_motion_skip=2` in `balanced` (restoring `1` visitor / `2` events, `PASS`).

## 4. Accuracy, Crops, Logs & Regression Verification
- **Visual Crop & Log Inspection**: Inspected entry/exit JPEG crops and `events.log` / `events.jsonl` / `visitors.db` for `record_20250620_190324.mp4` (`3` distinct visitors, `6` crops) and `video_sample1.mp4` (`6` distinct visitors, `12` crops); zero duplicate IDs and zero merged identities.
- **Automated Regression Suite (`pytest tests -v`)**: **10 / 10 passed** (`13.60 s`), covering gallery bounds, velocity tracking, overlap crossover cache invalidation, adaptive motion wake, crash recovery, config validation, simulated `LiveSource` RTSP reconnection/buffering, and sample video smoke testing.
- **Crash Recovery (`eval.py --kill-after 3`)**: Baseline **FAIL** (`1` missing crop) → Final Optimized **PASS** (`14` events, `6` visitors, `14.88 fps`).
- **Backward Compatibility**: Original 10-key `config.json` from `master` executed cleanly (`240 frames at 17.81 fps, 6 unique visitors`).
- **UI Validation (`NOIR / VISION`)**: Verified all 6 pages (`Overview`, `Live Monitor`, `Visitor Records`, `Performance Lab`, `System Logs`, `Settings`) render cleanly via headless Chrome CDP (`ALL 6 PAGES VERIFIED`).

## 5. Memory & Latency Improvements
- **Peak RAM**: Reduced by **54.8%–55.1%** across 4MP (`956 → 432 MB`) and 4K (`1816 → 815 MB`) via `PREFETCH_FRAMES=4` (`1` for `LiveSource`), preallocated detector buffers, and bounded gallery trimming (`del lst[1]`).
- **Median Latency (`p50`)**: Reduced by **95.6%–98.1%** (`11,137 ms → 233.6 ms` on `190324`, `7,676 ms → 340.0 ms` on `video_sample1`).

## 6. Known Limitations & Protected Files
- **Protected Unmodified Files (`0 diff` vs `master`)**: `eval.py`, `vcount/align.py`, `vcount/visits.py`, `vcount/source.py`, `scripts/download_models.py`, `requirements.txt`.
- **RTSP Testing Scope**: `LiveSource` reconnection, monotonic timestamp stitching, and single-slot bounded buffering were verified via mock capture tests in `pytest`; real RTSP camera / live RTSP server hardware testing was **not performed** (no camera or RTSP server in environment).
- **4K Decode Ceiling**: Raw H.264 CPU decoding on `video_sample1.mp4` (3840×2160) caps out at `46.8 fps`, keeping end-to-end dense 4K throughput below 30 fps.

## 7. Exact Commands to Reproduce
```powershell
.\.venv\Scripts\python.exe eval.py --source data\record_20250620_190324.mp4 --config config.json --out out\eval_190324 --baseline results\baseline_190324.json
.\.venv\Scripts\python.exe eval.py --source data\video_sample1.mp4 --config config.json --out out\eval_kill --kill-after 3
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe run.py --source data\record_20250620_190324.mp4 --config config.json --out out\demo
streamlit run ui/app.py
```

