# Benchmark & Evaluation Results (`RESULTS.md`)

All metrics below were measured directly using the unmodified official evaluator (`eval.py`) on the same laptop CPU environment before (`master`) and after (`optimize`) optimization.

## 1. Test Hardware & Software Environment
- **CPU**: `AMD Ryzen 7 7735HS with Radeon Graphics` (8 physical cores / 16 logical cores)
- **GPU**: None used (CPU-only execution; CUDA disabled/absent)
- **RAM**: `15.31 GB`
- **OS / Python**: Windows, Python `3.14.3`
- **Runtime**: ONNX Runtime `1.31.1` (`CPUExecutionProvider`), OpenCV `4.14.0.94`, NumPy `2.3.5`

---

## 2. Original vs. Final Optimized Scorecard (`balanced` Default Profile)

### `record_20250620_190324.mp4` (2688×1520, 1502 frames, 25.03 fps, 60.0 s)

| Metric | Original (`master`) | Final Optimized (`optimize`) | Improvement |
| --- | ---: | ---: | ---: |
| `eval.py` Output Check | **PASS** (`6` events, `3` visitors) | **PASS** (`6` events, `3` visitors) | Exact visitor match |
| Average FPS | `4.88 fps` (`0.19x` RT) | **`21.72 fps`** (`0.87x` RT) | **+345.1%** (`4.45x` speedup) |
| End-to-End Wall Time | `309.62 s` | **`71.08 s`** | **-77.0%** (`-238.54 s`) |
| Latency p50 / p95 / max | `11137.2 / 16314.2 / 21365.4 ms` | **`233.6 / 509.4 / 951.9 ms`** | **-97.9% p50 latency** |
| CPU-seconds (Avg Cores) | `1550.2 s` (`5.01` cores) | **`589.2 s`** (`8.29` cores) | **-62.0% CPU-seconds** |
| Peak RAM (RSS) | `956 MB` | **`432 MB`** | **-54.8% peak RAM** |
| Inference Calls (PI) | Per-call session reload + double empty YOLO | `711` YOLO (`131` mirror), `11` ArcFace (`59` cached, `220` prefiltered) | `84.3%` ArcFace calls cached |

### `record_20250620_183903.mp4` (2688×1520, 1502 frames, 25.03 fps, 60.0 s)

| Metric | Original (`master`) | Final Optimized (`optimize`) | Improvement |
| --- | ---: | ---: | ---: |
| `eval.py` Output Check | **PASS** (`12` events, `6` visitors) | **PASS** (`12` events, `6` visitors) | Exact visitor match |
| Average FPS | `4.94 fps` (`0.20x` RT) | **`24.37 fps`** (`0.97x` RT) | **+393.3%** (`4.93x` speedup) |
| End-to-End Wall Time | `305.84 s` | **`63.49 s`** | **-79.2%** (`-242.35 s`) |
| Latency p50 / p95 / max | `11175.1 / 13004.1 / 13902.4 ms` | **`207.5 / 410.4 / 788.2 ms`** | **-98.1% p50 latency** |
| CPU-seconds (Avg Cores) | `1676.2 s` (`5.48` cores) | **`584.1 s`** (`9.20` cores) | **-65.2% CPU-seconds** |
| Peak RAM (RSS) | `958 MB` | **`432 MB`** | **-54.9% peak RAM** |
| Inference Calls (PI) | Re-embedded every frame | `845` YOLO (`179` mirror), `30` ArcFace (`179` cached, `268` prefiltered) | `85.6%` ArcFace calls cached |

### `video_sample1.mp4` (3840×2160 4K, 240 frames, 29.97 fps, 8.0 s)

| Metric | Original (`master`) | Final Optimized (`optimize`) | Improvement |
| --- | ---: | ---: | ---: |
| `eval.py` Output Check | **PASS** (`12` events, `6` visitors) | **PASS** (`12` events, `6` visitors) | Exact visitor match |
| Average FPS | `5.87 fps` (`0.20x` RT) | **`12.19 fps`** (`0.41x` RT; up to `21.98 fps` warm) | **+107.7%** (`2.08x` speedup) |
| End-to-End Wall Time | `42.90 s` | **`21.71 s`** | **-49.4%** (`-21.19 s`) |
| Latency p50 / p95 / max | `7675.6 / 9967.4 / 10285.5 ms` | **`340.0 / 549.9 / 744.8 ms`** | **-95.6% p50 latency** |
| CPU-seconds (Avg Cores) | `198.5 s` (`4.63` cores) | **`183.3 s`** (`8.45` cores) | **-7.7% CPU-seconds** |
| Peak RAM (RSS) | `1816 MB` | **`815 MB`** | **-55.1% peak RAM** |
| Crash Recovery (`--kill-after`) | **FAIL** (missing crop after DB commit) | **PASS** (`14` events, `6` visitors, `14.88 fps`) | Fixed |

---

## 3. Execution Profile Comparison (`record_20250620_190324.mp4`)

| Profile | FPS | Real-Time | Wall Time (s) | Latency p50 (ms) | Peak RAM (MB) | Visitors (Events) | `eval.py` Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `accuracy` (fixed `skip=2`, `mirror=always`) | `18.01` | `0.72x` | `85.98` | `305.1` | `435` | `3 (6)` | **PASS** |
| `balanced` *(default, safe 2-frame motion)* | `21.72` | `0.87x` | `71.08` | `233.6` | `432` | `3 (6)` | **PASS** |
| `performance` (`empty_motion_skip=6`, `idle=10`) | **`47.75`** | **`1.91x`** | **`33.01`** | **`65.9`** | `432` | `3 (6)` | **PASS** |

> **Accuracy-First Engineering Trade-Off Note**: An earlier `balanced` configuration with `adaptive_empty_motion_skip=4` achieved `39.78 fps` on `190324` and `30.05 fps` on `183903`, but full 23-video validation revealed it skipped over a 2-frame face appearance (`t=22.05–22.09 s`) in `record_20250620_190928.mp4`. Setting `adaptive_empty_motion_skip=2` in `balanced` restored `100%` detection of `190928` (`1` visitor, `PASS`), while `performance` retains higher throughput (`47.75 fps`) when aggressive empty-motion backoff is desired.

---

## 4. Complete 23-Video Dataset Evaluation (`eval.py`)

All 23 videos in `data/` were evaluated via `eval.py` (`results/dataset_23_results.json`):
- **22 / 23 videos**: **PASS** (`eval.py` exit code `0`, every entry paired with an exit, every crop/DB row/JSONL/log line verified).
- **1 / 23 video (`record_20250620_184605.mp4`)**: **0 visitors / 0 events** (`eval.py` exit code `1` because `eval.py` flags 0-event runs as `no events in events.jsonl`). Verified independently with the non-adaptive `accuracy` profile (`0` visitors as well: all detections are ~33 px background faces below `registration_min_quality=0.5`).
- `record_20250620_190928.mp4` was re-evaluated after the `adaptive_empty_motion_skip=2` fix (`31.99 fps`, `1` visitor, `2` events, **PASS**). The remaining 21 videos were evaluated in the 23-video sweep (`24.52–46.33 fps` across 4MP clips, `13.91 fps` on 4K `video_sample1.mp4`), with `video_sample1`, `190324`, `183903`, `184807`, `190928`, `191230`, and `184605` all re-verified after the final `config.json` update.

