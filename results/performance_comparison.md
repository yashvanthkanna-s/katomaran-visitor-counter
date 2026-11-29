# Performance Comparison: Original vs. Optimized Visitor Counter

All measurements were collected using the unmodified [eval.py](../eval.py) scorecard on the same laptop CPU (`AMD Ryzen 7 7735HS with Radeon Graphics`, 8 physical cores / 16 logical cores, 15.31 GB RAM, `CPUExecutionProvider`, Python 3.14.3, ONNX Runtime 1.31.1).

## 1. Baseline vs. Final Optimized (`balanced` default profile)

### `record_20250620_190324.mp4` (2688×1520, 1502 frames, 25.03 fps, 60.0 s)

| Metric | Original | Optimized | Delta / Improvement |
| --- | --- | --- | --- |
| Evaluation status (`eval.py`) | PASS (6 events, 3 visitors) | PASS (6 events, 3 visitors) | Preserved (`3` unique visitors) |
| End-to-end processing time | `309.62 s` | `71.08 s` | **-77.0%** (`-238.54 s`) |
| Average FPS | `4.88 fps` (`0.19x` RT) | `21.72 fps` (`0.87x` RT) | **+345.1%** (`4.45x` speedup) |
| Latency p50 / p95 / max | `11137.2 / 16314.2 / 21365.4 ms` | `233.6 / 509.4 / 951.9 ms` | **-97.9% p50 latency** |
| CPU utilization | `1550.2 CPU-s` (`5.01` avg cores) | `589.2 CPU-s` (`8.29` avg cores) | **-62.0% CPU-seconds** |
| Peak RAM (RSS) | `956 MB` | `432 MB` | **-54.8% memory reduction** |
| Unique visitor count | `3` | `3` | Exact match |
| Inference efficiency | Per-call session reload + double empty YOLO | `711` YOLO (`131` mirror), `11` ArcFace (`59` cached, `220` prefiltered) | Zero missed visitors |

### `record_20250620_183903.mp4` (2688×1520, 1502 frames, 25.03 fps, 60.0 s)

| Metric | Original | Optimized | Delta / Improvement |
| --- | --- | --- | --- |
| Evaluation status (`eval.py`) | PASS (12 events, 6 visitors) | PASS (12 events, 6 visitors) | Preserved (`6` unique visitors) |
| End-to-end processing time | `305.84 s` | `63.49 s` | **-79.2%** (`-242.35 s`) |
| Average FPS | `4.94 fps` (`0.20x` RT) | `24.37 fps` (`0.97x` RT) | **+393.3%** (`4.93x` speedup) |
| Latency p50 / p95 / max | `11175.1 / 13004.1 / 13902.4 ms` | `207.5 / 410.4 / 788.2 ms` | **-98.1% p50 latency** |
| CPU utilization | `1676.2 CPU-s` (`5.48` avg cores) | `584.1 CPU-s` (`9.20` avg cores) | **-65.2% CPU-seconds** |
| Peak RAM (RSS) | `958 MB` | `432 MB` | **-54.9% memory reduction** |
| Unique visitor count | `6` | `6` | Exact match |
| Recognition cache efficiency | Re-embedded every frame | `30` ArcFace calls, `179` cached skips (`85.6%` avoided) | Zero false merges |

### `video_sample1.mp4` (3840×2160 4K, 240 frames, 29.97 fps, 8.0 s)

| Metric | Original | Optimized (`balanced` final) | Delta / Improvement |
| --- | --- | --- | --- |
| Evaluation status (`eval.py`) | PASS (12 events, 6 visitors) | PASS (12 events, 6 visitors) | Preserved (`6` unique visitors) |
| End-to-end processing time | `42.90 s` | `21.71 s` | **-49.4%** (`-21.19 s`) |
| Average FPS | `5.87 fps` (`0.20x` RT) | `12.19 fps` (`0.41x` RT) | **+107.7%** (`2.08x` speedup) |
| Latency p50 / p95 / max | `7675.6 / 9967.4 / 10285.5 ms` | `340.0 / 549.9 / 744.8 ms` | **-95.6% p50 latency** |
| CPU utilization | `198.5 CPU-s` (`4.63` avg cores) | `183.3 CPU-s` (`8.45` avg cores) | **-7.7% CPU-seconds** |
| Peak RAM (RSS) | `1816 MB` | `815 MB` | **-55.1% memory reduction** |
| Crash recovery (`--kill-after`) | **FAIL** (1 missing crop after DB commit) | **PASS** (`14` events, `6` visitors, `14.88 fps`) | Pre-existing crash bug fixed |

## 2. Execution Profiles Comparison (`record_20250620_190324.mp4`)

| Profile | FPS | x Real-Time | Wall Time (s) | Latency p50 (ms) | Peak RAM (MB) | Visitors (Events) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `accuracy` | 18.01 | 0.72x | 85.98 | 305.1 | 435 | 3 (6) |
| `balanced` | 21.72 | 0.87x | 71.08 | 233.6 | 432 | 3 (6) |
| `performance` | **47.75** | **1.91x** | **33.01** | **65.9** | 432 | 3 (6) |

## 3. Additional Post-Fix Dataset Videos (`balanced` Profile)

| Video | Resolution | Frames | FPS | x Real-Time | Latency p50 (ms) | Peak RAM (MB) | Visitors (Events) | `eval.py` Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `record_20250620_190928.mp4` | 2688×1520 | 1502 | 31.99 | 1.28x | 183.9 | 431 | 1 (2) | PASS |
| `record_20250620_184807.mp4` | 2688×1520 | 1502 | 19.98 | 0.80x | 257.1 | 432 | 8 (16) | PASS |
| `record_20250620_191230.mp4` | 2688×1520 | 1502 | 19.14 | 0.76x | 202.4 | 431 | 4 (8) | PASS |
| `record_20250620_184605.mp4` | 2688×1520 | 1502 | 43.11 | 1.72x | 66.4 | 408 | 0 (0) | Confirmed 0 faces (`accuracy` also 0) |
