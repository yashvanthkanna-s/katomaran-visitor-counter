# Performance Comparison: Original vs. Optimized Visitor Counter

All measurements were collected using the unmodified [eval.py](../eval.py) scorecard on the same laptop CPU (`AMD64 Family 25 Model 68 Stepping 1`, 8 physical cores / 16 logical cores, 15.31 GB RAM, `CPUExecutionProvider`, Python 3.14.3, ONNX Runtime 1.31.1).

## 1. Headline Baseline vs. Optimized (`balanced` default profile)

### `record_20250620_190324.mp4` (2688×1520, 1502 frames, 25.03 fps, 60.0 s)

| Metric | Original | Optimized | Delta / Improvement |
| --- | --- | --- | --- |
| Evaluation status (`eval.py`) | PASS (6 events, 3 visitors) | PASS (6 events, 3 visitors) | Preserved (`3` unique visitors) |
| End-to-end processing time | `309.62 s` | `39.79 s` | **87.1% faster** (`-269.83 s`) |
| Average FPS | `4.88 fps` (`0.19x` real time) | `39.78 fps` (`1.59x` real time) | **+715.2%** (`8.15x` speedup) |
| Latency p50 / p95 / max | `11137.2 / 16314.2 / 21365.4 ms` | `109.6 / 279.1 / 365.4 ms` | **99.0% lower p50** |
| CPU utilization | `1550.2 CPU-s` (`5.01` avg cores) | `386.5 CPU-s` (`9.72` avg cores) | **-75.1% CPU-seconds** |
| Peak RAM (RSS) | `956 MB` | `432 MB` | **54.8% memory reduction** |
| Unique visitor count | `3` | `3` | Exact match |
| Detection & recognition reliability | `~1300` YOLO / `~89` ArcFace (est. from log) | `556` YOLO (`98` mirror), `11` ArcFace (`59` cached, `220` prefiltered) | Zero missed visitors; earlier entry lock |
| Logging & crop integrity | PASS (normal run) | PASS | `6/6` crops, DB rows, JSONL, log lines |

### `record_20250620_183903.mp4` (2688×1520, 1502 frames, 25.03 fps, 60.0 s)

| Metric | Original | Optimized | Delta / Improvement |
| --- | --- | --- | --- |
| Evaluation status (`eval.py`) | PASS (12 events, 6 visitors) | PASS (12 events, 6 visitors) | Preserved (`6` unique visitors) |
| End-to-end processing time | `305.84 s` | `51.79 s` | **83.1% faster** (`-254.05 s`) |
| Average FPS | `4.94 fps` (`0.20x` real time) | `30.05 fps` (`1.20x` real time) | **+508.3%** (`6.08x` speedup) |
| Latency p50 / p95 / max | `11175.1 / 13004.1 / 13902.4 ms` | `151.3 / 325.6 / 1172.1 ms` | **98.6% lower p50** |
| CPU utilization | `1676.2 CPU-s` (`5.48` avg cores) | `480.3 CPU-s` (`9.28` avg cores) | **-71.3% CPU-seconds** |
| Peak RAM (RSS) | `958 MB` | `432 MB` | **54.9% memory reduction** |
| Unique visitor count | `6` | `6` | Exact match |
| Recognition cache efficiency | Every frame re-embedded | `30` ArcFace calls, `179` cached skips (`85.6%` avoided) | Zero false merges |

### `video_sample1.mp4` (3840×2160 4K, 240 frames, 29.97 fps, 8.0 s)

| Metric | Original | Optimized (`balanced` final) | Delta / Improvement |
| --- | --- | --- | --- |
| Evaluation status (`eval.py`) | PASS (12 events, 6 visitors) | PASS (12 events, 6 visitors) | Preserved (`6` unique visitors) |
| End-to-end processing time | `42.90 s` | `17.72 s` | **58.7% faster** |
| Average FPS | `5.87 fps` (`0.20x` real time) | `15.38 fps` (`0.51x` real time; `21.98 fps` warm run) | **+162.0%** (`2.62x` final; `3.74x` warm) |
| Latency p50 / p95 / max | `7675.6 / 9967.4 / 10285.5 ms` | `295.4 / 462.0 / 597.1 ms` | **96.2% lower p50** |
| CPU utilization | `198.5 CPU-s` (`4.63` avg cores) | `157.7 CPU-s` (`8.90` avg cores) | **-20.6% CPU-seconds** |
| Peak RAM (RSS) | `1816 MB` | `811 MB` | **55.3% memory reduction** |
| Crash recovery (`--kill-after`) | **FAIL** (1 missing crop after DB commit) | **PASS** (14 events, 6 visitors, 0 missing crops) | Pre-existing crash bug fixed |

## 2. Execution Profiles Comparison

| Video | Profile | FPS | x Real-Time | Wall Time (s) | Latency p50 (ms) | CPU-s | Peak RAM (MB) | Visitors (Events) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `record_20250620_190324.mp4` | `accuracy` | 18.01 | 0.72x | 83.40 | 305.1 | 757.0 | 435 | 3 (6) |
| `record_20250620_190324.mp4` | `balanced` | 34.59 | 1.38x | 43.42 | 130.0 | 414.7 | 429 | 3 (6) |
| `record_20250620_190324.mp4` | `performance` | **47.75** | **1.91x** | **31.46** | **65.9** | **328.5** | 432 | 3 (6) |
| `video_sample1.mp4` | `accuracy` | 15.99 | 0.53x | 15.01 | 301.0 | 157.3 | 812 | 6 (12) |
| `video_sample1.mp4` | `balanced` | **17.50** | **0.58x** | **13.71** | **221.7** | **143.8** | 817 | 6 (12) |
| `video_sample1.mp4` | `performance` | 15.62 | 0.52x | 15.36 | 254.6 | 148.6 | 814 | 6 (12) |

## 3. Additional Dataset Videos (Optimized `balanced` Profile)

| Video | Resolution | Frames | FPS | x Real-Time | Latency p50 (ms) | CPU-s | Peak RAM (MB) | Visitors (Events) | `eval.py` Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `record_20250620_184807.mp4` | 2688×1520 | 1502 | 28.52 | 1.14x | 178.7 | 554.3 | 434 | 8 (16) | PASS |
| `record_20250620_191230.mp4` | 2688×1520 | 1502 | 29.58 | 1.18x | 150.8 | 459.7 | 429 | 4 (8) | PASS |
| `record_20250620_184605.mp4` | 2688×1520 | 1502 | 34.88 | 1.39x | 82.7 | 386.8 | 403 | 0 (0) | Confirmed 0 faces (`accuracy` also 0) |

## 4. Formulas Used
- `Speed improvement (%) = ((Original Time - Optimized Time) / Original Time) * 100`
- `Memory reduction (%) = ((Original Memory - Optimized Memory) / Original Memory) * 100`
- `FPS improvement (%) = ((Optimized FPS - Original FPS) / Original FPS) * 100`

