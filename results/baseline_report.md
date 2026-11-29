# Baseline Benchmark & Audit Report (Unmodified Implementation)

## 1. Test Environment & Hardware
- **CPU**: `AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD` (8 physical cores / 16 logical cores)
- **RAM**: 15.31 GB
- **OS / Runtime**: Windows, Python 3.14.3, ONNX Runtime 1.31.1 (`CPUExecutionProvider`), OpenCV 4.14.0.94
- **Baseline Config**: `config.json` (`detection_frame_skip=2`, `det_input_size=640`, `det_conf=0.5`, `min_face_px=32`, `num_threads=0`)

## 2. Baseline `eval.py` Scorecard Summary

| Video | Resolution | Frames | Duration | FPS | Real-Time | Wall Time (s) | Latency p50 / p95 / max (ms) | CPU-s (Avg Cores) | Peak RAM (MB) | Visitors (Events) | Output Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `video_sample1.mp4` | 3840x2160 | 240 | 8.0 s | 5.87 | 0.20x | 42.90 | 7675.6 / 9967.4 / 10285.5 | 198.5 (4.63) | 1816 | 6 (12) | PASS |
| `record_20250620_190324.mp4` | 2688x1520 | 1502 | 60.0 s | 4.88 | 0.19x | 309.62 | 11137.2 / 16314.2 / 21365.4 | 1550.2 (5.01) | 956 | 3 (6) | PASS |
| `record_20250620_183903.mp4` | 2688x1520 | 1502 | 60.0 s | 4.94 | 0.20x | 305.84 | 11175.1 / 13004.1 / 13902.4 | 1676.2 (5.48) | 958 | 6 (12) | PASS |

### Crash-Recovery Baseline (`eval.py --kill-after 10` on `video_sample1.mp4`)
- **Result**: **FAIL** (`after the kill, 1 events point at a crop that is missing or incomplete, e.g. ['logs/entries/2026-11-29/3_entry_2.80.jpg']`).
- **Root Cause**: `Store.add_event` commits `visitors.db` before `Store.flush()` writes `pending_crops` to disk.

## 3. Stage-by-Stage Profiling (`video_sample1.mp4`)
- **Pipeline Wall Time**: `38.895 s` (240 frames, 6.19 fps)
- **`detector.detect`**: `31.649 s` (**81.4%**), 120 calls, **263.74 ms/call**
- **`store.save_frame`**: `4.477 s` (**11.5%**), 9 calls, **497.45 ms/call**
- **`align_face` + `face_quality`**: `1.040 s` (**2.7%**), 1527 calls each
- **`embedder.embed`**: `0.398 s` (**1.0%**), 15 calls, **26.54 ms/call**
- **`tracker.update`**: `0.044 s` (**0.1%**), 120 calls

## 4. Confirmed Root Causes & Bottlenecks
1. **Per-frame ONNX Session Recreation (`vcount/detector.py:51`)**: `Detector.detect()` calls `ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])` on every single detection call, discarding the model session and ignoring `num_threads`.
2. **Thread Oversubscription (`vcount/models.py:17-22`)**: `_session()` uses `ORT_PARALLEL` with both `intra_op_num_threads` and `inter_op_num_threads` set to `os.cpu_count()` (16), and `Detector` ignores `_session` entirely.
3. **Double Full-Frame YOLO on Empty Frames (`vcount/pipeline.py:58-61`)**: Whenever `detector.detect(frame)` returns 0 faces, `pipeline.py` flips the full 4K/4MP frame and runs a second full YOLO inference on every empty detection cycle (`record_20250620_190324.mp4` last-tenth FPS dropped `-29%`, `5.37 -> 3.81 fps`).
4. **Excessive Frame Prefetch Buffer (`vcount/pipeline.py:120`)**: `PREFETCH_FRAMES = 48` buffers ~1.2 GB of 4K BGR frames in RAM (`1816 MB` peak RSS) and inflates per-frame read-to-finished latency to **7.6–11.1 seconds**.
5. **Synchronous 4K/4MP PNG Frame Encoding (`vcount/store.py:123-126`)**: `save_frame` writes full-resolution lossless PNG synchronously on the pipeline thread (`~497 ms` per event).
6. **Redundant ArcFace & Alignment Calls (`vcount/pipeline.py:70-112`)**:
   - `align_face()` and `cv2.Laplacian()` run on all faces before checking cheap pre-filters (`det.score`, `det.size`, `frontalness`).
   - Already-identified tracks re-run ArcFace on every detection cycle (`18` consecutive calls for one track in `190324`).
7. **Unbounded Embedding Growth Bug (`vcount/recognition.py:37`)**: `lst = lst[:1] + lst[2:]` rebinds a local variable instead of mutating `self.embs[face_id]`, causing unbounded gallery growth on long runs.
8. **Crash-Recovery Ordering Bug (`vcount/store.py:84-114`)**: `add_event` commits `visitors.db` before `flush()` saves crop images.

