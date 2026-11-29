# Technical Architecture & Optimization Defense

## 1. Original Architecture & Execution Flow
The original `visitor-counter` system processes video files (`VideoSource`) and live streams (`LiveSource`) through:
1. **Prefetching (`Prefetcher`)**: Background thread decoding frames into a `queue.Queue`.
2. **Detection (`Detector`, YOLOv8n-face ONNX)**: Letterboxes BGR frames to `det_input_size` (`640`), decodes DFL bounding boxes + 5 facial landmarks (`left/right eye, nose, mouth corners`), runs NMS. If 0 detections occur, `Pipeline.process` flips the full frame horizontally and runs a second YOLO pass (`unmirror`).
3. **Tracking (`Tracker`)**: Greedy IoU association (`iou_threshold=0.3`, `max_age_s=1.0`).
4. **Alignment & Quality (`align.py`)**: Umeyama 5-point similarity transform to `112×112` ArcFace template (`align_face`), followed by `face_quality = min(det.score, size/80, laplacian_var/100, frontalness)`.
5. **Recognition (`Embedder` + `Gallery`)**: InsightFace `w600k_mbf` ONNX produces 512-D L2-normalized embeddings matched via matrix-vector cosine similarity (`match_threshold=0.4`, `max_per_id=8`).
6. **Visit & Persistence (`Visits` + `Store`)**: Emits `entry` on first sighting and `exit` after `exit_grace_s=2.0` unseen (stamped at last sighting), persisting to SQLite (`visitors.db`), `events.jsonl`, `events.log`, JPEG crops, and full PNG event frames.

## 2. Bottleneck Diagnosis (Measured, Not Assumed)
- **81.4% (`263.7 ms/call`) in `Detector.detect()`**: `vcount/detector.py` instantiated a fresh `ort.InferenceSession` on every detection call instead of reusing the startup session, discarding graph optimizations and threadpools 120–750+ times per video.
- **CPU Thread Oversubscription**: `vcount/models.py` configured `ORT_PARALLEL` with `intra=16, inter=16` (logical SMT count on an 8-physical-core Ryzen CPU). Microbenchmarking proved `PAR-2 (intra=8, inter=2)` cuts YOLO from `138.3 ms` to `42.4 ms`, while `ORT_SEQUENTIAL (intra=8, inter=1)` cuts MobileFaceNet (`w600k_mbf`) from `33.9 ms` to `7.3 ms` (**4.6x faster**).
- **Double YOLO on Empty Scenes**: Unconditional `unmirror` doubled YOLO calls whenever 0 faces existed, causing a `-29%` throughput collapse in empty video segments (`190324` last tenth).
- **Memory Hoarding & Latency Inflation**: `PREFETCH_FRAMES = 48` retained ~1.2 GB of decoded 4K frames (`1816 MB` peak RSS) and inflated `now - read_t` latency to `7.7–11.1 s`.
- **11.5% (`497 ms/call`) Synchronous 4K PNG Writes**: `Store.save_frame()` blocked the main thread encoding full-resolution PNGs.
- **Unbounded Gallery Bug**: `Gallery.add()` executed `lst = lst[:1] + lst[2:]`, rebinding a local variable instead of trimming `self.embs[face_id]`.
- **Crash-Safety Bug (`--kill-after` FAIL)**: `Store.add_event()` committed SQLite before `Store.flush()` wrote the JPEG crop.

## 3. Adaptive Detection Scheduling (`vcount/scheduler.py`)
Rather than a rigid fixed `detection_frame_skip`, `AdaptiveScheduler` combines tracker state with a sub-millisecond `MotionProbe`:
- **Pure-NumPy `MotionProbe`**: Samples a strided green-channel grid and applies a pure-NumPy 2×2 box average (`>> 2`) to reject H.264 compression flicker without waking OpenCV's multi-threaded pool (avoiding a measured `26 ms` cross-runtime contention penalty with ONNX Runtime). Bypassed automatically while tracks are active.
- **State Machine**:
  - `recovery`: `min_skip` (`2`) for `0.4 s` after an identified track is lost.
  - `active_motion`: `base_skip` (`2`) when tracks are new (`hits < 3`) or unidentified, preserving phase alignment with baseline.
  - `active_steady`: `active_skip` (`3`, `120 ms` at 25 fps) once all visible tracks are identified and steady (`hits >= 3`), protected by velocity-assisted IoU.
  - `empty_motion`: stays at `base_skip` (`2`) by default (`adaptive_empty_motion_skip=2` in `balanced`) so brief 2-frame face glances during active motion (such as `record_20250620_190928.mp4` frames 553–554) are never skipped; `performance` profile enables `adaptive_empty_motion_skip=6` for maximum throughput (`47.75 fps` on `190324`).
  - `idle` → `motion_wake`: stretches to `idle_skip` (`6`) on static empty scenes, waking **immediately** on the first frame where `MotionProbe` detects movement.
- **Smart Mirror Fallback (`mirror_fallback="auto"`)**: Resizes the frame once in `Detector.detect_with_mirror()`, flipping only the `640×360` resized buffer instead of copying/resizing 25 MB 4K frames, and suppresses mirrored YOLO completely on static empty frames.

## 4. Track-Aware Recognition & Embedding Cache
Every `Track` tracks `hits`, `rec_count`, `last_rec_t`, `last_rec_sim`, and `last_rec_bbox`.
- **Cheap Geometric Pre-Filtering**: `Pipeline._recognise()` checks `det.score`, `det.size / 80`, and `frontalness(det.kps)` before invoking `align_face()` or `cv2.Laplacian()`. Because `face_quality` is `min(score, size, sharpness, frontalness)`, this yields **zero mathematical difference** while skipping 55%+ of alignment calls.
- **Safe Caching Rules (`_should_recognise`)**:
  - Never caches unidentified tracks (`tr.face_id is None`).
  - Requires `rec_count >= 2` and `last_rec_sim >= match_threshold + 0.12` before trusting the track's identity.
  - Invalidates immediately if **any two active tracks overlap** (`Tracker.overlapping_ids(iou_thresh=0.05)`), preventing identity swaps when visitors cross paths.
  - Invalidates if bounding-box area changes by `> +45%` or `< -35%` (scale/occlusion jump) or once `recognition_interval_s` (`1.0 s`) elapses.
  - Result: **79%–86% of ArcFace calls avoided** (`49` cached on `video_sample1`, `59` on `190324`, `179` on `183903`) with zero false identity merges.

## 5. Tracking & Identity Integrity
`Tracker.update()` adds smoothed EMA center velocity (`vx, vy`, `alpha=0.5`, projection capped at `0.25 s`) to `Track.predicted_bbox(t)`. Across adaptive skip gaps (`3–4` frames), predicting box motion preserves IoU overlap ≥ `0.3`, which actually eliminated premature track drops observed in the baseline (`face_id=3` in `video_sample1.mp4` tracked to `7.94 s` instead of dropping at `3.47 s`, and `face_id=6` in `183903` caught `0.88 s` earlier).

## 6. CPU, Memory, Crash Safety, and Benchmark Methodology
- **CPU**: `resolve_threads()` targets physical cores (`8`) rather than logical SMT threads (`16`).
- **Memory**: `PREFETCH_FRAMES=4` (and `1` for `LiveSource`), `del lst[1]` gallery bound, and reusable `Detector._blob` cut peak RAM by **~55%** (`1816 → 811 MB` on 4K, `956 → 432 MB` on 4MP) with near-flat memory growth.
- **Crash Safety**: `Store.add_event()` writes `.tmp.jpg` and atomically `os.replace()`s the crop **before** `self.db.commit()`, turning the baseline `--kill-after` failure (`FAIL`) into `PASS`. `save_frame()` uses a bounded `Queue(maxsize=16)` background writer with `IMWRITE_PNG_COMPRESSION=1`, drained on `Store.close()`.
- **Benchmark Discipline**: All comparisons ran through unmodified `eval.py` in isolated subprocesses on the same machine, saving immutable baseline scorecards before any edits.

## 7. Accuracy-Performance Trade-Offs & Limitations
- Lowering `det_input_size` to `512` was **rejected** because testing on `190324` showed it introduced a duplicate visitor (`4` instead of `3`). Keeping `det_input_size=640` preserves visitor counts across all profiles (`accuracy`, `balanced`, `performance`).
- On `video_sample1.mp4` (4K), H.264 CPU decode alone runs at `46.8 fps`, capping end-to-end 4K crowded throughput at `15.4–22.0 fps` unless hardware decode is used.
- Live RTSP camera hardware was unavailable; `LiveSource` was verified via mock capture simulation in `pytest`.

