# Technical Interview Q&A (32 Questions Grounded in Codebase)

### Architecture & Profiling
1. **Q: What was the single largest bottleneck in the original pipeline, and how did you prove it?**
   **A:** Recreating `ort.InferenceSession(self.model_path)` inside `Detector.detect()` on every detection cycle (`vcount/detector.py:51`). Profiling `video_sample1.mp4` showed `detector.detect` consumed `31.65 s` (**81.4%** of total runtime, `263.74 ms/call`). Reusing a single session created at startup cut detector inference to `~42 ms`.

2. **Q: Why did `vcount/models.py` suffer from CPU thread oversubscription?**
   **A:** `set_threads(0)` used `os.cpu_count()` (`16` logical SMT threads on an `8`-core Ryzen CPU) and set both `intra_op_num_threads=16` and `inter_op_num_threads=16` with `ORT_PARALLEL`. Microbenchmarking showed `16` threads took `138.3 ms` on YOLO and `33.9 ms` on ArcFace due to SMT/barrier contention, whereas `8` physical cores took `42.4 ms` (`PAR-2`) and `7.3 ms` (`SEQ`).

3. **Q: Why did you choose different ONNX Runtime execution modes for YOLO vs. ArcFace?**
   **A:** YOLOv8 has parallel detection head branches (`output0`, `389`, `397`), so `ORT_PARALLEL` with `intra=8, inter=2` measured fastest (`42.36 ms` vs `51.62 ms` `SEQ`). ArcFace `w600k_mbf` is a shallow sequential MobileFaceNet graph where `inter_op` parallelism adds pure synchronization overhead, so `ORT_SEQUENTIAL` (`intra=8, inter=1`) was **4.6x faster** (`7.32 ms` vs `33.90 ms`).

4. **Q: Why did `record_20250620_190324.mp4` degrade by `-29%` FPS in its last tenth in the baseline?**
   **A:** The final 10 seconds have no visible faces. In the original `pipeline.py`, `if not dets:` unconditionally flipped the full 4MP frame and ran a second YOLO pass (`unmirror`), doubling detector cost on every empty cycle.

5. **Q: Why did `video_sample1.mp4` consume `1,816 MB` RAM and `7.7 s` p50 latency in the baseline?**
   **A:** `PREFETCH_FRAMES = 48` decoded and queued 48 uncompressed 3840×2160 BGR frames (~24.9 MB each ≈ 1.2 GB) ahead of a slow detector. Because `eval.py` measures latency from `read_t` (in `Prefetcher`) to `process()` completion, 48 queued frames caused ~7.7–11.1 s latencies. Reducing `PREFETCH_FRAMES` to `4` (and `1` for `LiveSource`) cut RAM by 55% and p50 latency by 96%–99%.

6. **Q: What hidden bug did you find in `Store.save_frame()`, and how did you fix it?**
   **A:** `save_frame()` encoded full 4K/4MP lossless PNGs synchronously on the main loop (`497 ms/call`, 11.5% of baseline runtime). Moving it to a bounded `queue.Queue(maxsize=16)` background writer thread with `cv2.IMWRITE_PNG_COMPRESSION=1` (atomic `.tmp.png` + `os.replace`, drained on `Store.close()`) keeps exact PNG outputs with zero main-thread blocking.

### Bug Fixes & Correctness
7. **Q: Explain the memory leak bug in `vcount/recognition.py` and why it mattered.**
   **A:** `Gallery.add()` wrote `if len(lst) > self.max_per_id: lst = lst[:1] + lst[2:]`. Rebinding the local variable `lst` left `self.embs[face_id]` untouched, growing embeddings and `self._matrix` without bound on long runs. Replacing it with `del lst[1]` mutates the stored list in-place while preserving index `0` (registration embedding).

8. **Q: Why did the unmodified baseline fail `eval.py --kill-after`, and how did you fix it?**
   **A:** `Store.add_event()` committed the SQLite `events` row *before* `Store.flush()` wrote the JPEG crop. When `eval.py` killed the process immediately after `visitors.db` changed, `check_after_kill()` found a DB row pointing to a missing crop. Writing `.tmp.jpg` and calling `os.replace()` *before* `self.db.commit()` guarantees crash consistency (`FAIL → PASS`).

9. **Q: Why couldn't `os.replace()` use a `.tmp` extension for OpenCV crop writes?**
   **A:** OpenCV's `cv2.imwrite()` infers the image codec from the filename extension. Using `.tmp.jpg` (and `.tmp.png` for frames) ensures OpenCV encodes JPEG/PNG properly while remaining hidden until atomic `os.replace()`.

10. **Q: What happens if a crash cuts off `events.jsonl` mid-line?**
    **A:** `Store._reconcile_jsonl()` runs at startup, discards any incomplete trailing line lacking `\n` or valid JSON, compares remaining lines against committed `events` rows in `visitors.db`, and atomically rewrites/backfills missing lines before opening for append.

### Adaptive Detection & Motion Probing
11. **Q: Why did calling `cv2.blur()` in `MotionProbe` cut pipeline FPS in half (`21.98 → 10.95 fps`)?**
    **A:** Microbenchmarking proved `cv2.blur()` woke OpenCV's 8-thread worker pool right before ONNX Runtime's threadpool executed, adding a `26 ms` cross-runtime contention penalty per YOLO call (`42.0 ms → 68.0 ms`). Replacing `cv2.blur` with a pure-NumPy strided 2×2 average (`>> 2`) and skipping `MotionProbe` when tracks are active eliminated the penalty.

12. **Q: Why does `MotionProbe` use a 2×2 box average and `changed_cells >= 5` instead of global mean pixel difference?**
    **A:** A distant person entering a 4MP hallway affects <0.2% of pixels, barely shifting global mean luminance. Counting cells exceeding `pixel_delta=12` after 2×2 smoothing rejects single-pixel H.264 compression noise and corner timestamp HUD ticks while reliably firing on small entering silhouettes.

13. **Q: Why did `AdaptiveScheduler` initially degrade accuracy on `video_sample1.mp4` during Increment 2b?**
    **A:** Stretching `active_skip` and dropping `min_skip` to `1` early on shifted which even/odd frames were sampled (`t=5.24` vs `t=5.27`), missing a borderline `quality=0.50` frame for one face, and blurry background faces (`face_id=None`) trapped the scheduler in `recovery` (`skip=1`). Scoping `recovery` to identified track loss and keeping `base_skip=2` during active motion restored exact `6/6` visitor parity.

14. **Q: How does `AdaptiveScheduler` handle empty scenes where trees/shadows or backs-turned people move (`empty_motion`)?**
    **A:** In `record_cycle()`, `empty_motion` initially keeps `base_skip=2` to catch entering faces fast; if `>= 4` consecutive moving cycles produce 0 detections, it steps gently to `empty_motion_backoff` (`4`), cutting wasted YOLO passes by ~50% while checking 6+ times per second.

15. **Q: How does `Detector.detect_with_mirror()` optimize mirrored fallback detection?**
    **A:** Previously, `unmirror(detect(np.ascontiguousarray(frame[:, ::-1])))` copied a 12–25 MB frame and re-ran 4K `INTER_AREA` resize. `detect_with_mirror()` resizes the frame once and flips the tiny `640×360` resized buffer (`cv2.flip(resized, 1)`), saving the full-frame copy and `INTER_AREA` shrink.

### Recognition Caching & Quality Pre-Filtering
16. **Q: Why is skipping `align_face()` and `Laplacian()` before checking `score`, `size`, and `frontalness` mathematically lossless?**
    **A:** `face_quality(det, aligned)` is `min(det.score, det.size / 80, sharpness(aligned), frontalness(det.kps))`. If any of the three cheap geometric/detector terms is already `< registration_min_quality`, the minimum can never reach the threshold regardless of `sharpness(aligned)`.

17. **Q: What conditions force `Pipeline._should_recognise()` to invalidate the cache and run ArcFace?**
    **A:** (1) `tr.face_id is None`, (2) `tr.rec_count < 2`, (3) `last_rec_sim < threshold + rec_cache_margin`, (4) `tr.track_id in tracker.overlapping_ids()` (visitors crossing), (5) bbox area changes by `> +45%` or `< -35%`, or (6) `t - last_rec_t >= recognition_interval_s`.

18. **Q: Why require `rec_count >= 2` before caching a newly registered visitor?**
    **A:** A single registration frame (`quality >= 0.5`) can still be slightly angled. Running one follow-up ArcFace call verifies temporal consistency and adds a second viewpoint to `Gallery.embs[face_id]` (`max_per_id=8`), improving later re-identification.

19. **Q: How do you prevent identity swaps when two tracked faces cross paths?**
    **A:** `Tracker.overlapping_ids(iou_thresh=0.05)` checks pairwise IoU across active tracks; any overlapping track bypasses the recognition cache so `_recognise()` runs ArcFace and switches `tr.face_id` if `own < threshold` and `best_id != tr.face_id`.

20. **Q: Does `Gallery` still maintain accuracy if a visitor leaves and returns 30 seconds later?**
    **A:** Yes. `Gallery.embs[face_id]` retains index `0` (registration embedding) plus up to 7 diverse recent embeddings (`max_per_id=8`), and `Store` persists embeddings in `visitors.db` across restarts.

### Tracking & Resolution Trade-offs
21. **Q: Why did you add constant-velocity projection (`Track.predicted_bbox`) to the IoU tracker?**
    **A:** Across skipped frames (`3–4` frames = `120–160 ms`), a walking face can shift enough for static-box IoU to fall below `0.3`. Projecting `(vx, vy)` (EMA-smoothed, capped at `0.25 s`) kept `face_id=3` in `video_sample1.mp4` and `face_id=6` in `183903` continuously tracked instead of fragmenting.

22. **Q: Why did you reject `det_input_size=512` even though `yolov8n-face.onnx` supports dynamic spatial shapes?**
    **A:** Empirically testing `512` on `record_20250620_190324.mp4` produced `4` visitors instead of `3` (a duplicate visitor registration due to missed/fragmented small ~36–40 px faces). Keeping `640` preserves visitor-count accuracy.

23. **Q: Why does `Detector` keep `cv2.INTER_AREA` instead of `cv2.INTER_LINEAR` (`6.2 ms` vs `0.9 ms` on 4K)?**
    **A:** At 4x–6x downscaling (`3840 → 640`), `INTER_LINEAR` only samples a 2×2 neighborhood per output pixel, aliasing small `32–40 px` faces. `INTER_AREA` averages all contributing source pixels, preserving small-face recall.

24. **Q: Why did `Detector._run_resized()` copy only `resized` into `self._blob[0, :, :rh, :rw]`?**
    **A:** Converting `640×360` instead of a `640×640` padded canvas avoids normalizing and channel-swapping 44% dead letterbox padding pixels on every inference, while `self._blob` pre-fills padding (`114/255`) once per aspect ratio.

### RTSP, Profiles & Production Readiness
25. **Q: How does the system prevent memory exhaustion if an RTSP camera produces frames faster than the CPU processes them?**
    **A:** `LiveSource` decodes continuously in a background thread and overwrites a single `self._latest` slot (`depth=1`), dropping stale intermediate frames rather than buffering. Additionally, `run()` passes `depth=1` to `Prefetcher` whenever `isinstance(source, LiveSource)`.

26. **Q: How does `LiveSource` handle temporary RTSP stream drops without breaking `Visits` timing?**
    **A:** On `cap.read()` failure, `_reader()` releases `cap`, advances `offset = last_t + 1e-3`, waits `reconnect_s`, and reconnects. Re-basing `pts - first_pts` onto `offset` keeps `video_time_s` strictly monotonic so `Visits` grace timers and `Tracker` ages never jump backward.

27. **Q: What happens on `Ctrl+C` or `SIGTERM` during a live stream?**
    **A:** `run.py` sets `stop` (`threading.Event`), exiting the loop cleanly; `Prefetcher.close()` and `source.close()` join their threads; `Store.close()` flushes SQLite/`events.jsonl` and drains `_frame_queue` so no queued PNGs or events are lost; `metrics.json` is written via atomic `os.replace()`.

28. **Q: How do execution profiles (`accuracy`, `balanced`, `performance`) differ, and how are settings validated?**
    **A:** `accuracy` disables adaptive skipping (`skip=2`, `mirror="always"`, `0.4 s` rec interval); `balanced` enables adaptive scheduling (`active=3, idle=6`, `auto` mirror, `1.0 s` rec cache); `performance` widens `active=4, empty_motion=6, idle=10` while keeping `det_input_size=640`. `validate_config()` enforces divisibility by 32, positive skips/ages, and valid thresholds.

29. **Q: Why did `record_20250620_184605.mp4` report `0` visitors and fail `eval.py`'s non-empty check?**
    **A:** Verification with the non-adaptive `accuracy` profile confirmed `0` registrations as well: all detections in `184605` were ~33 px background faces failing `registration_min_quality=0.5` (`min_size = 40 px`).

30. **Q: Why does `video_sample1.mp4` peak around `~15–22 FPS` while `190324` reaches `~40–48 FPS`?**
    **A:** `video_sample1.mp4` is 3840×2160 with people visible on every frame (raw H.264 decode ceiling is `46.8 fps`, plus `120` YOLO passes), whereas `190324` is 2688×1520 (decodes at `96.9 fps`) with empty/steady intervals where `AdaptiveScheduler` skips 65% of frames.

31. **Q: How does `Performance Intelligence` add observability without slowing down the pipeline?**
    **A:** `PerfStats` only increments integer counters and wraps coarse per-frame stages (`detect`, `embed`, `tracker.update`) with `time.perf_counter()`, serializing summary stats once at shutdown into `metrics.json`.

32. **Q: What would be your next optimization if you needed 30+ FPS on dense 4K video?**
    **A:** Calibrated INT8 quantization of `yolov8n-face.onnx` (targeting ~20 ms on AVX2/VNNI CPUs, strictly verified against 32 px recall) and hardware-accelerated H.264 decoding (`VAAPI`/`D3D11VA` where available) to lift the `46.8 fps` 4K decode ceiling.

