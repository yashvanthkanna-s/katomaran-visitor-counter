"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import queue
import threading
import time

import numpy as np

from .align import GOOD_FACE_PX, align_face, face_quality, frontalness
from .detector import Detection
from .perf import PerfStats
from .recognition import Gallery
from .scheduler import AdaptiveScheduler
from .source import LiveSource
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store):
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        self.prefetch_frames = max(1, int(cfg.get("prefetch_frames", PREFETCH_FRAMES)))
        self.embedding_cache_enabled = bool(cfg.get("embedding_cache_enabled", True))
        self.recognition_interval_s = float(cfg.get("recognition_interval_s", 1.0))
        self.rec_cache_margin = float(cfg.get("recognition_cache_margin", 0.12))
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.scheduler = AdaptiveScheduler(cfg)
        self.perf = PerfStats()
        self.frame_idx = 0
        self.log.info("start: %d known faces", len(self.gallery.embs))

    def process(self, frame, t):
        self.frame_idx += 1
        run_det, motion_active, sched_state = self.scheduler.should_detect(
            self.frame_idx, frame, t, self.tracker.tracks
        )
        self.perf.scheduler_states[sched_state] += 1
        if not run_det:
            self.perf.yolo_skipped_frames += 1
            if self.visits.open:
                expired = self.visits.expire(t)
                if expired:
                    for ev in expired:
                        self.store.add_event(ev)
                        self.store.save_frame(frame, ev)
                    self.store.flush()
            return

        t_det0 = time.perf_counter()
        if hasattr(self.detector, "detect_with_mirror"):
            dets, mirrored = self.detector.detect_with_mirror(
                frame, lambda: self.scheduler.should_mirror(t, self.tracker.tracks, motion_active)
            )
            self.perf.yolo_calls += 1 + int(mirrored)
            self.perf.yolo_mirror_calls += int(mirrored)
        else:
            dets = self.detector.detect(frame)
            self.perf.yolo_calls += 1
            if not dets and self.scheduler.should_mirror(t, self.tracker.tracks, motion_active):
                dets = unmirror(self.detector.detect(np.ascontiguousarray(frame[:, ::-1])), frame.shape[1])
                self.perf.yolo_calls += 1
                self.perf.yolo_mirror_calls += 1
        self.perf.yolo_time_s += time.perf_counter() - t_det0

        dets = [d for d in dets if d.size >= self.min_face_px]
        t_trk0 = time.perf_counter()
        matched, new, removed = self.tracker.update(dets, t)
        self.perf.tracker_time_s += time.perf_counter() - t_trk0
        self.scheduler.record_cycle(self.frame_idx, t, self.tracker.tracks, matched, new, removed, motion_active)

        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)

        overlapping = self.tracker.overlapping_ids() if len(self.tracker.tracks) > 1 else set()
        for tr in matched + new:
            if self._should_recognise(tr, t, tr.track_id in overlapping):
                self._recognise(tr, frame, t)
            else:
                self.perf.arcface_skipped_cached += 1
            if tr.face_id is None:
                continue
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
                self.store.save_frame(frame, ev)
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            self.store.save_frame(frame, ev)
        self.store.flush()

    def _should_recognise(self, tr, t, is_overlapping):
        """Return True when ArcFace inference is needed for this track."""
        if not self.embedding_cache_enabled or tr.face_id is None or is_overlapping:
            return True
        if tr.rec_count < 2:
            return True
        if tr.last_rec_sim < self.gallery.threshold + self.rec_cache_margin:
            return True
        if (t - tr.last_rec_t) >= self.recognition_interval_s:
            return True
        if tr.last_rec_bbox is not None:
            ob = tr.last_rec_bbox
            nb = tr.det.bbox
            old_area = max(1.0, float((ob[2] - ob[0]) * (ob[3] - ob[1])))
            new_area = max(1.0, float((nb[2] - nb[0]) * (nb[3] - nb[1])))
            ratio = new_area / old_area
            if ratio > 1.45 or ratio < 0.65:
                return True
        return False

    def _recognise(self, tr, frame, t):
        # Cheap geometric/score bounds: face_quality is min(score, size, sharpness, frontalness),
        # so skip expensive affine warp and Laplacian if any cheap term already fails the threshold.
        det = tr.det
        if det.score < self.registration_min_quality:
            self.perf.arcface_skipped_prefilter += 1
            return
        if det.size / GOOD_FACE_PX < self.registration_min_quality:
            self.perf.arcface_skipped_prefilter += 1
            return
        if frontalness(det.kps) < self.registration_min_quality:
            self.perf.arcface_skipped_prefilter += 1
            return
        self.perf.align_calls += 1
        aligned = align_face(frame, det)
        quality = face_quality(det, aligned)
        if quality < self.registration_min_quality:
            self.perf.arcface_skipped_prefilter += 1
            return  # blurry, small or side-on: wait for a better crop

        t_rec0 = time.perf_counter()
        emb = self.embedder.embed(aligned)
        self.perf.arcface_time_s += time.perf_counter() - t_rec0
        self.perf.arcface_calls += 1

        best_id, sim = self.gallery.match(emb)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        if tr.face_id is None:
            if best_id is not None:
                tr.face_id = best_id
                tr.rec_count = 1
                tr.last_rec_t = t
                tr.last_rec_sim = sim
                tr.last_rec_bbox = det.bbox.copy()
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                tr.face_id = self.store.add_face(emb, t)
                self.gallery.add(tr.face_id, emb)
                tr.rec_count = 1
                tr.last_rec_t = t
                tr.last_rec_sim = 1.0
                tr.last_rec_bbox = det.bbox.copy()
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        own = self.gallery.similarity(tr.face_id, emb)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.first_t, tr.first_bbox, tr.first_crop = t, det.bbox.copy(), crop_face(frame, det.bbox)
            tr.rec_count = 1
            tr.last_rec_t = t
            tr.last_rec_sim = sim
            tr.last_rec_bbox = det.bbox.copy()
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)
            tr.rec_count += 1
            tr.last_rec_t = t
            tr.last_rec_sim = own
            tr.last_rec_bbox = det.bbox.copy()
        else:
            # Uncertain match: keep refreshing without updating cache timestamp/confidence.
            tr.last_rec_sim = own

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


PREFETCH_FRAMES = 4  # small bounded buffer overlaps decode & inference without hoarding 4K frames in RAM
END = object()


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=PREFETCH_FRAMES):
        self.source = source
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while not self._stop.is_set():
            item = self.source.read(timeout=0.5)
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop):
    """Frame loop. Returns the metrics.json dict."""
    latencies, done = [], []  # per frame: read-to-finished in ms, finish time in s since start
    depth = 1 if isinstance(source, LiveSource) else int(getattr(pipeline, "prefetch_frames", PREFETCH_FRAMES))
    frames = Prefetcher(source, depth=depth)
    ended = False
    start = time.perf_counter()
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t = item
            pipeline.process(frame, video_t)
            now = time.perf_counter()
            latencies.append((now - read_t) * 1000.0)
            done.append(now - start)
    finally:
        frames.close()
    wall = time.perf_counter() - start
    if ended:
        pipeline.finish()

    lat = np.array(latencies) if latencies else np.zeros(1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": len(latencies),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(float(lat.max()), 1),
        "fps_by_tenth": fps_by_tenth(done),
        "performance_intelligence": pipeline.perf.summary(),
    }


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
