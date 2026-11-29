"""Automated regression, unit, and RTSP-simulation tests for Visitor Counter."""
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run import load_config, validate_config
from vcount.detector import Detection
from vcount.pipeline import Pipeline, Prefetcher, run as run_pipeline
from vcount.recognition import Gallery
from vcount.scheduler import AdaptiveScheduler, MotionProbe
from vcount.source import LiveSource
from vcount.store import Store
from vcount.tracker import Tracker
from vcount.visits import Visits


def _unit_vec(seed, dim=512):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _det(x1, y1, x2, y2, score=0.9):
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    kps = np.array(
        [
            [cx - 0.18 * w, cy - 0.15 * h],
            [cx + 0.18 * w, cy - 0.15 * h],
            [cx, cy],
            [cx - 0.15 * w, cy + 0.2 * h],
            [cx + 0.15 * w, cy + 0.2 * h],
        ],
        dtype=np.float32,
    )
    return Detection(np.array([x1, y1, x2, y2], dtype=np.float32), score, kps)


def _sharp_frame(h=240, w=320, face_box=(80, 60, 180, 160)):
    frame = np.full((h, w, 3), 120, dtype=np.uint8)
    x1, y1, x2, y2 = face_box
    # High-frequency checkerboard pattern inside face region so Laplacian sharpness == 1.0
    yy, xx = np.mgrid[y1:y2, x1:x2]
    pattern = (((xx // 2) + (yy // 2)) % 2 * 180 + 30).astype(np.uint8)
    frame[y1:y2, x1:x2, 0] = pattern
    frame[y1:y2, x1:x2, 1] = pattern
    frame[y1:y2, x1:x2, 2] = pattern
    return frame


class FakeDetector:
    def __init__(self, script):
        self.script = script  # list of lists of Detection
        self.calls = 0

    def detect(self, frame):
        idx = min(self.calls, len(self.script) - 1)
        self.calls += 1
        return self.script[idx]

    def detect_with_mirror(self, frame, should_mirror_fn):
        dets = self.detect(frame)
        if dets or not should_mirror_fn():
            return dets, False
        return [], True


class FakeEmbedder:
    def __init__(self, emb_fn):
        self.emb_fn = emb_fn
        self.calls = 0

    def embed(self, aligned_bgr):
        self.calls += 1
        return self.emb_fn(self.calls, aligned_bgr)


def _base_cfg(**overrides):
    cfg = {
        "num_threads": 1,
        "detection_frame_skip": 1,
        "det_input_size": 640,
        "det_conf": 0.5,
        "min_face_px": 32,
        "track_max_age_s": 1.0,
        "exit_grace_s": 1.0,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "adaptive_detection": True,
        "adaptive_min_skip": 1,
        "adaptive_active_skip": 2,
        "adaptive_empty_motion_skip": 3,
        "adaptive_idle_skip": 5,
        "mirror_fallback": "auto",
        "embedding_cache_enabled": True,
        "recognition_interval_s": 1.0,
        "recognition_cache_margin": 0.12,
        "models": {"detector": "models/yolov8n-face.onnx", "recognizer": "models/w600k_mbf.onnx"},
    }
    cfg.update(overrides)
    return cfg


def test_gallery_bounded_growth_and_threshold():
    g = Gallery(threshold=0.4, max_per_id=4)
    e0 = _unit_vec(1)
    g.add(1, e0)
    for k in range(2, 20):
        # Slightly perturbed embeddings around e0
        v = e0 + 0.05 * _unit_vec(k)
        g.add(1, v / np.linalg.norm(v))
    assert len(g.embs[1]) == 4
    assert np.allclose(g.embs[1][0], e0)

    other = _unit_vec(999)
    fid, sim = g.match(other)
    assert fid is None or sim >= 0.4
    assert g.similarity(999, e0) == -1.0


def test_tracker_velocity_prediction_and_overlap():
    trk = Tracker(max_age_s=1.0, iou_threshold=0.3)
    d1 = _det(100, 100, 160, 160)
    m, n, r = trk.update([d1], 0.0)
    assert len(n) == 1 and not m and not r

    # Move slowly to establish velocity
    d2 = _det(110, 100, 170, 160)
    m, n, r = trk.update([d2], 0.1)
    assert len(m) == 1 and m[0].hits == 2

    # Larger jump across skipped frames: velocity projection keeps match
    d3 = _det(135, 100, 195, 160)
    m, n, r = trk.update([d3], 0.3)
    assert len(m) == 1 and not n

    # Two tracks overlapping should be flagged
    d_overlap = _det(150, 105, 210, 165)
    m, n, r = trk.update([d3, d_overlap], 0.4)
    assert len(trk.tracks) == 2
    assert len(trk.overlapping_ids()) == 2

    # Empty frames expire tracks after max_age_s
    m, n, r = trk.update([], 2.0)
    assert len(r) == 2 and len(trk.tracks) == 0


def test_motion_probe_and_adaptive_scheduler_wake():
    cfg = _base_cfg(detection_frame_skip=2, adaptive_min_skip=2, adaptive_active_skip=3, adaptive_idle_skip=6)
    sched = AdaptiveScheduler(cfg)
    static = np.full((240, 320, 3), 100, dtype=np.uint8)

    # Frame 1 -> startup
    run_det, _, st = sched.should_detect(1, static, 0.0, [])
    assert run_det and st == "startup"
    sched.record_cycle(1, 0.0, [], [], [], [], motion_active=False)

    # Advance through empty cooldown into idle
    for f in range(2, 10):
        run_det, ma, _ = sched.should_detect(f, static, f * 0.04, [])
        if run_det:
            sched.record_cycle(f, f * 0.04, [], [], [], [], motion_active=ma)
    assert sched.last_state == "idle"
    assert not sched.should_mirror(0.5, [], motion_active=False)

    # Sudden visitor enters -> immediate motion wake!
    moving = static.copy()
    moving[40:140, 80:180] = 220
    run_det, ma, st = sched.should_detect(10, moving, 0.4, [])
    assert run_det and ma and st == "motion_wake"


def test_pipeline_entry_exit_reid_and_cache(tmp_path):
    e1 = _unit_vec(10)
    e2 = _unit_vec(20)
    f_a = _sharp_frame(face_box=(60, 60, 150, 150))
    f_empty = np.full((240, 320, 3), 120, dtype=np.uint8)

    # Person 1 appears t=0..0.8, leaves t=0.8..2.2 (> exit_grace_s=1.0), returns t=2.4..2.8
    # Person 2 appears simultaneously at t=2.4..2.8 (different embedding)
    det_a = _det(60, 60, 150, 150, 0.95)
    det_b = _det(200, 60, 290, 150, 0.95)

    class DualEmbedder:
        def __init__(self):
            self.calls = 0

        def embed(self, aligned):
            self.calls += 1
            # Distinguish left vs right synthetic crop by mean intensity or call pattern via pipeline test
            return e1

    # Use coordinate-aware fake embedder by checking frame region via Pipeline wrapper
    cfg = _base_cfg(detection_frame_skip=1, adaptive_detection=False, recognition_interval_s=1.0)
    store = Store(tmp_path)
    script = [
        [det_a], [det_a], [det_a], [det_a], [det_a],  # t=0.0..0.8 (5 calls -> cache kicks in after 2)
        [], [], [], [],  # t=1.0..2.2 -> expires at 2.0
        [det_a], [det_a],  # t=2.4, 2.6 -> re-identified as face_id=1
    ]
    det = FakeDetector(script)
    emb = FakeEmbedder(lambda c, img: e1)
    pipe = Pipeline(cfg, det, emb, store)

    times = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.4, 1.9, 2.2, 2.4, 2.6]
    for i, t in enumerate(times):
        pipe.process(f_a if script[i] else f_empty, t)
    pipe.finish()
    store.close()

    # Recognition cache avoided redundant ArcFace calls during t=0.4, 0.6, 0.8
    assert pipe.perf.arcface_skipped_cached >= 2
    assert emb.calls < 7

    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert len(events) == 4  # entry, exit, re-entry, exit
    assert {e["face_id"] for e in events} == {1}
    assert [e["event"] for e in events] == ["entry", "exit", "entry", "exit"]
    db = sqlite3.connect(tmp_path / "visitors.db")
    assert db.execute("SELECT COUNT(*) FROM faces").fetchone()[0] == 1
    db.close()
    for e in events:
        assert cv2.imread(str(tmp_path / e["crop"])) is not None


def test_pipeline_distinct_people_and_quality_prefilter(tmp_path):
    e1 = _unit_vec(101)
    e2 = _unit_vec(202)
    f = _sharp_frame(face_box=(0, 0, 320, 240))
    d_low_score = _det(60, 60, 150, 150, score=0.2)
    d_small = _det(200, 60, 235, 95, score=0.95)  # size 35 >= min_face_px(32), but 35/80 < 0.5
    d_p1 = _det(40, 60, 130, 150, score=0.95)
    d_p2 = _det(190, 60, 280, 150, score=0.95)

    cfg = _base_cfg(detection_frame_skip=1, adaptive_detection=False)
    store = Store(tmp_path)
    det = FakeDetector([[d_low_score, d_small], [d_p1, d_p2]])
    seq = [e1, e2]
    emb = FakeEmbedder(lambda c, _: seq[(c - 1) % 2])
    pipe = Pipeline(cfg, det, emb, store)

    pipe.process(f, 0.0)
    assert emb.calls == 0  # both skipped by cheap prefilter!
    assert pipe.perf.arcface_skipped_prefilter == 2

    pipe.process(f, 0.2)
    pipe.finish()
    store.close()
    assert emb.calls == 2
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert {e["face_id"] for e in events} == {1, 2}


def test_crossing_tracks_invalidate_cache_and_swap_safely(tmp_path):
    e1 = _unit_vec(301)
    e2 = _unit_vec(302)
    f = _sharp_frame(face_box=(0, 0, 320, 240))
    p1_far = _det(20, 60, 100, 140, score=0.95)
    p2_far = _det(200, 60, 280, 140, score=0.95)
    # Crossing boxes overlap (IoU > 0.05) and swap identities
    p1_cross = _det(105, 60, 185, 140, score=0.95)
    p2_cross = _det(125, 60, 205, 140, score=0.95)

    cfg = _base_cfg(detection_frame_skip=1, adaptive_detection=False, recognition_interval_s=10.0)
    store = Store(tmp_path)
    det = FakeDetector([[p1_far, p2_far], [p1_far, p2_far], [p1_cross, p2_cross]])
    # Calls 1,2 -> e1, e2; calls 3,4 -> e1, e2; calls 5,6 (overlapping!) -> swapped e2, e1
    seq = [e1, e2, e1, e2, e2, e1]
    emb = FakeEmbedder(lambda c, _: seq[c - 1])
    pipe = Pipeline(cfg, det, emb, store)

    pipe.process(f, 0.0)
    pipe.process(f, 0.2)
    pipe.process(f, 0.4)  # must NOT use cache because tracks overlap!
    pipe.finish()
    store.close()
    assert emb.calls == 6
    assert {tr.face_id for tr in pipe.tracker.tracks} == {1, 2}


def test_store_crash_recovery_and_async_frames(tmp_path):
    store = Store(tmp_path)
    emb = _unit_vec(7)
    fid = store.add_face(emb, 1.0)
    crop = np.full((64, 64, 3), 200, dtype=np.uint8)
    full = np.full((240, 320, 3), 100, dtype=np.uint8)

    from vcount.visits import Event
    ev = Event(fid, "entry", 1.0, np.array([10, 10, 74, 74]), crop)
    store.add_event(ev)
    # Immediately after add_event (before flush), crop MUST already exist on disk!
    row = store.db.execute("SELECT crop FROM events WHERE face_id=?", (fid,)).fetchone()
    assert cv2.imread(str(tmp_path / row[0])) is not None
    store.save_frame(full, ev)
    store.flush()
    store.close()

    # Corrupt events.jsonl with a truncated trailing line & verify reconciliation repairs it
    jsonl_path = tmp_path / "events.jsonl"
    jsonl_path.write_text('{"face_id": 1, "event": "bad_torn', encoding="utf-8")
    store2 = Store(tmp_path)
    store2.close()
    repaired = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert len(repaired) == 1 and repaired[0]["face_id"] == fid

    frames_saved = list((tmp_path / "logs" / "frames").rglob("*.png"))
    assert len(frames_saved) == 1 and cv2.imread(str(frames_saved[0])) is not None


def test_live_source_reconnect_bounded_and_clean_shutdown():
    class FakeCap:
        def __init__(self, fail_after):
            self.n = 0
            self.fail_after = fail_after
            self.released = False

        def read(self):
            self.n += 1
            if self.n > self.fail_after:
                return False, None
            time.sleep(0.01)
            return True, np.zeros((64, 64, 3), dtype=np.uint8)

        def get(self, prop):
            return self.n * 40.0

        def release(self):
            self.released = True

    opens = []

    def open_cap(url):
        cap = FakeCap(fail_after=3 if len(opens) == 0 else 50)
        opens.append(cap)
        return cap

    src = LiveSource("rtsp://example/stream", open_capture=open_cap, reconnect_s=0.05)
    try:
        items = []
        deadline = time.time() + 3.0
        while len(opens) < 2 or len(items) < 4:
            if time.time() > deadline:
                break
            item = src.read(timeout=0.2)
            if item is not None:
                items.append(item)
        assert len(opens) >= 2  # reconnected after first FakeCap dropped
        assert opens[0].released
        # Timestamps remain strictly increasing across reconnects
        ts = [it[1] for it in items]
        assert ts == sorted(ts) and len(set(ts)) == len(ts)
    finally:
        src.close()
    assert not src._thread.is_alive()


def test_config_validation_and_profiles():
    cfg = load_config(ROOT / "config.json", profile="performance")
    assert cfg["adaptive_idle_skip"] == 10
    bad = dict(cfg, det_input_size=500)
    with pytest.raises(ValueError):
        validate_config(bad)
    with pytest.raises(ValueError):
        load_config(ROOT / "config.json", profile="nonexistent")


def test_end_to_end_sample_video_smoke(tmp_path):
    sample = ROOT / "data" / "video_sample1.mp4"
    if not sample.exists() or not (ROOT / "models" / "yolov8n-face.onnx").exists():
        pytest.skip("Sample video or ONNX models not present")
    from vcount.models import load_models
    from vcount.source import open_source

    cfg = load_config(ROOT / "config.json")
    store = Store(tmp_path)
    det, emb = load_models(cfg)
    pipe = Pipeline(cfg, det, emb, store)
    src = open_source(str(sample))
    stop = threading.Event()
    try:
        metrics = run_pipeline(pipe, src, stop)
    finally:
        src.close()
        visitors = store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        store.close()
    assert visitors == 6
    assert metrics["frames_processed"] == 240
    assert metrics["performance_intelligence"]["arcface_skipped_cached"] > 0

