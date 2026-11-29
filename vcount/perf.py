"""Lightweight CPU performance intelligence counters for pipeline introspection."""
from collections import Counter


class PerfStats:
    """Tracks stage timings and avoided inference calls with minimal overhead."""

    def __init__(self):
        self.yolo_calls = 0
        self.yolo_mirror_calls = 0
        self.yolo_skipped_frames = 0
        self.yolo_time_s = 0.0

        self.arcface_calls = 0
        self.arcface_skipped_cached = 0
        self.arcface_skipped_prefilter = 0
        self.arcface_time_s = 0.0

        self.align_calls = 0
        self.tracker_time_s = 0.0
        self.scheduler_states = Counter()

    def summary(self):
        return {
            "yolo_calls": self.yolo_calls,
            "yolo_mirror_calls": self.yolo_mirror_calls,
            "yolo_skipped_frames": self.yolo_skipped_frames,
            "yolo_time_ms": round(self.yolo_time_s * 1000.0, 2),
            "arcface_calls": self.arcface_calls,
            "arcface_skipped_cached": self.arcface_skipped_cached,
            "arcface_skipped_prefilter": self.arcface_skipped_prefilter,
            "arcface_time_ms": round(self.arcface_time_s * 1000.0, 2),
            "align_calls": self.align_calls,
            "tracker_time_ms": round(self.tracker_time_s * 1000.0, 2),
            "scheduler_states": dict(self.scheduler_states),
        }

