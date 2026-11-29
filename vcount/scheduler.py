"""Adaptive detection scheduling driven by lightweight motion probing and tracker state."""
import numpy as np


class MotionProbe:
    """Sub-millisecond scene motion detector using pure-NumPy 2x2 block averaging (no OpenCV threads)."""

    def __init__(self, target_w=200, target_h=120, pixel_delta=12, min_changed_cells=5):
        self.target_w = target_w
        self.target_h = target_h
        self.pixel_delta = int(pixel_delta)
        self.min_changed_cells = int(min_changed_cells)
        self._prev = None

    def measure(self, frame):
        """Return (motion_active: bool, changed_cells: int)."""
        h, w = frame.shape[:2]
        sy = max(1, h // self.target_h)
        sx = max(1, w // self.target_w)
        # Pure-NumPy strided green-channel view + 2x2 box average avoids OpenCV threadpool contention with ORT.
        s = frame[::sy, ::sx, 1].astype(np.int16)
        sh, sw = (s.shape[0] // 2) * 2, (s.shape[1] // 2) * 2
        s = s[:sh, :sw]
        sample = (s[0::2, 0::2] + s[0::2, 1::2] + s[1::2, 0::2] + s[1::2, 1::2]) >> 2
        if self._prev is None or self._prev.shape != sample.shape:
            self._prev = sample
            return True, self.min_changed_cells
        diff = np.abs(sample - self._prev)
        self._prev = sample
        changed = int(np.count_nonzero(diff > self.pixel_delta))
        return changed >= self.min_changed_cells, changed

    def reset(self):
        self._prev = None


class AdaptiveScheduler:
    """Decides when to run YOLO detection and whether mirror fallback is warranted.

    States:
      - recovery: an identified visitor track was just lost -> min_skip
      - active_motion: visible tracks are new or scene has motion -> base_skip
      - active_steady: all visible tracks locked & steady -> active_skip
      - empty_motion: no tracks, scene has motion -> base_skip, stepping to empty_motion_skip if no faces appear
      - idle: no tracks and static scene -> ramps up to idle_skip, waking immediately on motion
    """

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("adaptive_detection", True))
        self.base_skip = max(1, int(cfg.get("detection_frame_skip", 2)))
        self.min_skip = max(1, int(cfg.get("adaptive_min_skip", self.base_skip)))
        self.active_skip = max(self.base_skip, int(cfg.get("adaptive_active_skip", 3)))
        self.empty_motion_skip = max(self.base_skip, int(cfg.get("adaptive_empty_motion_skip", self.base_skip)))
        self.idle_skip = max(self.active_skip, int(cfg.get("adaptive_idle_skip", 6)))
        self.mirror_mode = str(cfg.get("mirror_fallback", "auto")).lower()
        self.mirror_interval = max(1, int(cfg.get("mirror_interval", 4)))
        self.track_max_age_s = float(cfg.get("track_max_age_s", 1.0))

        self.probe = MotionProbe(
            pixel_delta=int(cfg.get("motion_pixel_delta", 12)),
            min_changed_cells=int(cfg.get("motion_min_cells", 6)),
        )
        self.next_detect_idx = 1
        self.last_state = "fixed" if not self.enabled else "startup"
        self.last_seen_face_t = -1e9
        self.recent_loss_until_t = -1e9
        self.empty_motion_cycles = 0
        self.static_empty_cycles = 0

    def should_detect(self, frame_idx, frame, t, tracks):
        """Return (run_detection: bool, motion_active: bool, state: str)."""
        if not self.enabled:
            run_det = (frame_idx - 1) % self.base_skip == 0
            return run_det, True, "fixed"

        if tracks:
            # Skip motion probing while tracks are active; reset prev so idle checks start fresh later.
            self.probe.reset()
            if frame_idx >= self.next_detect_idx:
                return True, True, self.last_state
            return False, True, self.last_state

        motion_active, _ = self.probe.measure(frame)
        if frame_idx == 1:
            self.next_detect_idx = 1
            self.last_state = "startup"
            return True, motion_active, "startup"

        # Wake up immediately from idle if motion appears in an empty scene.
        if motion_active and self.last_state == "idle":
            self.last_state = "motion_wake"
            self.empty_motion_cycles = 0
            return True, True, "motion_wake"

        if frame_idx >= self.next_detect_idx:
            return True, motion_active, self.last_state
        return False, motion_active, self.last_state

    def should_mirror(self, t, tracks, motion_active):
        """Return True if mirrored fallback detection should run after an empty primary pass."""
        if self.mirror_mode == "always":
            return True
        if self.mirror_mode == "never":
            return False
        # "auto": skip mirrored YOLO on static empty scenes; run when face recently tracked or motion is active.
        if tracks or t <= self.recent_loss_until_t or (t - self.last_seen_face_t) <= self.track_max_age_s:
            return True
        if motion_active:
            return (self.empty_motion_cycles % self.mirror_interval) == 0
        return False

    def record_cycle(self, frame_idx, t, tracks, matched, new, removed, motion_active):
        """Update next detection frame based on tracking stability and scene activity."""
        if not self.enabled:
            return
        if tracks or new:
            self.last_seen_face_t = t
            self.static_empty_cycles = 0
            self.empty_motion_cycles = 0
        if any(tr.face_id is not None for tr in removed):
            self.recent_loss_until_t = t + min(0.4, self.track_max_age_s)

        in_recovery = t <= self.recent_loss_until_t
        all_locked_steady = bool(tracks) and all(tr.face_id is not None and tr.hits >= 3 for tr in tracks) and not new

        if in_recovery:
            interval = self.min_skip
            self.last_state = "recovery"
        elif tracks:
            if all_locked_steady:
                interval = self.active_skip
                self.last_state = "active_steady"
            else:
                interval = self.base_skip
                self.last_state = "active_motion"
        elif motion_active:
            self.static_empty_cycles = 0
            self.empty_motion_cycles += 1
            if self.empty_motion_cycles >= 4:
                interval = self.empty_motion_skip
                self.last_state = "empty_motion_backoff"
            else:
                interval = self.base_skip
                self.last_state = "empty_motion"
        else:
            self.empty_motion_cycles = 0
            self.static_empty_cycles += 1
            if self.static_empty_cycles >= 2:
                interval = self.idle_skip
                self.last_state = "idle"
            else:
                interval = self.base_skip
                self.last_state = "empty_cooldown"

        self.next_detect_idx = frame_idx + interval

