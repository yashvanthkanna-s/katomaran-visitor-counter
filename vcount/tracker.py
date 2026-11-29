"""IoU tracker run on detection cycles. Track lifetime is in seconds of video time."""
from dataclasses import dataclass
from itertools import count

import numpy as np


def iou(a, b):
    """IoU matrix between box arrays a (N, 4) and b (M, 4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@dataclass(eq=False)
class Track:
    track_id: int
    det: object  # latest Detection
    first_t: float
    last_t: float
    first_bbox: np.ndarray
    face_id: int = None
    first_crop: np.ndarray = None
    hits: int = 1
    vx: float = 0.0  # center velocity px/s
    vy: float = 0.0
    rec_count: int = 0
    last_rec_t: float = -1e9
    last_rec_sim: float = 0.0
    last_rec_bbox: np.ndarray = None

    def predicted_bbox(self, t):
        """Constant-velocity bbox projection for IoU association across adaptive skips."""
        dt = t - self.last_t
        if dt <= 0.0 or (self.vx == 0.0 and self.vy == 0.0):
            return self.det.bbox
        # Cap extrapolation to avoid runaway projection on long gaps.
        dt = min(dt, 0.25)
        dx, dy = self.vx * dt, self.vy * dt
        b = self.det.bbox
        return np.array([b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy], dtype=np.float32)


class Tracker:
    def __init__(self, max_age_s, iou_threshold=0.3):
        self.max_age_s = max_age_s
        self.iou_threshold = iou_threshold
        self.tracks = []
        self._ids = count(1)

    def update(self, dets, t):
        """Associate detections with tracks. Returns (matched tracks, new tracks, removed tracks)."""
        matched, used = [], set()
        matched_set = set()
        if self.tracks and dets:
            pred_boxes = [tr.predicted_bbox(t) for tr in self.tracks]
            m = iou(pred_boxes, [d.bbox for d in dets])
            # Greedy matching by IoU; Hungarian only matters in dense crowds.
            for ti, di in sorted(np.argwhere(m >= self.iou_threshold), key=lambda p: -m[p[0], p[1]]):
                tr = self.tracks[ti]
                if di in used or tr in matched_set:
                    continue
                dt = max(1e-3, t - tr.last_t)
                old_b = tr.det.bbox
                new_b = dets[di].bbox
                cx_old = 0.5 * (old_b[0] + old_b[2])
                cy_old = 0.5 * (old_b[1] + old_b[3])
                cx_new = 0.5 * (new_b[0] + new_b[2])
                cy_new = 0.5 * (new_b[1] + new_b[3])
                inst_vx = (cx_new - cx_old) / dt
                inst_vy = (cy_new - cy_old) / dt
                alpha = 0.5
                tr.vx = alpha * inst_vx + (1.0 - alpha) * tr.vx
                tr.vy = alpha * inst_vy + (1.0 - alpha) * tr.vy
                tr.det, tr.last_t = dets[di], t
                tr.hits += 1
                matched.append(tr)
                matched_set.add(tr)
                used.add(di)

        new = [Track(next(self._ids), d, t, t, d.bbox.copy()) for i, d in enumerate(dets) if i not in used]
        removed = [tr for tr in self.tracks if tr not in matched_set and t - tr.last_t > self.max_age_s]
        removed_set = set(removed)
        self.tracks = [tr for tr in self.tracks if tr not in removed_set] + new
        return matched, new, removed

    def overlapping_ids(self, iou_thresh=0.05):
        """Return track_ids whose boxes overlap or nearly touch another active track."""
        if len(self.tracks) < 2:
            return set()
        boxes = [tr.det.bbox for tr in self.tracks]
        m = iou(boxes, boxes)
        np.fill_diagonal(m, 0.0)
        flagged = set()
        for i, tr in enumerate(self.tracks):
            if np.any(m[i] >= iou_thresh):
                flagged.add(tr.track_id)
        return flagged
