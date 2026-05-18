from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import PersonBox

_POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22), (27, 29), (29, 31),
    (28, 30), (30, 32),
]


@dataclass
class FrameSnapshot:
    frame_idx: int
    timestamp_sec: float
    image_bgr: np.ndarray
    persons: List[PersonBox] = field(default_factory=list)
    target_track_ids: List[int] = field(default_factory=list)
    field_mask: Optional[np.ndarray] = None
    field_crop_box: Optional[Tuple[int, int, int, int]] = None
    pose_keypoints_per_person: Dict[int, np.ndarray] = field(default_factory=dict)
    faces: List[Dict] = field(default_factory=list)
    quality_score: float = 0.0
    flow_mean: float = 0.0
    cum_sport_all: List[Tuple[str, float]] = field(default_factory=list)
    cur_sport_all: List[Tuple[str, float]] = field(default_factory=list)
    cum_gender: Tuple[str, float] = ("uncertain", 0.0)
    cum_age: Tuple[str, float] = ("uncertain", 0.0)
    n_valid: int = 0
    n_total: int = 0
    cascade_stage: int = 1
    sources_used: List[str] = field(default_factory=list)
    is_processed_frame: bool = False
    is_quality_rejected: bool = False
    quality_reason: str = ""


def _score_color(score: float) -> Tuple[int, int, int]:
    s = float(np.clip(score, 0.0, 1.0))
    if s < 0.5:
        r = 255; g = int(255 * (s / 0.5));         b = 0
    else:
        r = int(255 * (1 - (s - 0.5) / 0.5)); g = 255; b = 0
    return (b, g, r)


def _put_text(img, text, org, scale=0.45, color=(255, 255, 255),
              bg=(0, 0, 0), thick=1):
    import cv2
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + 2), bg, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def _draw_field_overlay(img, mask):
    if mask is None:
        return img
    overlay = img.copy()
    overlay[mask > 0] = (0, 200, 0)
    return ((img.astype(np.float32) * 0.78 +
             overlay.astype(np.float32) * 0.22).astype(np.uint8))


def _draw_persons(img, persons: Sequence[PersonBox],
                  target_ids: Sequence[int]):
    import cv2
    target_set = set(target_ids)
    for p in persons:
        x1, y1, x2, y2 = p.bbox
        is_target = (p.track_id is not None and p.track_id in target_set)
        col = _score_color(p.player_score)
        thick = 3 if is_target else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        tid = f"#{p.track_id}" if p.track_id is not None else "-"
        tag = f"{tid}  s={p.player_score:.2f}"
        _put_text(img, tag, (x1, max(14, y1)), 0.45, (0, 0, 0), col, 1)
        if p.score_breakdown and is_target:
            chips = "  ".join(
                f"{k[0]}{v:.1f}" for k, v in p.score_breakdown.items()
            )
            _put_text(img, chips, (x1, min(img.shape[0] - 4, y2 + 14)),
                      0.36, (220, 220, 220), (30, 30, 30), 1)


def _draw_pose(img, kp_xy_vis: np.ndarray):
    import cv2
    for a, b in _POSE_PAIRS:
        if a >= len(kp_xy_vis) or b >= len(kp_xy_vis):
            continue
        ax, ay, av = kp_xy_vis[a]
        bx, by, bv = kp_xy_vis[b]
        if av < 0.3 or bv < 0.3:
            continue
        cv2.line(img, (int(ax), int(ay)), (int(bx), int(by)), (255, 255, 0), 2)
    for x, y, v in kp_xy_vis:
        if v < 0.3:
            continue
        cv2.circle(img, (int(x), int(y)), 3, (0, 255, 255), -1)


def _draw_faces(img, faces: Sequence[Dict]):
    import cv2
    for f in faces:
        x1, y1, x2, y2 = f["box"]
        col = (255, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        gender = f.get("gender", "?")[:1]
        age = f.get("age_group", "?")[:1]
        gp = f.get("gender_p", 0.0); ap = f.get("age_p", 0.0)
        w = f.get("weight", 1.0)
        label = f"{gender}{gp:.0%} {age}{ap:.0%} w={w:.2f}"
        _put_text(img, label, (x1, max(14, y1 - 2)), 0.4,
                  (255, 255, 255), col, 1)


def _draw_field_crop(img, box):
    if box is None:
        return
    import cv2
    x1, y1, x2, y2 = box
    color = (0, 255, 255)
    n = 16
    for i in range(0, x2 - x1, n * 2):
        cv2.line(img, (x1 + i, y1), (min(x1 + i + n, x2), y1), color, 2)
        cv2.line(img, (x1 + i, y2), (min(x1 + i + n, x2), y2), color, 2)
    for i in range(0, y2 - y1, n * 2):
        cv2.line(img, (x1, y1 + i), (x1, min(y1 + i + n, y2)), color, 2)
        cv2.line(img, (x2, y1 + i), (x2, min(y1 + i + n, y2)), color, 2)
    _put_text(img, "CLIP field crop", (x1 + 4, y1 + 16), 0.45,
              (0, 0, 0), color, 1)


def _draw_hud(img, snap: FrameSnapshot):
    import cv2
    h, w = img.shape[:2]
    panel_w = max(320, int(w * 0.28))
    if panel_w > w * 0.45:
        panel_w = int(w * 0.45)
    x0 = w - panel_w
    y0 = 0

    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (w, h), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)

    base_h = 720
    fs = max(0.4, min(0.7, h / base_h * 0.55))
    line = max(16, int(fs * 38))
    cur_y = max(20, int(fs * 50))

    def line_text(t, scale=fs, color=(230, 230, 230), bold=1):
        nonlocal cur_y
        cv2.putText(img, t, (x0 + 10, cur_y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, bold, cv2.LINE_AA)
        cur_y += line

    def bar_row(name, p, bar_color):
        nonlocal cur_y
        text = f"{name:<11} {p:.2f}"
        cv2.putText(img, text, (x0 + 10, cur_y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.85,
                    (240, 240, 240), 1, cv2.LINE_AA)
        bar_x = x0 + int(panel_w * 0.55)
        bar_w = panel_w - (bar_x - x0) - 14
        cv2.rectangle(img, (bar_x, cur_y - int(line * 0.55)),
                      (bar_x + bar_w, cur_y - int(line * 0.15)),
                      (60, 60, 60), -1)
        fill = int(bar_w * float(np.clip(p, 0.0, 1.0)))
        cv2.rectangle(img, (bar_x, cur_y - int(line * 0.55)),
                      (bar_x + fill, cur_y - int(line * 0.15)),
                      bar_color, -1)
        cur_y += line

    proc_tag = "*" if snap.is_processed_frame else " "
    head = f"{proc_tag} frame {snap.frame_idx}  t={snap.timestamp_sec:.2f}s"
    line_text(head, fs * 1.05, (255, 255, 255))
    line_text(f"valid/total {snap.n_valid}/{snap.n_total}    "
              f"q={snap.quality_score:.0f}  flow={snap.flow_mean:.2f}",
              fs * 0.85, (200, 200, 200))
    if snap.is_quality_rejected:
        line_text(f"REJECTED: {snap.quality_reason}", fs, (60, 60, 255))
    cur_y += 4

    line_text("CUMULATIVE SPORT", fs * 0.95, (255, 200, 0))
    for name, p in snap.cum_sport_all:
        bar_row(name, p, (255, 200, 0))
    cur_y += 6

    line_text("CURRENT FRAME (CLIP)", fs * 0.95, (255, 160, 60))
    for name, p in snap.cur_sport_all:
        bar_row(name, p, (255, 160, 60))
    cur_y += 6

    g_lab, g_conf = snap.cum_gender
    a_lab, a_conf = snap.cum_age
    line_text(f"GENDER {g_lab.upper():<10} {g_conf:.2f}", fs * 1.05,
              (255, 100, 220))
    line_text(f"AGE    {a_lab.upper():<10} {a_conf:.2f}", fs * 1.05,
              (100, 255, 220))
    cur_y += 4

    n_persons = len(snap.persons)
    n_targets = len(snap.target_track_ids)
    n_faces = len(snap.faces)
    line_text(f"persons={n_persons}  targets={n_targets}  faces={n_faces}",
              fs * 0.85, (200, 200, 200))
    line_text(f"stage {snap.cascade_stage}  src: " +
              ",".join(snap.sources_used) if snap.sources_used else
              f"stage {snap.cascade_stage}",
              fs * 0.8, (180, 180, 180))


def render_frame(snap: FrameSnapshot, min_width: int = 0) -> np.ndarray:
    import cv2
    img = snap.image_bgr.copy()
    h, w = img.shape[:2]
    scale = 1.0
    if min_width and w < min_width:
        scale = min_width / float(w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_CUBIC)

    if scale != 1.0:
        from copy import copy
        snap_persons = []
        for p in snap.persons:
            x1, y1, x2, y2 = p.bbox
            np_ = copy(p)
            np_.bbox = (int(x1 * scale), int(y1 * scale),
                        int(x2 * scale), int(y2 * scale))
            snap_persons.append(np_)
        snap_field_crop = None
        if snap.field_crop_box is not None:
            x1, y1, x2, y2 = snap.field_crop_box
            snap_field_crop = (int(x1 * scale), int(y1 * scale),
                               int(x2 * scale), int(y2 * scale))
        snap_field_mask = None
        if snap.field_mask is not None:
            snap_field_mask = cv2.resize(snap.field_mask,
                                         (img.shape[1], img.shape[0]),
                                         interpolation=cv2.INTER_NEAREST)
        scaled_kp: Dict[int, np.ndarray] = {}
        for tid, kp in snap.pose_keypoints_per_person.items():
            if kp is None:
                continue
            kp2 = kp.copy()
            kp2[:, 0] *= scale
            kp2[:, 1] *= scale
            scaled_kp[tid] = kp2
        scaled_faces = []
        for f in snap.faces:
            f2 = dict(f)
            x1, y1, x2, y2 = f["box"]
            f2["box"] = (int(x1 * scale), int(y1 * scale),
                         int(x2 * scale), int(y2 * scale))
            scaled_faces.append(f2)
    else:
        snap_persons = snap.persons
        snap_field_crop = snap.field_crop_box
        snap_field_mask = snap.field_mask
        scaled_kp = snap.pose_keypoints_per_person
        scaled_faces = snap.faces

    img = _draw_field_overlay(img, snap_field_mask)
    _draw_field_crop(img, snap_field_crop)
    _draw_persons(img, snap_persons, snap.target_track_ids)
    for tid, kp in scaled_kp.items():
        if kp is not None and len(kp) > 0:
            _draw_pose(img, kp)
    _draw_faces(img, scaled_faces)
    _draw_hud(img, snap)
    return img


class VideoWriter:

    def __init__(self, path: str, fps: float = 4.0,
                 fourcc: str = "mp4v") -> None:
        self.path = path
        self.fps = fps
        self.fourcc = fourcc
        self._writer = None
        self._size = None

    def write(self, frame_bgr: np.ndarray) -> None:
        import cv2
        h, w = frame_bgr.shape[:2]
        if self._writer is None:
            self._size = (w, h)
            fourcc = cv2.VideoWriter_fourcc(*self.fourcc)
            self._writer = cv2.VideoWriter(self.path, fourcc, self.fps, (w, h))
            if not self._writer.isOpened():
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                alt = self.path.rsplit(".", 1)[0] + ".avi"
                self._writer = cv2.VideoWriter(alt, fourcc, self.fps, (w, h))
                self.path = alt
        if frame_bgr.shape[:2] != (self._size[1], self._size[0]):
            frame_bgr = cv2.resize(frame_bgr, self._size)
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
