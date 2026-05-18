from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import PersonBox


SPORT_TARGET_K: Dict[str, int] = {
    "tennis": 4,
    "boxing": 3,
    "wrestling": 3,
    "swimming": 8,
    "gymnastics": 2,
    "athletics": 10,
    "basketball": 12,
    "volleyball": 14,
    "hockey": 14,
    "football": 26,
}


@dataclass
class TrackStats:
    track_id: int
    n_frames: int = 0
    sum_score: float = 0.0
    sum_flow: float = 0.0
    sum_field_ratio: float = 0.0
    sum_area_ratio: float = 0.0
    bbox_centers: List[Tuple[float, float]] = field(default_factory=list)
    sum_pose_visibility: float = 0.0
    n_pose: int = 0
    last_bbox: Optional[Tuple[int, int, int, int]] = None

    @property
    def mean_score(self) -> float:
        return self.sum_score / max(1, self.n_frames)

    @property
    def mean_flow(self) -> float:
        return self.sum_flow / max(1, self.n_frames)

    @property
    def mean_field(self) -> float:
        return self.sum_field_ratio / max(1, self.n_frames)

    @property
    def mean_area(self) -> float:
        return self.sum_area_ratio / max(1, self.n_frames)

    @property
    def mean_pose_visibility(self) -> float:
        return self.sum_pose_visibility / max(1, self.n_pose)

    def trajectory_length(self) -> float:
        if len(self.bbox_centers) < 2:
            return 0.0
        pts = np.asarray(self.bbox_centers, dtype=np.float32)
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        return float(diffs.sum())


class TrackRegistry:

    def __init__(self) -> None:
        self.tracks: Dict[int, TrackStats] = {}

    def update(self, persons: Sequence[PersonBox],
               frame_shape_hw: Tuple[int, int]) -> None:
        h, w = frame_shape_hw
        frame_area = float(h * w)
        for p in persons:
            if p.track_id is None:
                continue
            ts = self.tracks.setdefault(p.track_id, TrackStats(track_id=p.track_id))
            ts.n_frames += 1
            ts.sum_score += p.player_score
            ts.sum_flow += p.flow_mag
            ts.sum_field_ratio += p.on_field_ratio
            x1, y1, x2, y2 = p.bbox
            area = max(1, (x2 - x1) * (y2 - y1))
            ts.sum_area_ratio += area / frame_area
            ts.bbox_centers.append((0.5 * (x1 + x2) / max(1, w),
                                     0.5 * (y1 + y2) / max(1, h)))
            ts.last_bbox = p.bbox

    def add_pose_visibility(self, track_id: int, visibility: float) -> None:
        ts = self.tracks.get(track_id)
        if ts is None:
            return
        ts.sum_pose_visibility += float(visibility)
        ts.n_pose += 1

    def n_observed_frames(self) -> int:
        if not self.tracks:
            return 0
        return max(t.n_frames for t in self.tracks.values())

    def rank(self, n_total_frames: int) -> List[Tuple[int, float]]:
        ranked: List[Tuple[int, float]] = []
        denom = max(1, n_total_frames)
        for tid, ts in self.tracks.items():
            persistence = min(1.0, ts.n_frames / denom)
            traj = min(1.0, ts.trajectory_length() / 1.5)
            score = (
                0.40 * ts.mean_score
                + 0.20 * persistence
                + 0.15 * traj
                + 0.10 * np.tanh(ts.mean_flow / 2.0)
                + 0.10 * ts.mean_field
                + 0.05 * np.tanh(ts.mean_area / 0.05)
            )
            ranked.append((tid, float(score)))
        ranked.sort(key=lambda kv: kv[1], reverse=True)
        return ranked

    def top_k_ids(self, k: int, n_total_frames: int,
                  min_score: float = 0.30) -> List[int]:
        ranked = self.rank(n_total_frames)
        keep: List[int] = []
        for tid, sc in ranked:
            if sc < min_score and len(keep) >= 1:
                break
            keep.append(tid)
            if len(keep) >= max(1, k):
                break
        return keep


def k_for_sport(sport: Optional[str], default: int = 8) -> int:
    if sport is None:
        return default
    return SPORT_TARGET_K.get(sport, default)


def union_bbox(persons: Sequence[PersonBox],
               frame_shape_hw: Tuple[int, int],
               pad_ratio: float = 0.10) -> Optional[Tuple[int, int, int, int]]:
    if not persons:
        return None
    h, w = frame_shape_hw
    xs1 = min(p.bbox[0] for p in persons)
    ys1 = min(p.bbox[1] for p in persons)
    xs2 = max(p.bbox[2] for p in persons)
    ys2 = max(p.bbox[3] for p in persons)
    bw = xs2 - xs1; bh = ys2 - ys1
    px = int(bw * pad_ratio); py = int(bh * pad_ratio)
    x1 = max(0, xs1 - px); y1 = max(0, ys1 - py)
    x2 = min(w, xs2 + px); y2 = min(h, ys2 + py)
    if x2 <= x1 or y2 <= y1:
        return None
    return (int(x1), int(y1), int(x2), int(y2))
