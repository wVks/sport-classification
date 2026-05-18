from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .types import PersonBox


# MediaPipe Pose landmark indices (33 keypoints)
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_EAR = 7
RIGHT_EAR = 8


@dataclass
class PoseConfig:
    model_complexity: int = 0  # 0=Lite, 1=Full, 2=Heavy
    min_detection_confidence: float = 0.5
    min_visibility: float = 0.4


# Number of features produced per person
N_FEATURES = 8


class PoseExtractor:
    """MediaPipe Pose wrapper that emits anthropometric features."""

    def __init__(self, cfg: PoseConfig | None = None) -> None:
        self.cfg = cfg or PoseConfig()
        self._pose = None

    def _ensure_loaded(self) -> None:
        if self._pose is not None:
            return
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "mediapipe required for PoseExtractor. pip install mediapipe"
            ) from e
        self._mp = mp
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=self.cfg.model_complexity,
            min_detection_confidence=self.cfg.min_detection_confidence,
        )

    def close(self) -> None:
        """Explicitly release MediaPipe graph (avoids teardown segfault on
        Windows + Python 3.12)."""
        if self._pose is not None:
            try:
                self._pose.close()
            except Exception:
                pass
            self._pose = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def keypoints_for_bbox(
        self,
        image_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Optional[np.ndarray]:
        """Returns array shape [33, 3] = (x_px_global, y_px_global, visibility)
        or None if no pose detected. Used by the visualizer.
        """
        self._ensure_loaded()
        import cv2
        x1, y1, x2, y2 = bbox
        H, W = image_bgr.shape[:2]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W, x2); y2 = min(H, y2)
        if x2 - x1 < 32 or y2 - y1 < 64:
            return None
        crop = image_bgr[y1:y2, x1:x2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return None
        h, w = crop.shape[:2]
        kp = np.zeros((33, 3), dtype=np.float32)
        for i, lm in enumerate(result.pose_landmarks.landmark):
            kp[i, 0] = lm.x * w + x1
            kp[i, 1] = lm.y * h + y1
            kp[i, 2] = lm.visibility
        return kp

    def features_for_crop(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Run pose estimation on a single person crop, return feature vector."""
        self._ensure_loaded()
        import cv2

        if image_bgr.size == 0:
            return None
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return None

        h, w = image_bgr.shape[:2]
        lms = result.pose_landmarks.landmark

        def pt(i: int) -> Optional[Tuple[float, float, float]]:
            l = lms[i]
            if l.visibility < self.cfg.min_visibility:
                return None
            return (l.x * w, l.y * h, l.visibility)

        lsh = pt(LEFT_SHOULDER); rsh = pt(RIGHT_SHOULDER)
        lhp = pt(LEFT_HIP); rhp = pt(RIGHT_HIP)
        lan = pt(LEFT_ANKLE); ran = pt(RIGHT_ANKLE)
        lkn = pt(LEFT_KNEE); rkn = pt(RIGHT_KNEE)
        nose = pt(NOSE)
        lear = pt(LEFT_EAR); rear = pt(RIGHT_EAR)

        if lsh is None or rsh is None or lhp is None or rhp is None:
            return None

        sh_w = self._dist(lsh, rsh)
        hp_w = self._dist(lhp, rhp)
        sh_mid = self._mid(lsh, rsh)
        hp_mid = self._mid(lhp, rhp)
        torso = self._dist(sh_mid, hp_mid)

        ank_mid = None
        if lan is not None and ran is not None:
            ank_mid = self._mid(lan, ran)
        kn_mid = None
        if lkn is not None and rkn is not None:
            kn_mid = self._mid(lkn, rkn)

        leg = None
        if ank_mid is not None:
            leg = self._dist(hp_mid, ank_mid)
        elif kn_mid is not None:
            leg = self._dist(hp_mid, kn_mid) * 2.0

        height_estimate = None
        if leg is not None:
            head_top = nose if nose is not None else sh_mid
            height_estimate = self._dist(head_top, ank_mid if ank_mid is not None else hp_mid)
            if height_estimate < torso + (leg or 0):
                height_estimate = torso + leg

        # Head height: distance from nose (or top of head proxy) to neck (sh_mid).
        head_height = None
        if nose is not None:
            head_height = self._dist(nose, sh_mid)
            if lear is not None and rear is not None:
                ear_mid = self._mid(lear, rear)
                head_height = max(head_height, self._dist(ear_mid, sh_mid) * 1.4)

        # Build feature vector. Use NaN-safe defaults so downstream can mask.
        features = np.full(N_FEATURES, np.nan, dtype=np.float32)
        if hp_w > 1e-3:
            features[0] = sh_w / hp_w           # shoulder/hip ratio
        if height_estimate and height_estimate > 1e-3:
            features[1] = sh_w / height_estimate
            features[2] = hp_w / height_estimate
            if head_height:
                features[3] = head_height / height_estimate  # head/height (age cue)
        if torso > 1e-3 and leg:
            features[4] = leg / torso
        features[5] = sh_w  # raw scale (helps when comparing to others in same frame)
        features[6] = hp_w
        if height_estimate:
            features[7] = float(height_estimate)
        return features

    def features_for_frame(
        self,
        image_bgr: np.ndarray,
        players: Sequence[PersonBox],
    ) -> Optional[np.ndarray]:
        """Aggregate per-player features into one frame-level vector.

        We compute the median across all detected players, plus the count.
        Returns shape [N_FEATURES + 1].
        """
        if not players:
            return None
        feats: List[np.ndarray] = []
        h, w = image_bgr.shape[:2]
        for p in players:
            if not p.is_player:
                continue
            x1, y1, x2, y2 = p.bbox
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w, x2); y2 = min(h, y2)
            if x2 - x1 < 32 or y2 - y1 < 64:
                continue
            crop = image_bgr[y1:y2, x1:x2]
            f = self.features_for_crop(crop)
            if f is not None:
                feats.append(f)
        if not feats:
            return None
        stacked = np.stack(feats, axis=0)
        median = np.nanmedian(stacked, axis=0)
        n = float(len(feats))
        return np.concatenate([median, np.array([n], dtype=np.float32)], axis=0)
        # shape: N_FEATURES + 1 (player count)

    @staticmethod
    def _dist(a, b) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    @staticmethod
    def _mid(a, b) -> Tuple[float, float, float]:
        return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, min(a[2], b[2]))


def aggregate_clip_features(per_frame: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """Aggregate per-frame feature vectors into a single per-clip vector.

    For each feature column we stack [median, p25, p75, mean, std]. Returns a
    flat vector. Discards columns that are all-NaN after aggregation.
    """
    arrs = [a for a in per_frame if a is not None]
    if not arrs:
        return None
    M = np.stack(arrs, axis=0)
    out_parts = []
    for col in range(M.shape[1]):
        v = M[:, col]
        valid = v[~np.isnan(v)]
        if valid.size == 0:
            stats = np.zeros(5, dtype=np.float32)
        else:
            stats = np.array([
                np.median(valid),
                np.percentile(valid, 25),
                np.percentile(valid, 75),
                valid.mean(),
                valid.std(),
            ], dtype=np.float32)
        out_parts.append(stats)
    return np.concatenate(out_parts, axis=0)
