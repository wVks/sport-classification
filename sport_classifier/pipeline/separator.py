from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .types import PersonBox


@dataclass
class SeparatorConfig:
    w_size: float = 1.5
    w_position: float = 1.0
    w_motion: float = 1.5
    w_field: float = 2.0
    w_density: float = 1.0
    w_isolation: float = 0.4
    bias: float = -1.5

    spectator_top_band_ratio: float = 0.12
    player_min_bbox_area_ratio: float = 0.003
    player_max_bbox_area_ratio: float = 0.65
    flow_min_magnitude: float = 0.4
    flow_target_magnitude: float = 2.5

    enable_field: bool = True
    field_lower_band_ratio: float = 0.3
    field_min_pixel_ratio: float = 0.06
    field_dilate_iter: int = 2

    density_radius_norm: float = 0.15
    density_max_neighbors: int = 8

    is_player_threshold: float = 0.45

    use_optical_flow: bool = True


@dataclass
class FieldMask:
    mask: np.ndarray
    coverage: float
    dominant_bgr: Tuple[int, int, int]
    bbox: Optional[Tuple[int, int, int, int]] = None


class FieldSegmenter:

    def __init__(self, cfg: SeparatorConfig) -> None:
        self.cfg = cfg

    def segment(self, image_bgr: np.ndarray) -> Optional[FieldMask]:
        if not self.cfg.enable_field:
            return None
        import cv2
        h, w = image_bgr.shape[:2]
        if h < 30 or w < 30:
            return None
        y0 = int(h * self.cfg.field_lower_band_ratio)
        band = image_bgr[y0:h]
        if band.size == 0:
            return None

        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        sat = hsv[..., 1]; val = hsv[..., 2]
        valid = (sat > 40) & (val > 40) & (val < 230)
        if valid.sum() < 200:
            valid = (val > 80) & (val < 240)
            if valid.sum() < 200:
                return None

        hue = hsv[..., 0][valid]
        hist, _ = np.histogram(hue, bins=18, range=(0, 180))
        if hist.sum() == 0:
            return None
        peak = int(np.argmax(hist))
        lo = max(0, peak - 1) * 10
        hi = min(17, peak + 1) * 10 + 10
        mask = np.zeros((h, w), dtype=np.uint8)
        sub_mask = ((hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) &
                    (hsv[..., 1] > 30) & (hsv[..., 2] > 40))
        mask[y0:h][sub_mask] = 255

        if hist[peak] / max(1, valid.sum()) < 0.35:
            low_sat = (hsv[..., 1] < 35) & (hsv[..., 2] > 110)
            mask[y0:h][low_sat] = 255

        if self.cfg.field_dilate_iter > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel,
                                     iterations=self.cfg.field_dilate_iter)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        coverage = float(mask[y0:h].mean()) / 255.0
        if coverage < self.cfg.field_min_pixel_ratio:
            return None

        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            return None
        bx1 = int(xs.min()); by1 = int(ys.min())
        bx2 = int(xs.max()); by2 = int(ys.max())

        idx = np.random.RandomState(0).choice(len(ys), size=min(2000, len(ys)),
                                               replace=False)
        sample = image_bgr[ys[idx], xs[idx]]
        dom = tuple(int(c) for c in sample.mean(axis=0))

        return FieldMask(mask=mask, coverage=coverage,
                         dominant_bgr=dom, bbox=(bx1, by1, bx2, by2))


class PlayerSpectatorSeparator:
    def __init__(self, cfg: SeparatorConfig | None = None) -> None:
        self.cfg = cfg or SeparatorConfig()

    def classify(
        self,
        persons: Sequence[PersonBox],
        frame_shape_hw: Tuple[int, int],
        flow_magnitude: Optional[np.ndarray] = None,
        field_mask: Optional[np.ndarray] = None,
    ) -> List[PersonBox]:
        h, w = frame_shape_hw
        if not persons:
            return []
        frame_area = float(h * w)

        centers = np.array(
            [(0.5 * (p.bbox[0] + p.bbox[2]) / w,
              0.5 * (p.bbox[1] + p.bbox[3]) / h) for p in persons],
            dtype=np.float32,
        )

        out: List[PersonBox] = []
        for i, p in enumerate(persons):
            x1, y1, x2, y2 = p.bbox
            bw = max(1, x2 - x1); bh = max(1, y2 - y1)
            area = bw * bh
            area_ratio = area / frame_area
            cx_norm = 0.5 * (x1 + x2) / max(1, w)
            cy_norm = 0.5 * (y1 + y2) / max(1, h)

            if area_ratio < self.cfg.player_min_bbox_area_ratio:
                s_size = 0.0
            elif area_ratio > self.cfg.player_max_bbox_area_ratio:
                s_size = 0.4
            else:
                s_size = float(np.exp(-((area_ratio - 0.05) ** 2) / (2 * 0.06 ** 2)))

            if cy_norm < self.cfg.spectator_top_band_ratio:
                s_position = 0.0
            else:
                s_position = float(np.exp(-((cy_norm - 0.65) ** 2) / (2 * 0.25 ** 2)))

            s_motion = 0.5
            mean_flow = 0.0
            if (self.cfg.use_optical_flow
                    and flow_magnitude is not None
                    and flow_magnitude.size > 0):
                xs = max(0, int(x1)); ys = max(0, int(y1))
                xe = min(flow_magnitude.shape[1], int(x2))
                ye = min(flow_magnitude.shape[0], int(y2))
                if xe > xs and ye > ys:
                    region = flow_magnitude[ys:ye, xs:xe]
                    mean_flow = float(region.mean()) if region.size > 0 else 0.0
                    s_motion = float(np.clip(
                        (mean_flow - self.cfg.flow_min_magnitude) /
                        max(1e-6, self.cfg.flow_target_magnitude - self.cfg.flow_min_magnitude),
                        0.0, 1.0
                    ))

            s_field = 0.5
            on_field_ratio = 0.0
            if field_mask is not None and field_mask.size > 0:
                foot_y1 = max(0, int(y2 - bh * 0.25))
                foot_y2 = min(field_mask.shape[0], int(y2 + bh * 0.05))
                foot_x1 = max(0, int(x1 + bw * 0.1))
                foot_x2 = min(field_mask.shape[1], int(x2 - bw * 0.1))
                if foot_x2 > foot_x1 and foot_y2 > foot_y1:
                    foot_region = field_mask[foot_y1:foot_y2, foot_x1:foot_x2]
                    if foot_region.size > 0:
                        on_field_ratio = float((foot_region > 0).mean())
                        s_field = on_field_ratio

            r = self.cfg.density_radius_norm
            if len(centers) > 1:
                d = np.linalg.norm(centers - centers[i], axis=1)
                neighbors = int(((d > 0) & (d < r)).sum())
                s_density = float(np.clip(
                    1.0 - neighbors / max(1, self.cfg.density_max_neighbors),
                    0.0, 1.0
                ))
            else:
                s_density = 1.0

            ar = bw / bh
            s_isolation = float(np.exp(-((ar - 0.4) ** 2) / (2 * 0.25 ** 2)))

            logit = (
                self.cfg.w_size * (s_size - 0.5)
                + self.cfg.w_position * (s_position - 0.5)
                + self.cfg.w_motion * (s_motion - 0.5)
                + self.cfg.w_field * (s_field - 0.5)
                + self.cfg.w_density * (s_density - 0.5)
                + self.cfg.w_isolation * (s_isolation - 0.5)
                + self.cfg.bias
            )
            score = float(1.0 / (1.0 + np.exp(-logit * 2.0)))

            out.append(
                PersonBox(
                    bbox=p.bbox,
                    confidence=p.confidence,
                    is_player=score >= self.cfg.is_player_threshold,
                    track_id=p.track_id,
                    player_score=score,
                    score_breakdown={
                        "size": round(s_size, 3),
                        "position": round(s_position, 3),
                        "motion": round(s_motion, 3),
                        "field": round(s_field, 3),
                        "density": round(s_density, 3),
                        "isolation": round(s_isolation, 3),
                    },
                    flow_mag=mean_flow,
                    on_field_ratio=on_field_ratio,
                )
            )
        return out


class OpticalFlowEstimator:

    def __init__(self) -> None:
        self._prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None

    def magnitude(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        import cv2
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        ds_w, ds_h = 320, 180
        small = cv2.resize(gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
        if self._prev_gray is None or self._prev_gray.shape != small.shape:
            self._prev_gray = small
            return None
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, small, None,
            pyr_scale=0.5, levels=2, winsize=15,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )
        self._prev_gray = small
        mag = np.linalg.norm(flow, axis=2)
        upscaled = cv2.resize(mag, (image_bgr.shape[1], image_bgr.shape[0]),
                              interpolation=cv2.INTER_LINEAR)
        return upscaled
