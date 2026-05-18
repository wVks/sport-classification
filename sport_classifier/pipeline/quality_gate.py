from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import Frame, SampledFrame


@dataclass
class QualityGateConfig:
    min_blur_variance: float = 80.0
    min_brightness: float = 15.0
    max_brightness: float = 240.0
    min_width: int = 320
    min_height: int = 180


class QualityGate:
    def __init__(self, cfg: QualityGateConfig | None = None) -> None:
        self.cfg = cfg or QualityGateConfig()

    def assess(self, frame: Frame) -> SampledFrame:
        img = frame.image_bgr
        h, w = img.shape[:2]

        if w < self.cfg.min_width or h < self.cfg.min_height:
            return SampledFrame(
                frame=frame,
                is_valid=False,
                quality_score=0.0,
                quality_reason=f"low_resolution({w}x{h})",
            )

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(gray.mean())
        if mean_brightness < self.cfg.min_brightness:
            return SampledFrame(
                frame=frame,
                is_valid=False,
                quality_score=0.1,
                quality_reason=f"too_dark({mean_brightness:.1f})",
            )
        if mean_brightness > self.cfg.max_brightness:
            return SampledFrame(
                frame=frame,
                is_valid=False,
                quality_score=0.1,
                quality_reason=f"too_bright({mean_brightness:.1f})",
            )

        # Laplacian variance is a robust cheap blur estimator.
        # We downscale to keep this constant-time across resolutions.
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var())
        if lap_var < self.cfg.min_blur_variance:
            return SampledFrame(
                frame=frame,
                is_valid=False,
                quality_score=lap_var / max(self.cfg.min_blur_variance, 1.0),
                quality_reason=f"blurry({lap_var:.1f})",
            )

        # Quality score in [0, 1]: combination of normalized blur and well-exposedness.
        blur_norm = min(1.0, lap_var / 400.0)
        brightness_norm = 1.0 - abs(mean_brightness - 128.0) / 128.0
        score = float(0.6 * blur_norm + 0.4 * max(0.0, brightness_norm))

        return SampledFrame(
            frame=frame,
            is_valid=True,
            quality_score=score,
            quality_reason="ok",
        )
