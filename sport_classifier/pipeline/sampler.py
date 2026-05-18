from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np

from .types import Frame


@dataclass
class SamplerState:
    current_confidence: float = 0.0
    confident_frame_count: int = 0
    request_boost: bool = False
    request_stop: bool = False


class AdaptiveFrameSampler:

    def __init__(
        self,
        video_path: str,
        base_fps: float = 1.0,
        boost_fps: float = 2.0,
        max_frames: int = 60,
        early_stop_confidence: float = 0.92,
        early_stop_min_frames: int = 20,
        boost_after_frames: int = 10,
        boost_if_confidence_below: float = 0.85,
    ) -> None:
        self.video_path = video_path
        self.base_fps = float(base_fps)
        self.boost_fps = float(boost_fps)
        self.max_frames = int(max_frames)
        self.early_stop_confidence = float(early_stop_confidence)
        self.early_stop_min_frames = int(early_stop_min_frames)
        self.boost_after_frames = int(boost_after_frames)
        self.boost_if_confidence_below = float(boost_if_confidence_below)

        self._cap: Optional[cv2.VideoCapture] = None
        self._video_fps: float = 0.0
        self._n_video_frames: int = 0
        self._duration_sec: float = 0.0

    def _open(self) -> None:
        self._cap = cv2.VideoCapture(self.video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        self._video_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._n_video_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if self._video_fps > 0 and self._n_video_frames > 0:
            self._duration_sec = self._n_video_frames / self._video_fps
        else:
            self._duration_sec = 0.0

    @property
    def video_fps(self) -> float:
        return self._video_fps

    @property
    def duration_sec(self) -> float:
        return self._duration_sec

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def iter_frames(self, state: Optional[SamplerState] = None) -> Iterator[Frame]:
        """Yield Frame objects according to adaptive sampling policy."""
        if state is None:
            state = SamplerState()

        self._open()
        try:
            yielded = 0
            target_fps = self.base_fps
            video_fps = self._video_fps if self._video_fps > 0 else 30.0

            stride = max(1, int(round(video_fps / max(target_fps, 1e-6))))
            next_frame_idx = 0
            decoded_idx = -1

            while True:
                if state.request_stop:
                    break
                if yielded >= self.max_frames:
                    break

                if (
                    yielded >= self.boost_after_frames
                    and state.current_confidence < self.boost_if_confidence_below
                ) or state.request_boost:
                    target_fps = self.boost_fps
                    new_stride = max(1, int(round(video_fps / max(target_fps, 1e-6))))
                    stride = min(stride, new_stride)

                if (
                    state.confident_frame_count >= self.early_stop_min_frames
                    and state.current_confidence >= self.early_stop_confidence
                ):
                    break

                while decoded_idx + 1 < next_frame_idx:
                    grabbed = self._cap.grab()
                    if not grabbed:
                        return
                    decoded_idx += 1

                ok, img = self._cap.read()
                if not ok:
                    return
                decoded_idx += 1

                ts = decoded_idx / video_fps if video_fps > 0 else 0.0
                yield Frame(index=decoded_idx, timestamp_sec=ts, image_bgr=img)
                yielded += 1

                next_frame_idx = decoded_idx + stride
        finally:
            self._close()
