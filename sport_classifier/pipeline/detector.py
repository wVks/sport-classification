from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .types import PersonBox


@dataclass
class DetectorConfig:
    model: str = "yolov8n.pt"
    imgsz: int = 480
    conf: float = 0.35
    iou: float = 0.5
    classes: tuple = (0,)
    device: str = "cpu"
    tracker: Optional[str] = "bytetrack.yaml"
    persist: bool = True


class PersonDetector:
    def __init__(self, cfg: DetectorConfig | None = None) -> None:
        self.cfg = cfg or DetectorConfig()
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "ultralytics is required for PersonDetector. "
                "Install with `pip install ultralytics`."
            ) from e
        self._model = YOLO(self.cfg.model)

    def reset_tracker(self) -> None:
        if self._model is not None:
            try:
                if hasattr(self._model, "predictor") and self._model.predictor is not None:
                    if hasattr(self._model.predictor, "trackers"):
                        for t in self._model.predictor.trackers:
                            if hasattr(t, "reset"):
                                t.reset()
            except Exception:
                pass

    def detect(self, image_bgr: np.ndarray) -> List[PersonBox]:
        self._ensure_loaded()
        results = self._model.predict(
            source=image_bgr,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            classes=list(self.cfg.classes),
            device=self.cfg.device,
            verbose=False,
        )
        return self._to_person_boxes(results)

    def track(self, image_bgr: np.ndarray) -> List[PersonBox]:
        self._ensure_loaded()
        if self.cfg.tracker is None:
            return self.detect(image_bgr)
        results = self._model.track(
            source=image_bgr,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            classes=list(self.cfg.classes),
            device=self.cfg.device,
            tracker=self.cfg.tracker,
            persist=self.cfg.persist,
            verbose=False,
        )
        return self._to_person_boxes(results, with_track_ids=True)

    @staticmethod
    def _to_person_boxes(results, with_track_ids: bool = False) -> List[PersonBox]:
        if not results:
            return []
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        ids = None
        if with_track_ids and r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
        out: List[PersonBox] = []
        for i, ((x1, y1, x2, y2), c) in enumerate(zip(xyxy, confs)):
            tid = int(ids[i]) if ids is not None else None
            out.append(
                PersonBox(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=float(c),
                    track_id=tid,
                )
            )
        return out
