from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .types import (
    AggregatedSignals,
    DemographicResult,
    PipelineResult,
    Prediction,
    SportClassProb,
)


@dataclass
class FusionConfig:
    sport_classes: Sequence[str] = ()
    use_audio: bool = True
    use_face: bool = True
    use_pose: bool = True
    use_zero_shot: bool = True
    visual_weight: float = 1.0
    audio_weight: float = 0.5
    pose_weight: float = 0.6
    face_weight: float = 1.2
    zero_shot_weight: float = 0.7
    uncertain_threshold: float = 0.50
    insufficient_data_min_frames: int = 8


SOURCE_WEIGHT_MAP = {
    "zero_shot": "zero_shot_weight",
    "sport_clf_light": "visual_weight",
    "sport_clf_heavy": "visual_weight",
    "scene_probe": "visual_weight",
    "heuristic": "visual_weight",
}


class Fusion:
    def __init__(self, cfg: FusionConfig) -> None:
        self.cfg = cfg
        self.sport_classes = list(cfg.sport_classes)
        if not self.sport_classes:
            raise ValueError("FusionConfig.sport_classes must be set")

    # -----------------------------
    # Sport
    # -----------------------------
    def fuse_sport(
        self,
        per_source_probs: Dict[str, Dict[str, float]],
        audio_priors: Optional[Dict[str, float]] = None,
    ) -> Prediction:
        """Weighted log-prob averaging across sources, then optional audio prior."""
        if not per_source_probs:
            uniform = 1.0 / len(self.sport_classes)
            return Prediction(label="uncertain", confidence=uniform,
                              probs={c: uniform for c in self.sport_classes})

        log_acc = np.zeros(len(self.sport_classes), dtype=np.float64)
        weight_total = 0.0
        for source, probs in per_source_probs.items():
            attr = SOURCE_WEIGHT_MAP.get(source, "visual_weight")
            w = float(getattr(self.cfg, attr, 1.0))
            if source == "zero_shot" and not self.cfg.use_zero_shot:
                continue
            if w <= 0:
                continue
            arr = np.array([probs.get(c, 0.0) for c in self.sport_classes], dtype=np.float64)
            arr = np.clip(arr, 1e-9, 1.0)
            arr = arr / arr.sum()
            log_acc += w * np.log(arr)
            weight_total += w

        if weight_total == 0:
            uniform = 1.0 / len(self.sport_classes)
            return Prediction(label="uncertain", confidence=uniform,
                              probs={c: uniform for c in self.sport_classes})

        avg_log = log_acc / weight_total
        # Stable softmax of averaged log probs
        avg_log -= avg_log.max()
        exp = np.exp(avg_log)
        fused = exp / exp.sum()

        if self.cfg.use_audio and audio_priors:
            mult = np.array([audio_priors.get(c, 1.0) for c in self.sport_classes], dtype=np.float64)
            mult = np.clip(mult, 0.5, 2.0)
            fused = fused * mult
            fused = fused / fused.sum()

        idx = int(np.argmax(fused))
        label = self.sport_classes[idx]
        conf = float(fused[idx])
        if conf < self.cfg.uncertain_threshold:
            label = "uncertain"
        return Prediction(
            label=label,
            confidence=conf,
            probs={c: float(fused[i]) for i, c in enumerate(self.sport_classes)},
        )

    # -----------------------------
    # Gender / Age
    # -----------------------------
    def fuse_gender(
        self,
        face: Optional[DemographicResult],
        pose_probs: Optional[Dict[str, float]] = None,
    ) -> Prediction:
        sources: List[Dict[str, float]] = []
        weights: List[float] = []

        if self.cfg.use_face and face is not None and face.source.startswith("face_") and face.gender_confidence > 0:
            face_probs = self._three_way_from_label(face.gender, face.gender_confidence,
                                                    classes=("male", "female", "mixed"))
            sources.append(face_probs); weights.append(self.cfg.face_weight)

        if self.cfg.use_pose and pose_probs:
            sources.append(pose_probs); weights.append(self.cfg.pose_weight)

        if not sources:
            return Prediction(label="uncertain", confidence=0.0,
                              probs={"male": 0.5, "female": 0.5, "mixed": 0.0})

        return self._weighted_categorical(sources, weights, ("male", "female", "mixed"))

    def fuse_age(
        self,
        face: Optional[DemographicResult],
        pose_probs: Optional[Dict[str, float]] = None,
    ) -> Prediction:
        sources: List[Dict[str, float]] = []
        weights: List[float] = []

        if self.cfg.use_face and face is not None and face.source.startswith("face_") and face.age_confidence > 0:
            face_probs = self._three_way_from_label(face.age_group, face.age_confidence,
                                                    classes=("youth", "adult"))
            sources.append(face_probs); weights.append(self.cfg.face_weight)

        if self.cfg.use_pose and pose_probs:
            sources.append(pose_probs); weights.append(self.cfg.pose_weight)

        if not sources:
            return Prediction(label="uncertain", confidence=0.0,
                              probs={"youth": 0.5, "adult": 0.5})

        return self._weighted_categorical(sources, weights, ("youth", "adult"))

    # -----------------------------
    # Helpers
    # -----------------------------
    @staticmethod
    def _three_way_from_label(label: str, conf: float, classes: Sequence[str]) -> Dict[str, float]:
        n = len(classes)
        if label not in classes:
            return {c: 1.0 / n for c in classes}
        rest = (1.0 - conf) / max(1, (n - 1))
        return {c: (conf if c == label else rest) for c in classes}

    @staticmethod
    def _weighted_categorical(
        sources: Sequence[Dict[str, float]],
        weights: Sequence[float],
        classes: Sequence[str],
    ) -> Prediction:
        log_acc = np.zeros(len(classes), dtype=np.float64)
        wt = 0.0
        for s, w in zip(sources, weights):
            if w <= 0:
                continue
            arr = np.array([s.get(c, 1e-6) for c in classes], dtype=np.float64)
            arr = np.clip(arr, 1e-9, 1.0)
            arr = arr / arr.sum()
            log_acc += w * np.log(arr)
            wt += w
        if wt == 0:
            uniform = 1.0 / len(classes)
            return Prediction(label="uncertain", confidence=uniform,
                              probs={c: uniform for c in classes})
        avg_log = log_acc / wt
        avg_log -= avg_log.max()
        exp = np.exp(avg_log)
        probs = exp / exp.sum()
        idx = int(np.argmax(probs))
        label = classes[idx]
        conf = float(probs[idx])
        if conf < 0.55:
            label = "uncertain"
        return Prediction(label=label, confidence=conf,
                          probs={c: float(probs[i]) for i, c in enumerate(classes)})

    def assemble_result(
        self,
        sport: Prediction,
        gender: Prediction,
        age_group: Prediction,
        signals: AggregatedSignals,
        timing: Dict[str, float],
        cascade_stage: int,
        sources_used: Sequence[str],
    ) -> PipelineResult:
        flags: Dict[str, object] = {}
        if signals.n_valid_frames < self.cfg.insufficient_data_min_frames:
            flags["insufficient_data"] = True
        if signals.quality_ratio < 0.3:
            flags["low_quality"] = True
        if signals.face_demographics is None:
            flags["no_face"] = True
        flags["n_valid_frames"] = signals.n_valid_frames
        flags["n_total_sampled"] = signals.n_total_sampled
        flags["quality_ratio"] = round(float(signals.quality_ratio), 3)

        return PipelineResult(
            sport=sport,
            gender=gender,
            age_group=age_group,
            flags=flags,
            timing=timing,
            cascade_stage=cascade_stage,
            sources_used=list(sources_used),
        )
