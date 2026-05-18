from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Frame:
    index: int
    timestamp_sec: float
    image_bgr: np.ndarray


@dataclass
class SampledFrame:
    frame: Frame
    is_valid: bool
    quality_score: float
    quality_reason: str = ""


@dataclass
class PersonBox:
    bbox: Tuple[int, int, int, int]
    confidence: float
    is_player: bool = True
    track_id: Optional[int] = None
    player_score: float = 0.5
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    flow_mag: float = 0.0
    on_field_ratio: float = 0.0
    is_target: bool = False


@dataclass
class SportClassProb:
    source: str
    probs: Dict[str, float]
    confidence: float


@dataclass
class DemographicResult:
    gender: str
    gender_confidence: float
    age_group: str
    age_confidence: float
    source: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PerFrameSignals:
    frame_index: int
    timestamp_sec: float
    persons: List[PersonBox] = field(default_factory=list)
    n_players: int = 0
    n_spectators: int = 0
    sport_probs: List[SportClassProb] = field(default_factory=list)
    pose_features: Optional[np.ndarray] = None
    face_demographics: Optional[DemographicResult] = None
    scene_embedding: Optional[np.ndarray] = None
    field_mask: Optional[np.ndarray] = None
    field_color: Optional[Tuple[int, int, int]] = None
    field_crop_box: Optional[Tuple[int, int, int, int]] = None
    quality_score: float = 0.0
    flow_mean: float = 0.0
    pose_keypoints: List[Optional[np.ndarray]] = field(default_factory=list)
    face_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    face_labels: List[Tuple[str, str, float, float]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AggregatedSignals:
    n_valid_frames: int
    n_total_sampled: int
    quality_ratio: float
    sport_probs_per_source: Dict[str, Dict[str, float]] = field(default_factory=dict)
    pose_features_aggregated: Optional[np.ndarray] = None
    face_demographics: Optional[DemographicResult] = None
    audio_probs: Optional[Dict[str, float]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    label: str
    confidence: float
    probs: Dict[str, float] = field(default_factory=dict)


@dataclass
class PipelineResult:
    sport: Prediction
    gender: Prediction
    age_group: Prediction
    flags: Dict[str, Any] = field(default_factory=dict)
    timing: Dict[str, float] = field(default_factory=dict)
    cascade_stage: int = 0
    sources_used: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sport": {
                "label": self.sport.label,
                "confidence": round(float(self.sport.confidence), 4),
                "probs": {k: round(float(v), 4) for k, v in self.sport.probs.items()},
            },
            "gender": {
                "label": self.gender.label,
                "confidence": round(float(self.gender.confidence), 4),
                "probs": {k: round(float(v), 4) for k, v in self.gender.probs.items()},
            },
            "age_group": {
                "label": self.age_group.label,
                "confidence": round(float(self.age_group.confidence), 4),
                "probs": {k: round(float(v), 4) for k, v in self.age_group.probs.items()},
            },
            "flags": self.flags,
            "timing_ms": {k: round(float(v) * 1000.0, 1) for k, v in self.timing.items()},
            "cascade_stage": self.cascade_stage,
            "sources_used": self.sources_used,
        }
