from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from .pipeline.audio_extractor import AudioConfig
from .pipeline.cascade import CascadeConfig
from .pipeline.detector import DetectorConfig
from .pipeline.face_extractor import FaceConfig
from .pipeline.fusion import FusionConfig
from .pipeline.pose_extractor import PoseConfig
from .pipeline.quality_gate import QualityGateConfig
from .pipeline.separator import SeparatorConfig
from .pipeline.zero_shot import ZeroShotConfig


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_cascade_config(yaml_cfg: Dict[str, Any]) -> CascadeConfig:
    sport_classes = list(yaml_cfg["sport_classes"])
    device = str(yaml_cfg.get("device", "cpu"))

    sampler_kwargs = {
        "base_fps": yaml_cfg["sampler"]["base_fps"],
        "boost_fps": yaml_cfg["sampler"]["boost_fps"],
        "max_frames": yaml_cfg["sampler"]["max_frames"],
        "early_stop_confidence": yaml_cfg["sampler"]["early_stop_confidence"],
        "early_stop_min_frames": yaml_cfg["sampler"]["early_stop_min_frames"],
        "boost_after_frames": yaml_cfg["sampler"]["boost_after_frames"],
        "boost_if_confidence_below": yaml_cfg["sampler"]["boost_if_confidence_below"],
    }

    quality_cfg = QualityGateConfig(**{k: v for k, v in yaml_cfg["quality_gate"].items()
                                       if k in QualityGateConfig.__dataclass_fields__})

    det_cfg_raw = yaml_cfg.get("detector", {})
    detector_cfg = DetectorConfig(
        model=det_cfg_raw.get("model", "yolov8n.pt"),
        imgsz=int(det_cfg_raw.get("imgsz", 480)),
        conf=float(det_cfg_raw.get("conf", 0.35)),
        iou=float(det_cfg_raw.get("iou", 0.5)),
        classes=tuple(det_cfg_raw.get("classes", [0])),
        device=device,
        tracker=det_cfg_raw.get("tracker", "bytetrack.yaml"),
        persist=bool(det_cfg_raw.get("persist", True)),
    )

    sep_cfg_raw = yaml_cfg.get("separator", {})
    separator_cfg = SeparatorConfig(
        w_size=float(sep_cfg_raw.get("w_size", 1.5)),
        w_position=float(sep_cfg_raw.get("w_position", 1.0)),
        w_motion=float(sep_cfg_raw.get("w_motion", 1.5)),
        w_field=float(sep_cfg_raw.get("w_field", 2.0)),
        w_density=float(sep_cfg_raw.get("w_density", 1.0)),
        w_isolation=float(sep_cfg_raw.get("w_isolation", 0.4)),
        bias=float(sep_cfg_raw.get("bias", -1.5)),
        spectator_top_band_ratio=float(sep_cfg_raw.get("spectator_top_band_ratio", 0.12)),
        player_min_bbox_area_ratio=float(sep_cfg_raw.get("player_min_bbox_area_ratio", 0.003)),
        player_max_bbox_area_ratio=float(sep_cfg_raw.get("player_max_bbox_area_ratio", 0.65)),
        flow_min_magnitude=float(sep_cfg_raw.get("flow_min_magnitude", 0.4)),
        flow_target_magnitude=float(sep_cfg_raw.get("flow_target_magnitude", 2.5)),
        enable_field=bool(sep_cfg_raw.get("enable_field", True)),
        field_lower_band_ratio=float(sep_cfg_raw.get("field_lower_band_ratio", 0.3)),
        field_min_pixel_ratio=float(sep_cfg_raw.get("field_min_pixel_ratio", 0.06)),
        field_dilate_iter=int(sep_cfg_raw.get("field_dilate_iter", 2)),
        density_radius_norm=float(sep_cfg_raw.get("density_radius_norm", 0.15)),
        density_max_neighbors=int(sep_cfg_raw.get("density_max_neighbors", 8)),
        is_player_threshold=float(sep_cfg_raw.get("is_player_threshold", 0.45)),
        use_optical_flow=bool(sep_cfg_raw.get("use_optical_flow", True)),
    )

    zs_cfg_raw = yaml_cfg.get("zero_shot", {})
    zero_shot_cfg = None
    if zs_cfg_raw.get("enabled", False):
        zero_shot_cfg = ZeroShotConfig(
            model=zs_cfg_raw.get("model", "ViT-B-32"),
            pretrained=zs_cfg_raw.get("pretrained", "laion2b_s34b_b79k"),
            prompt_templates=tuple(zs_cfg_raw.get("prompt_templates", [
                "a video of {sport} match",
            ])),
            device=device,
        )

    audio_cfg_raw = yaml_cfg.get("audio", {})
    audio_cfg = None
    if audio_cfg_raw.get("enabled", False):
        audio_cfg = AudioConfig(
            backend=audio_cfg_raw.get("backend", "librosa_features"),
            sample_rate=int(audio_cfg_raw.get("sample_rate", 16000)),
        )

    pose_cfg_raw = yaml_cfg.get("pose", {})
    pose_cfg = None
    if pose_cfg_raw.get("enabled", False):
        pose_cfg = PoseConfig(
            model_complexity=int(pose_cfg_raw.get("model_complexity", 0)),
            min_detection_confidence=float(pose_cfg_raw.get("min_detection_confidence", 0.5)),
        )

    face_cfg_raw = yaml_cfg.get("face", {})
    face_cfg = None
    if face_cfg_raw.get("enabled", False):
        face_cfg = FaceConfig(
            backend=face_cfg_raw.get("backend", "hf_fairface"),
            detector=face_cfg_raw.get("detector", "yunet"),
            yunet_model_path=face_cfg_raw.get(
                "yunet_model_path", "sport_classifier/models_cache/yunet_2023mar.onnx"
            ),
            min_face_size=int(face_cfg_raw.get("min_face_size", 24)),
            youth_age_threshold=int(face_cfg_raw.get("youth_age_threshold", 18)),
            use_player_crops=bool(face_cfg_raw.get("use_player_crops", True)),
            player_upper_body_ratio=float(face_cfg_raw.get("player_upper_body_ratio", 0.45)),
            player_crop_min_face_size=int(face_cfg_raw.get("player_crop_min_face_size", 96)),
            player_crop_padding=float(face_cfg_raw.get("player_crop_padding", 0.15)),
            skip_fullframe_when_players=bool(face_cfg_raw.get("skip_fullframe_when_players", True)),
            min_player_score_for_face=float(face_cfg_raw.get("min_player_score_for_face", 0.35)),
            device=device,
        )

    fusion_raw = yaml_cfg.get("fusion", {})
    output_raw = yaml_cfg.get("output", {})
    fusion_cfg = FusionConfig(
        sport_classes=tuple(sport_classes),
        use_audio=bool(fusion_raw.get("use_audio", True)),
        use_face=bool(fusion_raw.get("use_face", True)),
        use_pose=bool(fusion_raw.get("use_pose", True)),
        use_zero_shot=bool(fusion_raw.get("use_zero_shot", True)),
        visual_weight=float(fusion_raw.get("visual_weight", 1.0)),
        audio_weight=float(fusion_raw.get("audio_weight", 0.5)),
        pose_weight=float(fusion_raw.get("pose_weight", 0.6)),
        face_weight=float(fusion_raw.get("face_weight", 1.2)),
        zero_shot_weight=float(fusion_raw.get("zero_shot_weight", 0.7)),
        uncertain_threshold=float(output_raw.get("uncertain_threshold", 0.50)),
        insufficient_data_min_frames=int(output_raw.get("insufficient_data_min_frames", 8)),
    )

    cascade_raw = yaml_cfg.get("cascade", {})
    return CascadeConfig(
        sport_classes=sport_classes,
        device=device,
        sampler_kwargs=sampler_kwargs,
        quality_gate_cfg=quality_cfg,
        detector_cfg=detector_cfg,
        separator_cfg=separator_cfg,
        zero_shot_cfg=zero_shot_cfg,
        audio_cfg=audio_cfg,
        pose_cfg=pose_cfg,
        face_cfg=face_cfg,
        fusion_cfg=fusion_cfg,
        stage0_enabled=bool(cascade_raw.get("stage0_enabled", True)),
        stage1_enabled=bool(cascade_raw.get("stage1_enabled", True)),
        stage2_enabled=bool(cascade_raw.get("stage2_enabled", False)),
        stage1_confidence_threshold=float(cascade_raw.get("stage1_confidence_threshold", 0.80)),
        stage2_confidence_threshold=float(cascade_raw.get("stage2_confidence_threshold", 0.75)),
        use_optical_flow=bool(sep_cfg_raw.get("use_optical_flow", True)),
        use_tracking=bool(cascade_raw.get("use_tracking", True)),
        use_field_segmentation=bool(cascade_raw.get("use_field_segmentation", True)),
        use_field_crop_for_clip=bool(cascade_raw.get("use_field_crop_for_clip", True)),
        target_min_track_score=float(cascade_raw.get("target_min_track_score", 0.30)),
        pose_on_targets_only=bool(cascade_raw.get("pose_on_targets_only", True)),
        viz_min_width=int(cascade_raw.get("viz_min_width", 1280)),
        prefetch_frames=bool(cascade_raw.get("prefetch_frames", True)),
    )
