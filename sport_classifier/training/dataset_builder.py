from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config_loader import build_cascade_config, load_yaml
from ..pipeline.cascade import SportVideoCascade
from ..pipeline.pose_extractor import aggregate_clip_features
from ..pipeline.scene_embed import SceneEmbedConfig, SceneEmbedder
from ..pipeline.sampler import AdaptiveFrameSampler, SamplerState
from ..pipeline.quality_gate import QualityGate, QualityGateConfig
from ..pipeline.detector import DetectorConfig, PersonDetector
from ..pipeline.separator import (
    OpticalFlowEstimator, PlayerSpectatorSeparator, SeparatorConfig
)
from ..pipeline.pose_extractor import PoseConfig, PoseExtractor


VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser("dataset_builder")
    p.add_argument("--videos-root", required=True, type=str)
    p.add_argument("--out", required=True, type=str, help="Output .npz path")
    p.add_argument("--layout", choices=["class_dirs", "manifest"], default="class_dirs")
    p.add_argument("--manifest", type=str, default=None)
    p.add_argument("--config", type=str,
                   default=str(Path(__file__).parents[1] / "configs" / "tier3_cpu.yaml"))
    p.add_argument("--max-frames-per-clip", type=int, default=12,
                   help="Cap frames per clip during feature extraction")
    p.add_argument("--use-scene-embed", action="store_true",
                   help="Extract DINOv2 features (heavier)")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args(argv)


def collect_class_dirs(root: Path) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    for cls_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        for ext in VIDEO_EXTS:
            for v in sorted(cls_dir.rglob(f"*{ext}")):
                items.append((v, cls_dir.name))
    return items


def collect_manifest(manifest_path: Path) -> List[Tuple[Path, Dict[str, str]]]:
    out: List[Tuple[Path, Dict[str, str]]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = Path(row["video"])
            out.append((v, {k: row.get(k, "") for k in ("sport", "gender", "age_group")}))
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    yaml_cfg = load_yaml(args.config)

    sport_classes = list(yaml_cfg["sport_classes"])

    items: List[Tuple[Path, Dict[str, str]]] = []
    if args.layout == "class_dirs":
        for v, cls in collect_class_dirs(Path(args.videos_root)):
            items.append((v, {"sport": cls, "gender": "", "age_group": ""}))
    else:
        if args.manifest is None:
            print("--manifest is required for manifest layout", file=sys.stderr)
            return 2
        items = collect_manifest(Path(args.manifest))

    if args.limit:
        items = items[: args.limit]
    if not items:
        print("No videos found", file=sys.stderr)
        return 1

    # Reuse pieces of pipeline manually so we keep things simple
    qg = QualityGate(QualityGateConfig())
    det = PersonDetector(DetectorConfig(model="yolov8n.pt", device=yaml_cfg.get("device", "cpu")))
    sep = PlayerSpectatorSeparator(SeparatorConfig())
    pose = PoseExtractor(PoseConfig(model_complexity=0))
    scene = SceneEmbedder(SceneEmbedConfig(device=yaml_cfg.get("device", "cpu"))) if args.use_scene_embed else None

    scene_feats: List[np.ndarray] = []
    pose_feats: List[np.ndarray] = []
    sport_labels: List[str] = []
    gender_labels: List[str] = []
    age_labels: List[str] = []
    video_paths: List[str] = []

    for i, (v, meta) in enumerate(items):
        try:
            sampler = AdaptiveFrameSampler(
                str(v),
                base_fps=1.0,
                boost_fps=2.0,
                max_frames=args.max_frames_per_clip,
                early_stop_confidence=2.0,  # disable early stop
                early_stop_min_frames=10**6,
            )
            flow_est = OpticalFlowEstimator()
            valid_imgs = []
            per_frame_pose = []
            for fr in sampler.iter_frames(SamplerState()):
                sf = qg.assess(fr)
                if not sf.is_valid:
                    continue
                flow = None
                try:
                    flow = flow_est.magnitude(fr.image_bgr)
                except Exception:
                    pass
                persons = det.detect(fr.image_bgr)
                persons = sep.classify(persons, fr.image_bgr.shape[:2], flow_magnitude=flow)
                pf = pose.features_for_frame(fr.image_bgr, persons)
                if pf is not None:
                    per_frame_pose.append(pf)
                valid_imgs.append(fr.image_bgr)

            if not valid_imgs:
                print(f"[skip] {v}: no valid frames")
                continue

            scene_vec = None
            if scene is not None:
                feats = scene.encode_batch(valid_imgs)
                scene_vec = feats.mean(axis=0).astype(np.float32)
            else:
                scene_vec = np.zeros(0, dtype=np.float32)

            pose_vec = aggregate_clip_features(per_frame_pose) if per_frame_pose else np.zeros(0, dtype=np.float32)

            scene_feats.append(scene_vec)
            pose_feats.append(pose_vec if pose_vec is not None else np.zeros(0, dtype=np.float32))
            sport_labels.append(meta.get("sport", ""))
            gender_labels.append(meta.get("gender", ""))
            age_labels.append(meta.get("age_group", ""))
            video_paths.append(str(v))

            print(f"[{i+1}/{len(items)}] {v.name} sport={meta.get('sport','')} "
                  f"frames={len(valid_imgs)} pose_obs={len(per_frame_pose)}")

        except Exception as e:
            print(f"[err] {v}: {e}", file=sys.stderr)

    if not video_paths:
        print("No features extracted", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pad pose feats to common length (in case some are empty)
    pose_dim = max((p.shape[0] for p in pose_feats if p.size > 0), default=0)
    pose_arr = np.zeros((len(pose_feats), pose_dim), dtype=np.float32) if pose_dim > 0 else None
    if pose_arr is not None:
        for i, p in enumerate(pose_feats):
            if p.size == pose_dim:
                pose_arr[i] = p

    scene_dim = max((s.shape[0] for s in scene_feats if s.size > 0), default=0)
    scene_arr = np.zeros((len(scene_feats), scene_dim), dtype=np.float32) if scene_dim > 0 else None
    if scene_arr is not None:
        for i, s in enumerate(scene_feats):
            if s.size == scene_dim:
                scene_arr[i] = s

    np.savez_compressed(
        out_path,
        scene=scene_arr if scene_arr is not None else np.zeros((len(video_paths), 0), dtype=np.float32),
        pose=pose_arr if pose_arr is not None else np.zeros((len(video_paths), 0), dtype=np.float32),
        sport=np.array(sport_labels, dtype=object),
        gender=np.array(gender_labels, dtype=object),
        age_group=np.array(age_labels, dtype=object),
        video=np.array(video_paths, dtype=object),
        sport_classes=np.array(sport_classes, dtype=object),
    )
    print(f"saved {len(video_paths)} examples -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
