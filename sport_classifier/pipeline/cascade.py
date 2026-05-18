from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .audio_extractor import AudioConfig, AudioExtractor
from .detector import DetectorConfig, PersonDetector
from .face_extractor import (
    FaceConfig,
    FaceExtractor,
    aggregate_face_demographics,
)
from .fusion import Fusion, FusionConfig
from .pose_extractor import (
    PoseConfig,
    PoseExtractor,
    aggregate_clip_features,
)
from .quality_gate import QualityGate, QualityGateConfig
from .sampler import AdaptiveFrameSampler, SamplerState
from .separator import (
    FieldSegmenter,
    OpticalFlowEstimator,
    PlayerSpectatorSeparator,
    SeparatorConfig,
)
from .tracks import TrackRegistry, k_for_sport, union_bbox
from .types import (
    AggregatedSignals,
    DemographicResult,
    Frame,
    PersonBox,
    PerFrameSignals,
    PipelineResult,
    Prediction,
    SampledFrame,
    SportClassProb,
)
from .visualizer import FrameSnapshot, VideoWriter, render_frame
from .zero_shot import ZeroShotConfig, ZeroShotSportClassifier


@dataclass
class CascadeConfig:
    sport_classes: List[str]
    device: str = "cpu"
    sampler_kwargs: Dict[str, Any] = field(default_factory=dict)
    quality_gate_cfg: QualityGateConfig = field(default_factory=QualityGateConfig)
    detector_cfg: DetectorConfig = field(default_factory=DetectorConfig)
    separator_cfg: SeparatorConfig = field(default_factory=SeparatorConfig)
    zero_shot_cfg: Optional[ZeroShotConfig] = None
    audio_cfg: Optional[AudioConfig] = None
    pose_cfg: Optional[PoseConfig] = None
    face_cfg: Optional[FaceConfig] = None
    fusion_cfg: FusionConfig = field(default_factory=FusionConfig)
    stage0_enabled: bool = True
    stage1_enabled: bool = True
    stage2_enabled: bool = False
    stage1_confidence_threshold: float = 0.80
    stage2_confidence_threshold: float = 0.75
    use_optical_flow: bool = True
    use_detector_for_pose: bool = True
    use_tracking: bool = True
    use_field_segmentation: bool = True
    use_field_crop_for_clip: bool = True
    target_min_track_score: float = 0.30
    pose_on_targets_only: bool = True
    viz_min_width: int = 1280
    prefetch_frames: bool = True


class SportVideoCascade:
    def __init__(self, cfg: CascadeConfig) -> None:
        self.cfg = cfg
        self.sport_classes = list(cfg.sport_classes)

        self._zero_shot: Optional[ZeroShotSportClassifier] = None
        self._detector: Optional[PersonDetector] = None
        self._separator = PlayerSpectatorSeparator(cfg.separator_cfg)
        self._field_seg = FieldSegmenter(cfg.separator_cfg)
        self._quality = QualityGate(cfg.quality_gate_cfg)
        self._pose: Optional[PoseExtractor] = None
        self._face: Optional[FaceExtractor] = None
        self._audio: Optional[AudioExtractor] = None
        self._fusion = Fusion(cfg.fusion_cfg)

    def _get_zero_shot(self) -> Optional[ZeroShotSportClassifier]:
        if self.cfg.zero_shot_cfg is None:
            return None
        if self._zero_shot is None:
            self._zero_shot = ZeroShotSportClassifier(self.sport_classes, self.cfg.zero_shot_cfg)
        return self._zero_shot

    def _get_detector(self) -> Optional[PersonDetector]:
        if self.cfg.detector_cfg is None:
            return None
        if self._detector is None:
            self._detector = PersonDetector(self.cfg.detector_cfg)
        return self._detector

    def _get_pose(self) -> Optional[PoseExtractor]:
        if self.cfg.pose_cfg is None:
            return None
        if self._pose is None:
            self._pose = PoseExtractor(self.cfg.pose_cfg)
        return self._pose

    def _get_face(self) -> Optional[FaceExtractor]:
        if self.cfg.face_cfg is None:
            return None
        if self._face is None:
            self._face = FaceExtractor(self.cfg.face_cfg)
        return self._face

    def _get_audio(self) -> Optional[AudioExtractor]:
        if self.cfg.audio_cfg is None:
            return None
        if self._audio is None:
            self._audio = AudioExtractor(self.sport_classes, self.cfg.audio_cfg)
        return self._audio

    def run(self, video_path: str, viz_out: Optional[str] = None) -> PipelineResult:
        t_total = time.perf_counter()
        timing: Dict[str, float] = {}

        np.random.seed(0)
        try:
            import cv2 as _cv2
            _cv2.setRNGSeed(0)
        except Exception:
            pass

        audio_priors: Optional[Dict[str, float]] = None
        audio_extractor = self._get_audio()
        if audio_extractor is not None:
            t = time.perf_counter()
            try:
                audio_priors = audio_extractor.extract(video_path)
            except Exception:
                audio_priors = None
            timing["audio"] = time.perf_counter() - t

        sampler_kwargs = dict(self.cfg.sampler_kwargs)
        sampler = AdaptiveFrameSampler(video_path, **sampler_kwargs)
        state = SamplerState()
        per_frame_signals: List[PerFrameSignals] = []
        n_total_sampled = 0
        n_valid = 0

        flow_est = OpticalFlowEstimator() if self.cfg.use_optical_flow else None

        sport_running: Dict[str, np.ndarray] = {}
        sport_count: Dict[str, int] = {}

        zero_shot = self._get_zero_shot()
        detector = self._get_detector()
        pose_ext = self._get_pose()
        face_ext = self._get_face()

        if zero_shot is not None:
            try:
                zero_shot._ensure_loaded()
            except Exception:
                pass

        if detector is not None and self.cfg.use_tracking:
            detector.reset_tracker()

        n_classes = len(self.sport_classes)
        sources_used: List[str] = []
        track_registry = TrackRegistry()

        viz_records: List[Dict[str, Any]] = [] if viz_out else []

        t_loop = time.perf_counter()

        if self.cfg.prefetch_frames:
            frames_iter = list(sampler.iter_frames(state))
        else:
            frames_iter = sampler.iter_frames(state)

        for frame in frames_iter:
            n_total_sampled += 1
            sf = self._quality.assess(frame)
            if not sf.is_valid:
                if viz_out:
                    viz_records.append({"skipped": True, "frame": frame, "sf": sf})
                continue
            n_valid += 1

            sigs = PerFrameSignals(frame_index=frame.index,
                                    timestamp_sec=frame.timestamp_sec,
                                    quality_score=sf.quality_score)

            flow_mag = None
            if flow_est is not None:
                try:
                    flow_mag = flow_est.magnitude(frame.image_bgr)
                except Exception:
                    flow_mag = None
            if flow_mag is not None:
                sigs.flow_mean = float(flow_mag.mean())

            field_mask_obj = None
            if self.cfg.use_field_segmentation:
                try:
                    field_mask_obj = self._field_seg.segment(frame.image_bgr)
                except Exception:
                    field_mask_obj = None
            if field_mask_obj is not None:
                sigs.field_mask = field_mask_obj.mask
                sigs.field_color = field_mask_obj.dominant_bgr

            persons: List[PersonBox] = []
            if detector is not None:
                try:
                    if self.cfg.use_tracking:
                        persons = detector.track(frame.image_bgr)
                    else:
                        persons = detector.detect(frame.image_bgr)
                except Exception:
                    persons = []
                persons = self._separator.classify(
                    persons,
                    frame.image_bgr.shape[:2],
                    flow_magnitude=flow_mag,
                    field_mask=sigs.field_mask,
                )
                track_registry.update(persons, frame.image_bgr.shape[:2])
            sigs.persons = persons
            sigs.n_players = sum(1 for p in persons if p.is_player)
            sigs.n_spectators = sum(1 for p in persons if not p.is_player)

            field_crop_box = None
            if self.cfg.use_field_crop_for_clip:
                target_subset = [p for p in persons if p.player_score >= 0.45]
                fcb = union_bbox(target_subset, frame.image_bgr.shape[:2], pad_ratio=0.12)
                if fcb is None and field_mask_obj is not None and field_mask_obj.bbox is not None:
                    fcb = field_mask_obj.bbox
                field_crop_box = fcb
            sigs.field_crop_box = field_crop_box

            if zero_shot is not None:
                try:
                    zs = zero_shot.classify_frame(frame.image_bgr,
                                                   crop_box=field_crop_box)
                    sigs.sport_probs.append(zs)
                    self._accumulate_sport(sport_running, sport_count, zs, n_classes)
                    if "zero_shot" not in sources_used:
                        sources_used.append("zero_shot")
                    state.current_confidence = max(state.current_confidence * 0.7,
                                                    zs.confidence)
                    if zs.confidence >= sampler.early_stop_confidence:
                        state.confident_frame_count += 1
                    else:
                        state.confident_frame_count = max(0,
                                                            state.confident_frame_count - 1)
                except Exception:
                    pass

            target_persons = [p for p in persons if p.player_score >= 0.45]
            target_persons.sort(key=lambda p: -p.player_score)
            target_persons = target_persons[:6]

            if pose_ext is not None and target_persons:
                try:
                    feats = pose_ext.features_for_frame(frame.image_bgr,
                                                         target_persons)
                    sigs.pose_features = feats
                    if feats is not None and "pose" not in sources_used:
                        sources_used.append("pose")
                    for p in target_persons:
                        if p.track_id is not None:
                            track_registry.add_pose_visibility(p.track_id,
                                                                 p.player_score)
                except Exception:
                    pass

            pose_kp_per_pid: Dict[int, np.ndarray] = {}
            if viz_out and pose_ext is not None and target_persons:
                for p in target_persons[:4]:
                    if p.track_id is None:
                        continue
                    try:
                        kp = pose_ext.keypoints_for_bbox(frame.image_bgr, p.bbox)
                        if kp is not None:
                            pose_kp_per_pid[p.track_id] = kp
                    except Exception:
                        pass

            if face_ext is not None:
                try:
                    sigs.face_demographics = face_ext.extract_frame(
                        frame.image_bgr, players=target_persons or persons
                    )
                    if sigs.face_demographics is not None and "face" not in sources_used:
                        sources_used.append("face")
                    if (sigs.face_demographics is not None and
                            "per_face" in sigs.face_demographics.extra):
                        for f in sigs.face_demographics.extra["per_face"]:
                            sigs.face_boxes.append(tuple(f["box"]))
                            sigs.face_labels.append((
                                f.get("gender", "?"),
                                f.get("age_group", "?"),
                                float(f.get("gender_p", 0.0)),
                                float(f.get("age_p", 0.0)),
                            ))
                except Exception:
                    pass

            per_frame_signals.append(sigs)

            if viz_out:
                viz_records.append({
                    "skipped": False,
                    "frame": frame,
                    "sf": sf,
                    "persons": persons,
                    "field_mask": sigs.field_mask,
                    "field_crop_box": field_crop_box,
                    "pose_kp": pose_kp_per_pid,
                    "face_demo": sigs.face_demographics,
                    "n_total": n_total_sampled,
                    "n_valid": n_valid,
                    "cur_zs": (sigs.sport_probs[-1] if sigs.sport_probs else None),
                    "flow_mean": sigs.flow_mean,
                })

        timing["frame_loop"] = time.perf_counter() - t_loop

        per_source_avg: Dict[str, Dict[str, float]] = {}
        for source, arr in sport_running.items():
            n = max(1, sport_count[source])
            avg = arr / n
            avg = avg / max(avg.sum(), 1e-9)
            per_source_avg[source] = {c: float(avg[i]) for i, c in enumerate(self.sport_classes)}

        face_agg = aggregate_face_demographics([s.face_demographics for s in per_frame_signals])
        pose_agg = aggregate_clip_features(
            [s.pose_features for s in per_frame_signals if s.pose_features is not None]
        )

        quality_ratio = (n_valid / n_total_sampled) if n_total_sampled > 0 else 0.0
        agg = AggregatedSignals(
            n_valid_frames=n_valid,
            n_total_sampled=n_total_sampled,
            quality_ratio=quality_ratio,
            sport_probs_per_source=per_source_avg,
            pose_features_aggregated=pose_agg,
            face_demographics=face_agg,
            audio_probs=audio_priors,
        )

        sport_pred = self._fusion.fuse_sport(per_source_avg, audio_priors)

        cascade_stage = 1
        if (
            self.cfg.stage2_enabled
            and sport_pred.confidence < self.cfg.stage1_confidence_threshold
        ):
            heavy_probs = self._run_stage2(video_path, per_frame_signals)
            if heavy_probs is not None:
                per_source_avg["sport_clf_heavy"] = heavy_probs
                if "sport_clf_heavy" not in sources_used:
                    sources_used.append("sport_clf_heavy")
                sport_pred = self._fusion.fuse_sport(per_source_avg, audio_priors)
                cascade_stage = 2

        k_target = k_for_sport(sport_pred.label, default=8)
        target_ids = track_registry.top_k_ids(
            k_target,
            n_total_frames=track_registry.n_observed_frames(),
            min_score=self.cfg.target_min_track_score,
        )
        agg.extra["target_track_ids"] = target_ids
        agg.extra["k_target"] = k_target

        gender_pred = self._fusion.fuse_gender(face_agg, pose_probs=None)
        age_pred = self._fusion.fuse_age(face_agg, pose_probs=None)

        timing["total"] = time.perf_counter() - t_total

        result = self._fusion.assemble_result(
            sport=sport_pred,
            gender=gender_pred,
            age_group=age_pred,
            signals=agg,
            timing=timing,
            cascade_stage=cascade_stage,
            sources_used=sources_used,
        )

        result.flags["target_track_ids"] = target_ids
        result.flags["k_target"] = k_target
        result.flags["n_tracks_total"] = len(track_registry.tracks)
        if face_agg is not None:
            result.flags["face_n_frames"] = int(face_agg.extra.get("n_face_frames", 0))

        if viz_out and viz_records:
            t_viz = time.perf_counter()
            self._render_full_video(
                video_path, viz_out, viz_records,
                target_ids, sources_used, cascade_stage,
            )
            timing["viz"] = time.perf_counter() - t_viz

        if self._pose is not None:
            self._pose.close()
        return result

    def _accumulate_sport(
        self,
        running: Dict[str, np.ndarray],
        count: Dict[str, int],
        scp: SportClassProb,
        n_classes: int,
    ) -> None:
        arr = np.array([scp.probs.get(c, 0.0) for c in self.sport_classes], dtype=np.float64)
        if scp.source not in running:
            running[scp.source] = np.zeros(n_classes, dtype=np.float64)
            count[scp.source] = 0
        running[scp.source] += arr
        count[scp.source] += 1

    def _run_stage2(
        self,
        video_path: str,
        per_frame_signals: List[PerFrameSignals],
    ) -> Optional[Dict[str, float]]:
        return None

    def _render_full_video(
        self,
        in_path: str,
        out_path: str,
        viz_records: List[Dict[str, Any]],
        target_ids: List[int],
        sources_used: List[str],
        cascade_stage: int,
    ) -> None:
        import cv2
        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            return
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if native_fps <= 0 or native_fps > 240:
            native_fps = 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        processed: List[Dict[str, Any]] = []
        rejected: Dict[int, str] = {}
        for rec in viz_records:
            fr_idx = rec["frame"].index
            if rec.get("skipped"):
                rejected[fr_idx] = rec["sf"].quality_reason
            else:
                processed.append({
                    "frame_idx": fr_idx,
                    "rec": rec,
                    "cur_probs": np.array(
                        [rec["cur_zs"].probs.get(c, 0.0)
                         for c in self.sport_classes]
                    ) if rec.get("cur_zs") is not None
                    else np.zeros(len(self.sport_classes)),
                    "has_cur": rec.get("cur_zs") is not None,
                    "face_demo": rec.get("face_demo"),
                })
        processed.sort(key=lambda d: d["frame_idx"])
        proc_indices = [p["frame_idx"] for p in processed]

        cum_arrs: List[np.ndarray] = []
        cum_acc = np.zeros(len(self.sport_classes), dtype=np.float64)
        cum_n = 0
        running_gender: List[Tuple[str, float]] = []
        running_age: List[Tuple[str, float]] = []
        face_history: List[Any] = []
        from .face_extractor import aggregate_face_demographics
        for p in processed:
            if p["has_cur"]:
                cum_acc = cum_acc + p["cur_probs"]
                cum_n += 1
            avg = (cum_acc / max(1, cum_n))
            s = avg.sum()
            if s > 0:
                avg = avg / s
            cum_arrs.append(avg.copy())

            face_history.append(p["face_demo"])
            agg = aggregate_face_demographics(face_history)
            if agg is not None and agg.gender_confidence > 0:
                running_gender.append((agg.gender, float(agg.gender_confidence)))
            else:
                running_gender.append(("uncertain", 0.0))
            if agg is not None and agg.age_confidence > 0:
                running_age.append((agg.age_group, float(agg.age_confidence)))
            else:
                running_age.append(("uncertain", 0.0))

        writer = VideoWriter(out_path, fps=native_fps)
        try:
            frame_idx = -1
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_idx += 1
                t_sec = frame_idx / native_fps

                snap_idx = self._bisect_le(proc_indices, frame_idx)

                cum_pairs: List[Tuple[str, float]] = []
                cur_pairs: List[Tuple[str, float]] = []
                persons: List = []
                target_ids_local: List[int] = []
                field_mask = None
                field_crop_box = None
                pose_kp: Dict[int, np.ndarray] = {}
                faces_for_viz: List[Dict] = []
                qual_score = 0.0; flow_mean = 0.0
                n_valid_now = 0; n_total_now = 0
                gender_now = ("uncertain", 0.0)
                age_now = ("uncertain", 0.0)

                if snap_idx >= 0:
                    p = processed[snap_idx]
                    rec = p["rec"]
                    persons = rec["persons"]
                    target_ids_local = target_ids
                    field_mask = rec["field_mask"]
                    field_crop_box = rec["field_crop_box"]
                    pose_kp = rec["pose_kp"]
                    if p["face_demo"] is not None and "per_face" in p["face_demo"].extra:
                        faces_for_viz = p["face_demo"].extra["per_face"]
                    qual_score = rec["sf"].quality_score
                    flow_mean = float(rec.get("flow_mean", 0.0))
                    n_valid_now = rec["n_valid"]
                    n_total_now = rec["n_total"]
                    arr = cum_arrs[snap_idx]
                    cum_pairs = [(c, float(arr[i]))
                                 for i, c in enumerate(self.sport_classes)]
                    cum_pairs.sort(key=lambda kv: -kv[1])
                    if p["has_cur"]:
                        cur = p["cur_probs"]
                        cur_pairs = [(c, float(cur[i]))
                                     for i, c in enumerate(self.sport_classes)]
                        cur_pairs.sort(key=lambda kv: -kv[1])
                    gender_now = running_gender[snap_idx]
                    age_now = running_age[snap_idx]
                else:
                    cum_pairs = [(c, 0.0) for c in self.sport_classes]
                    cur_pairs = [(c, 0.0) for c in self.sport_classes]

                is_processed = (frame_idx in proc_indices)
                rejected_reason = rejected.get(frame_idx, "")

                snap = FrameSnapshot(
                    frame_idx=frame_idx,
                    timestamp_sec=t_sec,
                    image_bgr=frame_bgr,
                    persons=persons,
                    target_track_ids=target_ids_local,
                    field_mask=field_mask,
                    field_crop_box=field_crop_box,
                    pose_keypoints_per_person=pose_kp,
                    faces=faces_for_viz,
                    quality_score=qual_score,
                    flow_mean=flow_mean,
                    cum_sport_all=cum_pairs,
                    cur_sport_all=cur_pairs,
                    cum_gender=gender_now,
                    cum_age=age_now,
                    n_valid=n_valid_now,
                    n_total=n_total_now,
                    cascade_stage=cascade_stage,
                    sources_used=sources_used,
                    is_processed_frame=is_processed,
                    is_quality_rejected=bool(rejected_reason),
                    quality_reason=rejected_reason,
                )
                annotated = render_frame(snap, min_width=self.cfg.viz_min_width)
                writer.write(annotated)
        finally:
            cap.release()
            writer.close()

    @staticmethod
    def _bisect_le(sorted_xs: List[int], v: int) -> int:
        lo, hi = 0, len(sorted_xs) - 1
        ans = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if sorted_xs[mid] <= v:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return ans
