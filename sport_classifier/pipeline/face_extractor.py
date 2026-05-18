from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .types import DemographicResult, PersonBox


YUNET_DEFAULT_PATH = Path("sport_classifier/models_cache/yunet_2023mar.onnx")


@dataclass
class FaceConfig:
    backend: str = "hf_fairface"  # mediapipe | insightface | hf_fairface
    detector: str = "yunet"  # yunet | mediapipe | opencv_haar
    yunet_model_path: str = str(YUNET_DEFAULT_PATH)
    min_face_size: int = 24
    youth_age_threshold: int = 18
    device: str = "cpu"
    # Player-aware face detection
    use_player_crops: bool = True
    player_upper_body_ratio: float = 0.45  # take top X% of player bbox
    player_crop_min_face_size: int = 96    # upscale crop so short side >= this
    player_crop_padding: float = 0.15      # pad bbox before cropping
    # When player crops are available, skip full-frame pass (avoids spectators)
    skip_fullframe_when_players: bool = True
    # Minimum player_score for a player to contribute faces
    min_player_score_for_face: float = 0.35


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


class _YuNetDetector:
    def __init__(self, model_path: str, score_threshold: float = 0.6) -> None:
        import cv2
        if not Path(model_path).exists():
            raise RuntimeError(f"YuNet model not found at {model_path}. "
                               "Download from opencv_zoo to enable.")
        self._cv2 = cv2
        self._score_threshold = score_threshold
        self._det = cv2.FaceDetectorYN_create(
            model_path, "", (320, 320),
            score_threshold=score_threshold,
            nms_threshold=0.3,
            top_k=50,
        )

    def detect(self, image_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        h, w = image_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return []
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(image_bgr)
        if faces is None:
            return []
        boxes = []
        for row in faces:
            x, y, ww, hh = row[:4]
            boxes.append((int(x), int(y), int(x + ww), int(y + hh)))
        return boxes


class _MediaPipeDetector:
    def __init__(self) -> None:
        import mediapipe as mp
        self._det = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )

    def detect(self, image_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        import cv2
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._det.process(rgb)
        if not result.detections:
            return []
        out = []
        for d in result.detections:
            box = d.location_data.relative_bounding_box
            x1 = max(0, int(box.xmin * w))
            y1 = max(0, int(box.ymin * h))
            x2 = min(w, int((box.xmin + box.width) * w))
            y2 = min(h, int((box.ymin + box.height) * h))
            out.append((x1, y1, x2, y2))
        return out


class _HaarDetector:
    def __init__(self) -> None:
        import cv2
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._det = cv2.CascadeClassifier(cascade_path)

    def detect(self, image_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        import cv2
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        found = self._det.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24)
        )
        return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in found]


def _build_detector(name: str, yunet_path: str):
    name = (name or "").lower()
    if name == "yunet":
        try:
            return _YuNetDetector(yunet_path)
        except Exception:
            pass
    if name in ("mediapipe", ""):
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions"):
                return _MediaPipeDetector()
        except Exception:
            pass
    return _HaarDetector()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _upscale_to_min_size(image_bgr: np.ndarray, min_short_side: int) -> np.ndarray:
    import cv2
    h, w = image_bgr.shape[:2]
    short = min(h, w)
    if short <= 0:
        return image_bgr
    if short >= min_short_side:
        return image_bgr
    scale = min_short_side / short
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def _player_upper_body_crops(
    image_bgr: np.ndarray,
    players: Sequence[PersonBox],
    cfg: FaceConfig,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], float, float]]:
    """For each player bbox return (upscaled_crop_bgr, original_bbox, scale, player_score)."""
    h, w = image_bgr.shape[:2]
    out: List[Tuple[np.ndarray, Tuple[int, int, int, int], float, float]] = []
    for p in players:
        if p.player_score < cfg.min_player_score_for_face:
            continue
        x1, y1, x2, y2 = p.bbox
        bw = max(1, x2 - x1); bh = max(1, y2 - y1)
        if bw < 24 or bh < 48:
            continue
        upper_h = int(round(bh * cfg.player_upper_body_ratio))
        ux1 = x1; uy1 = y1
        ux2 = x2; uy2 = y1 + upper_h
        pad_w = int(round((ux2 - ux1) * cfg.player_crop_padding))
        pad_h = int(round((uy2 - uy1) * cfg.player_crop_padding))
        ux1 = max(0, ux1 - pad_w); uy1 = max(0, uy1 - pad_h)
        ux2 = min(w, ux2 + pad_w); uy2 = min(h, uy2 + pad_h)
        if ux2 - ux1 < 16 or uy2 - uy1 < 16:
            continue
        crop = image_bgr[uy1:uy2, ux1:ux2]
        crop_up = _upscale_to_min_size(crop, cfg.player_crop_min_face_size * 2)
        scale = crop_up.shape[0] / max(1, crop.shape[0])
        out.append((crop_up, (ux1, uy1, ux2, uy2), scale, float(p.player_score)))
    return out


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------


class FaceExtractor:
    def __init__(self, cfg: FaceConfig | None = None) -> None:
        self.cfg = cfg or FaceConfig()
        self._backend = None
        self._detector = None  # face detector instance

    # ------------------ loading ------------------
    def _ensure_loaded(self) -> None:
        if self._backend is not None:
            return
        self._detector = _build_detector(self.cfg.detector, self.cfg.yunet_model_path)
        if self.cfg.backend == "insightface":
            from insightface.app import FaceAnalysis  # type: ignore
            ctx = 0 if self.cfg.device != "cpu" else -1
            app = FaceAnalysis(name="buffalo_l", providers=(
                ["CPUExecutionProvider"] if ctx == -1 else ["CUDAExecutionProvider"]
            ))
            app.prepare(ctx_id=ctx, det_size=(640, 640))
            self._backend = ("insightface", {"app": app})
        elif self.cfg.backend == "hf_fairface":
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            gender_processor = AutoImageProcessor.from_pretrained(
                "dima806/fairface_gender_image_detection"
            )
            gender_model = AutoModelForImageClassification.from_pretrained(
                "dima806/fairface_gender_image_detection"
            ).to(self.cfg.device).eval()
            age_processor = AutoImageProcessor.from_pretrained(
                "dima806/fairface_age_image_detection"
            )
            age_model = AutoModelForImageClassification.from_pretrained(
                "dima806/fairface_age_image_detection"
            ).to(self.cfg.device).eval()
            self._backend = ("hf_fairface", {
                "torch": torch,
                "gender_processor": gender_processor,
                "gender_model": gender_model,
                "age_processor": age_processor,
                "age_model": age_model,
            })
        else:
            self._backend = ("presence_only", {})

    # ------------------ public API ------------------
    def extract_frame(
        self,
        image_bgr: np.ndarray,
        players: Optional[Sequence[PersonBox]] = None,
    ) -> Optional[DemographicResult]:
        """Returns face-aggregated DemographicResult or None.

        If `players` is provided and use_player_crops=True, also runs face
        detection on per-player upper-body crops, which is essential for sports
        broadcast footage. Each face carries a per-face weight equal to the
        owning player's player_score, so spectator faces (if any leak in)
        contribute almost nothing.
        """
        self._ensure_loaded()

        crops_with_meta = self._collect_face_crops(image_bgr, players)
        if not crops_with_meta:
            return None

        kind, bundle = self._backend
        if kind == "insightface":
            return self._classify_insightface(crops_with_meta, bundle)
        if kind == "hf_fairface":
            return self._classify_hf_fairface(crops_with_meta, bundle)
        return DemographicResult(
            gender="uncertain", gender_confidence=0.0,
            age_group="uncertain", age_confidence=0.0,
            source="face_presence_only",
            extra={"n_faces": len(crops_with_meta)},
        )

    # ------------------ detection sweep ------------------
    def _collect_face_crops(
        self,
        image_bgr: np.ndarray,
        players: Optional[Sequence[PersonBox]],
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]:
        """Returns list of (face_crop_bgr, global_bbox, weight)."""
        out: List[Tuple[np.ndarray, Tuple[int, int, int, int], float]] = []

        has_player_pass = (
            self.cfg.use_player_crops
            and players
            and any(p.player_score >= self.cfg.min_player_score_for_face for p in players)
        )

        # Pass 1: full frame -- only when we have no players to focus on
        if not (self.cfg.skip_fullframe_when_players and has_player_pass):
            for box in self._detector.detect(image_bgr):
                crop = self._crop_with_margin(image_bgr, box)
                if crop is not None:
                    out.append((crop, box, 0.6))  # neutral weight

        # Pass 2: per-player upper-body, upscaled. Map face boxes back to global.
        if has_player_pass:
            for crop_up, orig_box, scale, p_score in _player_upper_body_crops(
                image_bgr, players, self.cfg
            ):
                ox1, oy1, _, _ = orig_box
                for box in self._detector.detect(crop_up):
                    sub = self._crop_with_margin(crop_up, box)
                    if sub is None:
                        continue
                    fx1, fy1, fx2, fy2 = box
                    gx1 = int(ox1 + fx1 / max(1e-6, scale))
                    gy1 = int(oy1 + fy1 / max(1e-6, scale))
                    gx2 = int(ox1 + fx2 / max(1e-6, scale))
                    gy2 = int(oy1 + fy2 / max(1e-6, scale))
                    out.append((sub, (gx1, gy1, gx2, gy2), p_score))
        return out

    def _crop_with_margin(
        self,
        image_bgr: np.ndarray,
        box: Tuple[int, int, int, int],
    ) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = box
        bw = x2 - x1; bh = y2 - y1
        if bw < self.cfg.min_face_size or bh < self.cfg.min_face_size:
            return None
        h, w = image_bgr.shape[:2]
        mx = int(bw * 0.2); my = int(bh * 0.2)
        x1 = max(0, x1 - mx); y1 = max(0, y1 - my)
        x2 = min(w, x2 + mx); y2 = min(h, y2 + my)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        # Upscale tiny faces so the classifier sees enough pixels
        return _upscale_to_min_size(crop, 112)

    # ------------------ classification backends ------------------
    def _classify_insightface(self, crops_with_meta, bundle):
        app = bundle["app"]
        male_score = 0.0; female_score = 0.0; total_w = 0.0
        ages: List[float] = []
        per_face: List[Dict] = []
        for crop, gbox, w_score in crops_with_meta:
            faces = app.get(crop)
            for f in faces:
                w_ = float((max(1, f.bbox[2] - f.bbox[0]) *
                            max(1, f.bbox[3] - f.bbox[1])) ** 0.5) * w_score
                total_w += w_
                g = getattr(f, "gender", None) or getattr(f, "sex", None)
                f_gender = "uncertain"; f_age = -1
                if g is not None:
                    if int(g) == 1:
                        male_score += w_; f_gender = "male"
                    else:
                        female_score += w_; f_gender = "female"
                age = getattr(f, "age", None)
                if age is not None:
                    ages.append(float(age)); f_age = int(age)
                per_face.append({"box": gbox, "gender": f_gender,
                                 "age": f_age, "weight": w_score})
        if total_w == 0:
            return None
        male_p = male_score / (male_score + female_score + 1e-9)
        female_p = 1.0 - male_p
        gender_label, gconf = self._decide_gender(male_p, female_p)
        if not ages:
            age_label, aconf = "uncertain", 0.0
        else:
            mean_age = float(np.mean(ages))
            age_label, aconf = self._decide_age_from_years(mean_age)
        return DemographicResult(
            gender=gender_label, gender_confidence=gconf,
            age_group=age_label, age_confidence=aconf,
            source="face_insightface",
            extra={"n_faces": len(crops_with_meta), "ages": ages,
                   "per_face": per_face},
        )

    def _classify_hf_fairface(self, crops_with_meta, bundle):
        import cv2
        from PIL import Image
        torch = bundle["torch"]
        pil_faces = []
        weights: List[float] = []
        boxes: List[Tuple[int, int, int, int]] = []
        for crop, gbox, w_score in crops_with_meta:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_faces.append(Image.fromarray(rgb))
            weights.append(float(w_score))
            boxes.append(gbox)
        if not pil_faces:
            return None

        def classify(images, processor, model):
            inputs = processor(images=images, return_tensors="pt").to(self.cfg.device)
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            return probs, model.config.id2label

        gender_probs, gender_labels = classify(
            pil_faces, bundle["gender_processor"], bundle["gender_model"]
        )
        age_probs, age_labels = classify(
            pil_faces, bundle["age_processor"], bundle["age_model"]
        )

        male_score = 0.0; female_score = 0.0
        youth_score = 0.0; adult_score = 0.0
        per_face: List[Dict] = []

        for i, (g_row, a_row) in enumerate(zip(gender_probs, age_probs)):
            w = weights[i]
            mp = 0.0; fp = 0.0
            for idx, p in enumerate(g_row):
                label = str(gender_labels[idx]).lower()
                if "male" == label or label.endswith(" male"):
                    mp += float(p)
                elif "female" == label or label.endswith(" female"):
                    fp += float(p)
            yp = 0.0; ap = 0.0
            for idx, p in enumerate(a_row):
                label = str(age_labels[idx]).lower().replace(" ", "")
                if self._fairface_age_is_youth(label):
                    yp += float(p)
                else:
                    ap += float(p)
            male_score += w * mp
            female_score += w * fp
            youth_score += w * yp
            adult_score += w * ap
            per_face.append({
                "box": boxes[i],
                "gender": "male" if mp > fp else "female",
                "gender_p": float(max(mp, fp)),
                "age_group": "youth" if yp > ap else "adult",
                "age_p": float(max(yp, ap)),
                "weight": w,
            })

        g_total = male_score + female_score + 1e-9
        male_p = male_score / g_total
        female_p = female_score / g_total
        gender_label, gconf = self._decide_gender(male_p, female_p)

        a_total = youth_score + adult_score + 1e-9
        youth_p = youth_score / a_total
        adult_p = adult_score / a_total
        age_label, aconf = self._decide_age_from_probs(youth_p, adult_p)

        return DemographicResult(
            gender=gender_label, gender_confidence=float(gconf),
            age_group=age_label, age_confidence=float(aconf),
            source="face_hf_fairface",
            extra={"n_faces": len(pil_faces),
                   "male_p": float(male_p), "female_p": float(female_p),
                   "youth_p": float(youth_p), "adult_p": float(adult_p),
                   "per_face": per_face,
                   "weight_sum": float(sum(weights))},
        )

    # ------------------ decision rules ------------------
    @staticmethod
    def _decide_gender(male_p: float, female_p: float) -> Tuple[str, float]:
        if male_p > 0.65:
            return "male", float(male_p)
        if female_p > 0.65:
            return "female", float(female_p)
        return "uncertain", float(max(male_p, female_p))

    @staticmethod
    def _decide_age_from_probs(youth_p: float, adult_p: float) -> Tuple[str, float]:
        if youth_p > 0.60:
            return "youth", float(youth_p)
        if adult_p > 0.60:
            return "adult", float(adult_p)
        return "uncertain", float(max(youth_p, adult_p))

    def _decide_age_from_years(self, mean_age: float) -> Tuple[str, float]:
        thr = self.cfg.youth_age_threshold
        if mean_age < thr:
            return "youth", float(min(1.0, (thr - mean_age) / 8.0 + 0.6))
        return "adult", float(min(1.0, (mean_age - thr) / 12.0 + 0.6))

    @staticmethod
    def _fairface_age_is_youth(label: str) -> bool:
        first = label.split("-")[0].replace("+", "")
        try:
            return int(first) < 20
        except ValueError:
            return any(token in label for token in ("0-2", "3-9", "10-19"))


# ---------------------------------------------------------------------------
# Aggregation (unchanged contract)
# ---------------------------------------------------------------------------


def aggregate_face_demographics(
    per_frame: List[Optional[DemographicResult]],
) -> Optional[DemographicResult]:
    valid = [
        d for d in per_frame
        if d is not None and d.source in {"face_insightface", "face_hf_fairface"}
    ]
    if not valid:
        presence = [d for d in per_frame if d is not None]
        if not presence:
            return None
        n = sum(d.extra.get("n_faces", 0) for d in presence)
        return DemographicResult(
            gender="uncertain", gender_confidence=0.0,
            age_group="uncertain", age_confidence=0.0,
            source="face_presence_only",
            extra={"n_faces_total": n},
        )

    gender_scores: Dict[str, float] = {"male": 0.0, "female": 0.0}
    age_scores: Dict[str, float] = {"youth": 0.0, "adult": 0.0}
    male_running = 0.0; female_running = 0.0
    youth_running = 0.0; adult_running = 0.0
    for d in valid:
        if d.gender in gender_scores:
            gender_scores[d.gender] += max(d.gender_confidence, 0.0)
        if d.age_group in age_scores:
            age_scores[d.age_group] += max(d.age_confidence, 0.0)
        male_running += float(d.extra.get("male_p", 0.0))
        female_running += float(d.extra.get("female_p", 0.0))
        youth_running += float(d.extra.get("youth_p", 0.0))
        adult_running += float(d.extra.get("adult_p", 0.0))

    g_total = sum(gender_scores.values())
    if g_total <= 1e-8:
        # fall back to averaged raw probs from the FairFace heads
        m = male_running; f = female_running
        norm = m + f + 1e-9
        male_p = m / norm; female_p = f / norm
        if male_p > 0.6:
            glabel = "male"; gconf = male_p
        elif female_p > 0.6:
            glabel = "female"; gconf = female_p
        else:
            glabel = "uncertain"; gconf = max(male_p, female_p)
    else:
        male_p = gender_scores["male"] / g_total
        female_p = gender_scores["female"] / g_total
        if male_p > 0.6:
            glabel = "male"; gconf = male_p
        elif female_p > 0.6:
            glabel = "female"; gconf = female_p
        else:
            glabel = "mixed" if abs(male_p - female_p) < 0.15 else "uncertain"
            gconf = max(male_p, female_p)

    a_total = sum(age_scores.values())
    if a_total <= 1e-8:
        y = youth_running; a = adult_running
        norm = y + a + 1e-9
        youth_p = y / norm; adult_p = a / norm
        if youth_p > 0.55:
            alabel = "youth"; aconf = youth_p
        elif adult_p > 0.55:
            alabel = "adult"; aconf = adult_p
        else:
            alabel = "uncertain"; aconf = max(youth_p, adult_p)
    else:
        youth_p = age_scores["youth"] / a_total
        adult_p = age_scores["adult"] / a_total
        if youth_p > 0.55:
            alabel = "youth"; aconf = youth_p
        elif adult_p > 0.55:
            alabel = "adult"; aconf = adult_p
        else:
            alabel = "uncertain"; aconf = max(youth_p, adult_p)

    return DemographicResult(
        gender=glabel, gender_confidence=float(gconf),
        age_group=alabel, age_confidence=float(aconf),
        source="face_aggregate",
        extra={"n_face_frames": len(valid)},
    )
