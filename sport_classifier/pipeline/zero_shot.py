from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .types import SportClassProb


@dataclass
class ZeroShotConfig:
    model: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    prompt_templates: Sequence[str] = (
        "a video of {sport} match",
        "a {sport} game in progress",
        "professional {sport} competition",
    )
    device: str = "cpu"
    sport_class_aliases: Optional[Dict[str, List[str]]] = None
    softmax_temperature: float = 0.01


_DEFAULT_ALIASES: Dict[str, List[str]] = {
    "football": ["soccer", "football"],
    "basketball": ["basketball"],
    "volleyball": ["volleyball"],
    "tennis": ["tennis"],
    "swimming": ["swimming", "swim race"],
    "boxing": ["boxing"],
    "gymnastics": ["gymnastics", "artistic gymnastics"],
    "athletics": ["track and field athletics", "athletics running"],
    "hockey": ["ice hockey"],
    "wrestling": ["wrestling"],
}


class ZeroShotSportClassifier:
    def __init__(
        self,
        sport_classes: Sequence[str],
        cfg: ZeroShotConfig | None = None,
    ) -> None:
        self.cfg = cfg or ZeroShotConfig()
        self.sport_classes = list(sport_classes)
        aliases = (self.cfg.sport_class_aliases or _DEFAULT_ALIASES)
        self.aliases = {c: aliases.get(c, [c]) for c in self.sport_classes}

        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._text_features: Optional[np.ndarray] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import open_clip
        except ImportError as e:
            raise RuntimeError(
                "open_clip_torch and torch required. "
                "pip install open_clip_torch torch torchvision"
            ) from e

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.cfg.model, pretrained=self.cfg.pretrained, device=self.cfg.device
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(self.cfg.model)
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        self._torch = torch

        self._text_features = self._encode_text_prompts()

    def _encode_text_prompts(self) -> np.ndarray:
        torch = self._torch
        prompts_per_class: List[List[str]] = []
        for cls in self.sport_classes:
            cls_prompts: List[str] = []
            for alias in self.aliases[cls]:
                for tpl in self.cfg.prompt_templates:
                    cls_prompts.append(tpl.format(sport=alias))
            prompts_per_class.append(cls_prompts)

        all_prompts = [p for cls_prompts in prompts_per_class for p in cls_prompts]
        with torch.no_grad():
            tokens = self._tokenizer(all_prompts).to(self.cfg.device)
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats = feats.cpu().numpy()

        per_class = []
        idx = 0
        for cls_prompts in prompts_per_class:
            n = len(cls_prompts)
            cls_feat = feats[idx : idx + n].mean(axis=0)
            cls_feat = cls_feat / (np.linalg.norm(cls_feat) + 1e-8)
            per_class.append(cls_feat)
            idx += n
        return np.stack(per_class, axis=0)

    def classify_frame(
        self,
        image_bgr: np.ndarray,
        crop_box: Optional[tuple] = None,
    ) -> SportClassProb:
        self._ensure_loaded()
        torch = self._torch
        from PIL import Image
        import cv2

        if crop_box is not None:
            x1, y1, x2, y2 = crop_box
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(image_bgr.shape[1], x2); y2 = min(image_bgr.shape[0], y2)
            if x2 - x1 >= 32 and y2 - y1 >= 32:
                image_bgr = image_bgr[y1:y2, x1:x2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        with torch.no_grad():
            tensor = self._preprocess(pil).unsqueeze(0).to(self.cfg.device)
            img_feat = self._model.encode_image(tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            img_feat = img_feat.cpu().numpy()[0]

        sims = self._text_features @ img_feat
        logits = sims / max(self.cfg.softmax_temperature, 1e-6)
        logits -= logits.max()
        exp = np.exp(logits)
        probs = exp / (exp.sum() + 1e-12)

        prob_map = {cls: float(probs[i]) for i, cls in enumerate(self.sport_classes)}
        return SportClassProb(
            source="zero_shot",
            probs=prob_map,
            confidence=float(probs.max()),
        )

    def classify_batch(self, images_bgr: Sequence[np.ndarray]) -> List[SportClassProb]:
        if not images_bgr:
            return []
        self._ensure_loaded()
        torch = self._torch
        from PIL import Image
        import cv2

        tensors = []
        for img in images_bgr:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            tensors.append(self._preprocess(pil))
        batch = torch.stack(tensors, dim=0).to(self.cfg.device)

        with torch.no_grad():
            feats = self._model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            feats = feats.cpu().numpy()

        sims = feats @ self._text_features.T
        logits = sims / max(self.cfg.softmax_temperature, 1e-6)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / (exp.sum(axis=1, keepdims=True) + 1e-12)

        results: List[SportClassProb] = []
        for row in probs:
            prob_map = {cls: float(row[i]) for i, cls in enumerate(self.sport_classes)}
            results.append(
                SportClassProb(
                    source="zero_shot",
                    probs=prob_map,
                    confidence=float(row.max()),
                )
            )
        return results
