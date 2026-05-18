from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class SceneEmbedConfig:
    model: str = "facebook/dinov2-small"
    device: str = "cpu"
    image_size: int = 224


class SceneEmbedder:
    def __init__(self, cfg: SceneEmbedConfig | None = None) -> None:
        self.cfg = cfg or SceneEmbedConfig()
        self._processor = None
        self._model = None
        self._torch = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as e:
            raise RuntimeError(
                "transformers + torch required for SceneEmbedder. "
                "pip install transformers torch torchvision"
            ) from e
        self._torch = torch
        self._processor = AutoImageProcessor.from_pretrained(self.cfg.model)
        self._model = AutoModel.from_pretrained(self.cfg.model).to(self.cfg.device).eval()

    @property
    def feature_dim(self) -> int:
        self._ensure_loaded()
        return int(self._model.config.hidden_size)

    def encode_batch(self, images_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Returns [N, feature_dim] CLS token features."""
        if not images_bgr:
            return np.zeros((0, 0), dtype=np.float32)
        self._ensure_loaded()
        torch = self._torch
        import cv2
        from PIL import Image

        rgbs = []
        for img in images_bgr:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgbs.append(Image.fromarray(rgb))
        with torch.no_grad():
            inputs = self._processor(images=rgbs, return_tensors="pt").to(self.cfg.device)
            outputs = self._model(**inputs)
            # CLS token = first token of last_hidden_state for ViT-style models
            cls = outputs.last_hidden_state[:, 0, :]
            cls = cls / (cls.norm(dim=-1, keepdim=True) + 1e-8)
            return cls.cpu().numpy().astype(np.float32)

    def encode(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.encode_batch([image_bgr])[0]
