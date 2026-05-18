from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np


@dataclass
class AudioConfig:
    backend: str = "librosa_features"  # "librosa_features" | "yamnet"
    sample_rate: int = 16000


# YAMNet AudioSet -> sport priors map (built from observation of typical scenes)
_YAMNET_TO_SPORT = {
    "water_splash": ("swimming", 1.6),
    "stream": ("swimming", 1.3),
    "swimming": ("swimming", 2.0),
    "splash_splatter": ("swimming", 1.5),
    "ringtone": ("boxing", 1.3),    # bell
    "bell": ("boxing", 1.3),
    "punch_thump": ("boxing", 1.4),
    "boxing_glove": ("boxing", 1.8),
    "tennis": ("tennis", 2.0),
    "racket": ("tennis", 1.6),
    "ping_pong": ("tennis", 1.2),
    "basketball_bounce": ("basketball", 2.0),
    "basketball": ("basketball", 1.8),
    "ball_bouncing": ("basketball", 1.4),
    "soccer": ("football", 1.8),
    "football": ("football", 1.8),
    "kick": ("football", 1.2),
    "ice_hockey": ("hockey", 2.0),
    "hockey": ("hockey", 1.8),
    "ice_skate": ("hockey", 1.4),
    "wrestling": ("wrestling", 1.8),
    "crowd": (None, 1.0),  # neutral
    "applause": (None, 1.0),
    "cheering": (None, 1.0),
    "whistling": (None, 1.05),
    "starting_gun": ("athletics", 2.0),
    "running": ("athletics", 1.4),
    "footsteps": ("athletics", 1.1),
}


class AudioExtractor:
    """Loads audio from a video file (via librosa, which uses ffmpeg/audioread)
    and produces sport-class prior multipliers."""

    def __init__(self, sport_classes: Sequence[str], cfg: AudioConfig | None = None) -> None:
        self.cfg = cfg or AudioConfig()
        self.sport_classes = list(sport_classes)
        self._yamnet = None

    def _load_audio(self, video_path: str) -> Optional[np.ndarray]:
        try:
            import librosa
        except ImportError:
            return None
        try:
            y, sr = librosa.load(video_path, sr=self.cfg.sample_rate, mono=True)
            if y.size == 0:
                return None
            return y.astype(np.float32)
        except Exception:
            return None

    def extract(self, video_path: str) -> Optional[Dict[str, float]]:
        """Returns multiplicative priors per class, or None if audio unavailable."""
        if self.cfg.backend == "yamnet":
            try:
                return self._extract_yamnet(video_path)
            except Exception:
                return None
        return self._extract_librosa(video_path)

    def _extract_librosa(self, video_path: str) -> Optional[Dict[str, float]]:
        y = self._load_audio(video_path)
        if y is None:
            return None
        try:
            import librosa
        except ImportError:
            return None

        sr = self.cfg.sample_rate
        n_fft = 2048
        hop = 512

        spec_centroid = float(librosa.feature.spectral_centroid(y=y, sr=sr,
                                                                n_fft=n_fft, hop_length=hop).mean())
        spec_flatness = float(librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop).mean())
        zcr = float(librosa.feature.zero_crossing_rate(y=y, hop_length=hop).mean())
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        rms_mean = float(rms.mean())
        rms_var = float(rms.var())

        # Spectral band energies
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        low = float(S[freqs < 500].sum())
        mid = float(S[(freqs >= 500) & (freqs < 4000)].sum())
        high = float(S[freqs >= 4000].sum())
        total = low + mid + high + 1e-9
        low_ratio = low / total
        mid_ratio = mid / total
        high_ratio = high / total

        # Heuristic prior multipliers (centered around 1.0, magnitude < ~1.5)
        # We tune mild biases so that fusion doesn't get hijacked by audio.
        priors = {c: 1.0 for c in self.sport_classes}

        # Swimming: water = lots of low/mid noise, low ZCR
        if low_ratio > 0.4 and zcr < 0.06:
            self._bump(priors, "swimming", 1.35)
        # Tennis: percussive racket hits = high spectral flatness peaks, high ZCR bursts
        if zcr > 0.10 and spec_centroid > 2500:
            self._bump(priors, "tennis", 1.20)
        # Boxing: rhythmic loud impacts, high RMS variance, mid-band energy
        if rms_var > 0.005 and mid_ratio > 0.45:
            self._bump(priors, "boxing", 1.15)
            self._bump(priors, "wrestling", 1.05)
        # Basketball: dribbling = strong rhythmic mid-band + sneaker squeaks (high)
        if mid_ratio > 0.4 and high_ratio > 0.25:
            self._bump(priors, "basketball", 1.15)
        # Hockey: ice skating = sustained mid + sharp puck impacts
        if mid_ratio > 0.5 and rms_var > 0.003:
            self._bump(priors, "hockey", 1.10)
        # Football/athletics: lots of crowd noise = flat spectrum
        if spec_flatness > 0.3 and rms_mean > 0.05:
            self._bump(priors, "football", 1.10)
            self._bump(priors, "athletics", 1.05)
        # Gymnastics: music presence (broad spectrum) but lower crowd
        if spec_flatness < 0.15 and rms_mean < 0.05:
            self._bump(priors, "gymnastics", 1.10)

        return priors

    def _extract_yamnet(self, video_path: str) -> Optional[Dict[str, float]]:
        if self._yamnet is None:
            import tensorflow_hub as hub  # type: ignore
            self._yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

        y = self._load_audio(video_path)
        if y is None:
            return None
        scores, embeddings, spectrogram = self._yamnet(y)
        scores_np = scores.numpy().mean(axis=0)
        # Class labels CSV ships with the model
        class_map_path = self._yamnet.class_map_path().numpy().decode("utf-8")
        labels = []
        import csv
        with open(class_map_path) as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                labels.append(row[2].lower().replace(" ", "_"))

        priors = {c: 1.0 for c in self.sport_classes}
        top_idx = scores_np.argsort()[-10:][::-1]
        for i in top_idx:
            label = labels[i]
            score = float(scores_np[i])
            if label in _YAMNET_TO_SPORT:
                sport, weight = _YAMNET_TO_SPORT[label]
                if sport is not None and sport in priors:
                    boost = 1.0 + (weight - 1.0) * score * 4.0
                    priors[sport] *= boost
        return priors

    @staticmethod
    def _bump(priors: Dict[str, float], cls: str, factor: float) -> None:
        if cls in priors:
            priors[cls] *= factor
