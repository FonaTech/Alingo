from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

from .voice_activity import FRAME_BYTES, SAMPLE_RATE, estimate_pitch

CONTEXT_BYTES = 30 * FRAME_BYTES
PAUSE_MS = 500
FEATURES = (
    "level_change", "tail_level_change", "level_variation", "tail_level_span",
    "low_band_share", "high_band_share", "low_band_change", "high_band_change",
    "pitch_change", "pitch_variation", "early_pitch_fraction", "late_pitch_fraction",
)
_PITCH_FRAME_SAMPLES = SAMPLE_RATE * 40 // 1000
_SPECTRUM_WINDOW = np.hanning(_PITCH_FRAME_SAMPLES)


def endpoint_features(pcm: bytes) -> np.ndarray:
    """Measure the 600 ms before silence, at the same boundary in training and use."""
    tail = pcm[-CONTEXT_BYTES:].rjust(CONTEXT_BYTES, b"\0")
    audio = np.frombuffer(tail, dtype="<i2").astype(np.float64).reshape(-1, _PITCH_FRAME_SAMPLES)
    audio -= audio.mean(axis=1, keepdims=True)
    level = np.log(np.maximum(16.0, np.sqrt(np.mean(audio**2, axis=1))))
    spectrum = np.abs(np.fft.rfft(audio * _SPECTRUM_WINDOW, axis=1)) ** 2
    total = np.maximum(1.0, spectrum[:, 4:].sum(axis=1))
    # 40 ms windows give 25 Hz FFT bins. Use energy shares to remove mic gain.
    low = spectrum[:, 4:36].sum(axis=1) / total
    high = spectrum[:, 96:].sum(axis=1) / total
    pitches = [estimate_pitch(row.reshape(-1, 2).mean(axis=1)) for row in audio]
    early = [pitch for pitch in pitches[:9] if pitch is not None]
    late = [pitch for pitch in pitches[9:] if pitch is not None]
    pitch_change = np.log(np.median(late) / np.median(early)) if early and late else 0.0
    return np.array([
        level[-3:].mean() - level[:9].mean(),
        level[-2:].mean() - level[-5:-2].mean(),
        level.std(),
        level[-4:].max() - level[-4:].min(),
        low[-4:].mean(), high[-4:].mean(),
        low[-4:].mean() - low[:9].mean(), high[-4:].mean() - high[:9].mean(),
        pitch_change, np.std(np.log(early + late)) if early or late else 0.0,
        len(early) / 9, len(late) / 6,
    ])


@dataclass(frozen=True)
class EndpointModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    preview_threshold: float

    def score(self, features: np.ndarray) -> float:
        logit = float(((features - self.mean) / self.scale) @ self.weights + self.bias)
        return float(1 / (1 + np.exp(-np.clip(logit, -30, 30))))


@lru_cache(maxsize=1)
def load_endpoint_model() -> EndpointModel | None:
    resource = files(__package__).joinpath("turn_endpoint_model.json")
    try:
        model = json.loads(resource.read_text(encoding="utf-8"))
        if model["features"] != list(FEATURES) or model["pause_ms"] != PAUSE_MS:
            return None
        mean, scale, weights = (
            np.array(model[key], dtype=np.float64) for key in ("mean", "scale", "weights")
        )
        bias = float(model["bias"])
        threshold = float(model["preview_threshold"])
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if (
        any(array.shape != (len(FEATURES),) for array in (mean, scale, weights))
        or not np.isfinite(np.concatenate((mean, scale, weights, [bias]))).all()
        or np.any(scale <= 0)
        or not 0 <= threshold <= 1
    ):
        return None
    return EndpointModel(mean, scale, weights, bias, threshold)
