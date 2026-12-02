from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

from .smart_turn import load_smart_turn
from .turn_endpoint import CONTEXT_BYTES, FEATURES, endpoint_features, load_endpoint_model

logger = logging.getLogger(__name__)
PROSODY_FEATURES = (
    *FEATURES,
    *(f"preceding_{feature}" for feature in FEATURES),
    *(f"change_{feature}" for feature in FEATURES),
    "preceding_context_fraction",
)


def prosody_features(pcm: bytes) -> np.ndarray:
    recent = endpoint_features(pcm)
    earlier = pcm[:-CONTEXT_BYTES]
    preceding = endpoint_features(earlier)
    available = min(1.0, len(earlier) / CONTEXT_BYTES)
    return np.concatenate((recent, preceding, recent - preceding, [available]))


def neural_logit(score: float | np.ndarray) -> float | np.ndarray:
    probability = np.clip(score, 0.001, 0.999)
    return np.log(probability / (1 - probability))


def sigmoid(value: float | np.ndarray) -> float | np.ndarray:
    return 1 / (1 + np.exp(-np.clip(value, -30, 30)))


@dataclass(frozen=True)
class Classifier:
    mean: np.ndarray
    scale: np.ndarray
    output_weights: np.ndarray
    output_bias: float
    threshold: float
    hidden_weights: np.ndarray | None = None
    hidden_bias: np.ndarray | None = None

    def scores(self, features: np.ndarray) -> float | np.ndarray:
        values = np.clip((features - self.mean) / self.scale, -8, 8)
        if self.hidden_weights is not None:
            values = np.tanh(values @ self.hidden_weights + self.hidden_bias)
        return sigmoid(values @ self.output_weights + self.output_bias)

    @classmethod
    def from_json(cls, record: dict, inputs: int) -> Classifier:
        norm = [np.array(record[key], dtype=np.float64) for key in ("mean", "scale")]
        output = np.array(record["output_weights"], dtype=np.float64)
        hidden = (
            np.array(record["hidden_weights"], dtype=np.float64)
            if "hidden_weights" in record
            else None
        )
        bias = np.array(record["hidden_bias"], dtype=np.float64) if hidden is not None else None
        output_bias, threshold = float(record["output_bias"]), float(record["threshold"])
        if (
            any(values.shape != (inputs,) for values in norm)
            or np.any(norm[1] <= 0)
            or output.ndim != 1
            or (hidden is None and output.shape != (inputs,))
            or (
                hidden is not None
                and (hidden.shape != (inputs, output.size) or bias.shape != output.shape)
            )
            or not np.isfinite(output_bias)
            or not 0 <= threshold <= 1
            or any(not np.isfinite(a).all() for a in (*norm, output, hidden, bias) if a is not None)
        ):
            raise ValueError("Invalid multilingual endpoint classifier")
        return cls(*norm, output, output_bias, threshold, hidden, bias)


@dataclass(frozen=True)
class Prediction:
    score: float
    threshold: float
    backend: str

    @property
    def start_preview(self) -> bool:
        return self.score >= self.threshold


@lru_cache(maxsize=1)
def load_classifiers() -> tuple[Classifier, Classifier] | None:
    resource = files(__package__).joinpath("turn_endpoint_multilingual.json")
    try:
        data = json.loads(resource.read_text(encoding="utf-8"))
        if data["features"] != list(PROSODY_FEATURES):
            raise ValueError("Unexpected prosody feature schema")
        return (
            Classifier.from_json(data["prosody"], len(PROSODY_FEATURES)),
            Classifier.from_json(data["fusion"], len(PROSODY_FEATURES) + 1),
        )
    except (OSError, KeyError, TypeError, ValueError):
        logger.warning("Multilingual endpoint calibration unavailable", exc_info=True)
        return None


def predict_endpoint(pcm: bytes) -> Prediction | None:
    classifiers = load_classifiers()
    if classifiers is None:
        original = load_endpoint_model()
        if original is None:
            return None
        return Prediction(
            original.score(endpoint_features(pcm)), original.preview_threshold, "original"
        )

    prosody, fusion = classifiers
    features = prosody_features(pcm)
    audio_model = load_smart_turn()
    if audio_model is not None:
        try:
            combined = np.append(features, neural_logit(audio_model.score(pcm)))
            return Prediction(
                float(fusion.scores(combined)), fusion.threshold, "multilingual-fusion"
            )
        except Exception:
            logger.warning("Smart Turn inference failed, using prosody", exc_info=True)
    return Prediction(float(prosody.scores(features)), prosody.threshold, "multilingual-prosody")
