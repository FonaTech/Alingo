from __future__ import annotations

import logging
from functools import lru_cache
from importlib.resources import files

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .voice_activity import SAMPLE_RATE

logger = logging.getLogger(__name__)
CONTEXT_SAMPLES = 8 * SAMPLE_RATE
NEURAL_CONTEXT_BYTES = CONTEXT_SAMPLES * 2
FFT_SIZE = 400
HOP_SIZE = 160
MEL_CHANNELS = 80


def _mel_filters() -> np.ndarray:
    # Slaney scale, triangular filters and area normalization as used in Whisper.
    log_step = np.log(6.4) / 27
    limit = 15 + np.log(8) / log_step
    centers = np.linspace(0, limit, MEL_CHANNELS + 2)
    edges = np.where(centers < 15, centers * (200 / 3), 1000 * np.exp(log_step * (centers - 15)))
    fft_bins = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    rising = (fft_bins[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - fft_bins[:, None]) / (edges[2:] - edges[1:-1])
    return (np.minimum(rising, falling).clip(min=0) * (2 / (edges[2:] - edges[:-2]))).astype(
        np.float32
    )


WINDOW = np.hanning(FFT_SIZE + 1)[:-1].astype(np.float32)
MEL_FILTERS = _mel_filters()


def log_mel(pcm: bytes) -> np.ndarray:
    """Whisper-compatible input for the pretrained Smart Turn encoder."""
    waveform = np.frombuffer(pcm[-NEURAL_CONTEXT_BYTES:], dtype="<i2").astype(np.float32)
    waveform /= 32768
    missing_samples = CONTEXT_SAMPLES - waveform.size
    if missing_samples:
        waveform = np.pad(waveform, (missing_samples, 0))
    waveform = (waveform - waveform.mean()) / np.sqrt(waveform.var() + 1e-7)
    padded = np.pad(waveform, FFT_SIZE // 2, mode="reflect")
    frames = sliding_window_view(padded, FFT_SIZE)[:-1:HOP_SIZE]
    spectrum = np.fft.rfft(frames * WINDOW)
    mel = (np.abs(spectrum) ** 2) @ MEL_FILTERS
    logs = np.log10(np.maximum(1e-10, mel))
    scale = np.maximum(logs, logs.max() - 8)
    return np.ascontiguousarray((scale.T + 4) / 4, dtype=np.float32)


class SmartTurn:
    def __init__(self, model: bytes | str) -> None:
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def score(self, pcm: bytes) -> float:
        result = self.session.run(None, {"input_features": log_mel(pcm)[None]})[0]
        score = float(np.asarray(result).item())
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid Smart Turn probability")
        return score


@lru_cache(maxsize=1)
def load_smart_turn() -> SmartTurn | None:
    try:
        model = files(__package__).joinpath("smart-turn-v3.2-cpu.onnx")
        return SmartTurn(model.read_bytes())
    except Exception:
        logger.warning("Smart Turn unavailable, using the prosody model", exc_info=True)
        return None
