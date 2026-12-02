from __future__ import annotations

import logging
from functools import lru_cache
from threading import Lock

import numpy as np

from ..config import get_settings
from .voice_activity import SAMPLE_RATE

logger = logging.getLogger(__name__)
MAX_SEPARATION_SAMPLES = 4 * SAMPLE_RATE


class MeetingSeparator:
    def __init__(self) -> None:
        import onnxruntime as ort

        directory = get_settings().models_dir / "meeting-diarization"
        model = directory / "sepformer-whamr16k.onnx"
        if not model.is_file():
            raise FileNotFoundError("Meeting speaker separation model is missing")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.models = {
            2: ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        }
        multiple = directory / "convtasnet-libri3mix.onnx"
        if multiple.is_file():
            self.models[3] = ort.InferenceSession(
                str(multiple), options, providers=["CPUExecutionProvider"]
            )
        self.lock = Lock()

    def separate(self, waveform: np.ndarray, lanes: int = 2) -> np.ndarray:
        size = len(waveform)
        if not 0 < size <= MAX_SEPARATION_SAMPLES:
            raise ValueError("Invalid separation window size")
        # The encoder requires a whole number of eight-sample steps.
        padded = max(8000, (size + 15) // 16 * 16)
        source = np.pad(waveform.astype(np.float32, copy=False), (0, padded - size))
        with self.lock:
            tracks = self.models[lanes].run(["sources"], {"mixture": source[None, :]})[0][0]
        if lanes == 3:
            tracks = tracks.T
        tracks = tracks[:size]
        if tracks.shape != (size, lanes) or not np.isfinite(tracks).all():
            raise ValueError("Invalid meeting separation output")
        return tracks


@lru_cache(maxsize=1)
def load_separator() -> MeetingSeparator | None:
    try:
        return MeetingSeparator()
    except Exception:
        logger.warning("Meeting separation model unavailable", exc_info=True)
        return None
