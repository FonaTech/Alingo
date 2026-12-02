from __future__ import annotations

from collections import deque
from statistics import median

import numpy as np
from webrtcvad import Vad

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2


def resample_pcm(pcm: bytes, sample_rate: int, *, count: int | None = None) -> bytes:
    """Convert a short PCM16 frame to the sample rate shared by VAD and ASR."""
    if sample_rate == SAMPLE_RATE or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2")
    if count is None:
        count = round(len(samples) * SAMPLE_RATE / sample_rate)
    if not count:
        return b""
    if sample_rate < SAMPLE_RATE:
        output = np.interp(
            np.arange(count) * sample_rate / SAMPLE_RATE, np.arange(len(samples)), samples
        )
    else:
        # Average over each output interval to reduce aliasing.
        edges = np.linspace(0, len(samples), count + 1)
        integral = np.concatenate(([0.0], np.cumsum(samples, dtype=np.float64)))
        output = np.diff(np.interp(edges, np.arange(len(integral)), integral)) / np.diff(edges)
    return output.astype("<i2").tobytes()


class VoiceActivity:
    def __init__(self) -> None:
        self.detector = Vad(2)
        self.playback = False
        self.tail: deque[tuple[float, float | None]] = deque(maxlen=8)
        self.previous: np.ndarray | None = None

    def clear_prosody(self) -> None:
        self.tail.clear()
        self.previous = None

    def is_speech(
        self, frame: bytes, *, min_rms: float, playback: bool = False, track_prosody: bool = True
    ) -> bool:
        if playback != self.playback:
            self.detector.set_mode(3 if playback else 2)
            self.playback = playback
        voiced = self.detector.is_speech(frame, SAMPLE_RATE)
        if voiced:
            samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768
            level = float(samples.std())
            if level >= min_rms:
                if not track_prosody:
                    return True
                half_rate = samples.reshape(-1, 2).mean(axis=1)
                if self.previous is not None:
                    window = np.concatenate((self.previous, half_rate))
                    self.tail.append((level, estimate_pitch(window)))
                self.previous = half_rate
                return True
        self.previous = None
        return False

    def holds_floor(self) -> bool:
        # Only use prosody to extend a pause. Rising pitch can also mark a
        # finished question or a lexical tone, so semantics still decides.
        tail = list(self.tail)
        before, after = tail[:4], tail[4:]
        early_pitch = [pitch for _, pitch in before if pitch is not None]
        late_pitch = [pitch for _, pitch in after if pitch is not None]
        if len(early_pitch) < 2 or len(late_pitch) < 2:
            return False
        pitch_ratio = median(late_pitch) / median(early_pitch)
        level_ratio = median(level for level, _ in after) / median(
            level for level, _ in before
        )
        return (pitch_ratio >= 1.06 and level_ratio >= 0.75) or (
            pitch_ratio >= 0.97 and level_ratio >= 1.18
        )


def estimate_pitch(samples: np.ndarray) -> float | None:
    # Autocorrelation at 8 kHz over a 40 ms window. Use the first strong
    # local peak so an octave multiple does not dominate the contour.
    samples = samples - samples.mean()
    lags = np.arange(18, 115)
    correlation = np.correlate(samples, samples, mode="full")[len(samples) - 1 + lags]
    energy = np.concatenate(([0.0], np.cumsum(samples * samples)))
    denominator = np.sqrt(np.maximum(0, energy[-1 - lags] * (energy[-1] - energy[lags])))
    correlation /= np.maximum(denominator, 1e-10)
    peaks = np.flatnonzero(
        (correlation[1:-1] > correlation[:-2])
        & (correlation[1:-1] >= correlation[2:])
        & (correlation[1:-1] >= max(0.6, 0.9 * float(correlation.max())))
    )
    return 8000 / int(lags[peaks[0] + 1]) if peaks.size else None
