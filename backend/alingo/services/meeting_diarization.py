from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Literal

import numpy as np

from ..config import get_settings
from .meeting_separation import MAX_SEPARATION_SAMPLES, MeetingSeparator, load_separator
from .voice_activity import FRAME_BYTES, SAMPLE_RATE, VoiceActivity

logger = logging.getLogger(__name__)
SPEAKER_MODEL_ID = "meeting-campplus-zh-en"
PCM_SECOND = SAMPLE_RATE * 2
Purpose = Literal["live", "import"]


@dataclass(frozen=True)
class MeetingSpan:
    start: int
    end: int
    speaker: int


@dataclass(frozen=True)
class MeetingTrack(MeetingSpan):
    pcm: bytes | None = None
    separated: bool = False
    clustered: bool = False


@dataclass(frozen=True)
class Overlap:
    start: int
    end: int
    speakers: tuple[int, ...]


@dataclass(frozen=True)
class VoiceLane:
    samples: np.ndarray
    signature: np.ndarray


def overlap_regions(spans: list[MeetingSpan], size: int) -> list[Overlap]:
    points = sorted(
        {max(0, min(point, size)) for span in spans for point in (span.start, span.end)}
    )
    result: list[Overlap] = []
    for left, right in zip(points, points[1:], strict=False):
        speakers = tuple(
            sorted({span.speaker for span in spans if span.start < right and span.end > left})
        )
        if len(speakers) < 2:
            continue
        if result and result[-1].end == left and result[-1].speakers == speakers:
            result[-1] = Overlap(result[-1].start, right, speakers)
        else:
            result.append(Overlap(left, right, speakers))
    return [region for region in result if region.end - region.start >= PCM_SECOND * 0.36]


def subtract_overlap(span: MeetingSpan, regions: list[Overlap]):
    start = span.start
    for region in regions:
        if region.end <= start:
            continue
        if region.start >= span.end:
            break
        if start < region.start:
            yield MeetingSpan(start, region.start, span.speaker)
        start = region.end
    if start < span.end:
        yield MeetingSpan(start, span.end, span.speaker)


def normalize_waveform(pcm: bytes | memoryview) -> np.ndarray:
    waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    if len(waveform) < SAMPLE_RATE:
        return waveform
    frame = SAMPLE_RATE // 50
    width = 2 * SAMPLE_RATE
    peaks = []
    for start in range(0, len(waveform), width):
        region = waveform[start : start + width]
        frames = region[: len(region) // frame * frame].reshape(-1, frame)
        peaks.append(
            float(np.percentile(np.sqrt(np.mean(frames**2, axis=1)), 85)) if len(frames) else 0
        )
    gains = np.clip(0.085 / np.maximum(peaks, 0.006), 0.65, 12.0)
    anchors = np.arange(len(gains)) * width + width // 2
    for index in range(len(gains)):
        start = index * width
        region = waveform[start : start + width]
        region *= np.interp(np.arange(start, start + len(region)), anchors, gains)
    return np.clip(waveform, -1.0, 1.0, out=waveform)


def uncovered_voice(pcm: bytes | memoryview, spans: list[MeetingSpan]) -> list[MeetingSpan]:
    """Retain foreground speech missed by the speaker segmentation model."""
    vad = VoiceActivity()
    missing: list[MeetingSpan] = []
    boundaries = [(0, 0), *((span.start, span.end) for span in spans), (len(pcm), len(pcm))]
    for (_, left), (right, _) in zip(boundaries, boundaries[1:], strict=False):
        if right - left < PCM_SECOND // 2:
            continue
        start = None
        end = left
        voiced_frames = 0
        for offset in range(left, right - FRAME_BYTES + 1, FRAME_BYTES):
            frame = bytes(pcm[offset : offset + FRAME_BYTES])
            if vad.is_speech(frame, min_rms=0.003, track_prosody=False):
                if start is None:
                    start = max(left, offset - 3 * FRAME_BYTES)
                end = offset + FRAME_BYTES
                voiced_frames += 1
            elif start is not None and offset - end >= PCM_SECOND * 3 // 4:
                if voiced_frames >= 18:
                    missing.append(MeetingSpan(start, min(right, end + 5 * FRAME_BYTES), -1))
                start = None
                voiced_frames = 0
        if start is not None and voiced_frames >= 18:
            missing.append(MeetingSpan(start, min(right, end + 5 * FRAME_BYTES), -1))
    return missing


def split_for_transcription(
    pcm: bytes | memoryview, start: int, end: int, *, max_seconds: int = 22
):
    # In long turns, submit at the quietest nearby window and leave no audio gap.
    max_bytes = max_seconds * PCM_SECOND
    while end - start > max_bytes:
        low = start + max_bytes - 4 * PCM_SECOND
        high = start + max_bytes + 1 * PCM_SECOND
        high = min(high, end - PCM_SECOND)
        lookback = np.frombuffer(pcm[low:high], dtype="<i2").astype(np.float32)
        frames = lookback[: len(lookback) // (FRAME_BYTES // 2) * (FRAME_BYTES // 2)]
        powers = np.mean(frames.reshape(-1, FRAME_BYTES // 2) ** 2, axis=1)
        quiet = np.convolve(powers, np.ones(8) / 8, mode="valid")
        finish = low + (int(np.argmin(quiet)) + 4) * FRAME_BYTES
        yield start, finish
        start = finish
    if start < end:
        yield start, end


def exclusive_spans(
    spans: list[MeetingSpan], size: int, *, bridge: int = PCM_SECOND
) -> list[MeetingSpan]:
    """Map possibly overlapping voice activity to one ordered transcript on mono audio."""
    result: list[MeetingSpan] = []
    for span in sorted(spans, key=lambda item: (item.start, -item.end)):
        start, end = max(0, span.start), min(size, span.end)
        if start >= end:
            continue
        if result and span.speaker == result[-1].speaker and start <= result[-1].end + bridge:
            previous = result[-1]
            result[-1] = MeetingSpan(previous.start, max(previous.end, end), previous.speaker)
        elif result and start < result[-1].end:
            previous = result[-1]
            if end <= previous.end:
                continue
            cut = (start + previous.end) // 4 * 2
            result[-1] = MeetingSpan(previous.start, cut, previous.speaker)
            result.append(MeetingSpan(cut, end, span.speaker))
        else:
            result.append(MeetingSpan(start, end, span.speaker))
    return result


class MeetingDiarizer:
    def __init__(self, purpose: Purpose) -> None:
        import sherpa_onnx as sherpa

        models = get_settings().models_dir / "meeting-diarization"
        segmentation = models / "segmentation.int8.onnx"
        embedding_model = models / "campplus.onnx"
        if not segmentation.is_file() or not embedding_model.is_file():
            raise FileNotFoundError("Meeting diarization weights are missing")
        embedding_config = sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(embedding_model), num_threads=1
        )
        configuration = sherpa.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation), window_shift_ratio=0.2
                ),
                num_threads=2 if purpose == "import" else 1,
            ),
            embedding=embedding_config,
            clustering=sherpa.FastClusteringConfig(num_clusters=-1, threshold=0.55),
            min_duration_on=0.35,
            min_duration_off=0.65,
        )
        if not configuration.validate():
            raise RuntimeError("Invalid meeting diarization configuration")
        self.diarizer = sherpa.OfflineSpeakerDiarization(configuration)
        self.extractor = sherpa.SpeakerEmbeddingExtractor(embedding_config)
        detail_model = models / "wespeaker-resnet34.onnx"
        self.detail_extractor = (
            sherpa.SpeakerEmbeddingExtractor(
                sherpa.SpeakerEmbeddingExtractorConfig(model=str(detail_model), num_threads=1)
            )
            if detail_model.is_file()
            else None
        )
        self.lock = Lock()

    def analyze(self, pcm: bytes | memoryview) -> tuple[list[MeetingSpan], dict[int, np.ndarray]]:
        spans, vectors, _, _ = self._analyze(pcm)
        return spans, vectors

    def _analyze(self, pcm: bytes | memoryview):
        waveform = normalize_waveform(pcm)
        if waveform.size < SAMPLE_RATE // 2:
            return [], {}, [], waveform
        with self.lock:
            diarized = self.diarizer.process(waveform).sort_by_start_time()
            raw = [
                MeetingSpan(
                    round(item.start * SAMPLE_RATE) * 2,
                    round(item.end * SAMPLE_RATE) * 2,
                    item.speaker,
                )
                for item in diarized
            ]
            spans = exclusive_spans(raw, waveform.size * 2)
            groups: defaultdict[int, list[MeetingSpan]] = defaultdict(list)
            for span in spans:
                groups[span.speaker].append(span)
            vectors = {
                speaker: self._voice_vector(waveform, clips) for speaker, clips in groups.items()
            }
            next_speaker = max(groups, default=-1) + 1
            for span in uncovered_voice(pcm, spans):
                for start, end in split_for_transcription(pcm, span.start, span.end):
                    recovered = MeetingSpan(start, end, next_speaker)
                    vectors[next_speaker] = self._voice_vector(waveform, [recovered])
                    spans.append(recovered)
                    next_speaker += 1
        spans.sort(key=lambda item: item.start)
        return (
            spans,
            {speaker: vector for speaker, vector in vectors.items() if vector is not None},
            raw,
            waveform,
        )

    def meeting_tracks(self, pcm: bytes) -> tuple[list[MeetingTrack], dict[int, np.ndarray]]:
        spans, vectors, raw, waveform = self._analyze(pcm)
        regions = overlap_regions(raw, len(pcm))
        raw_groups = {span.speaker for span in raw}
        if not regions:
            return [
                MeetingTrack(
                    span.start, span.end, span.speaker, clustered=span.speaker in raw_groups
                )
                for span in spans
            ], vectors
        separator = load_separator()
        involved = {speaker for region in regions for speaker in region.speakers}
        with self.lock:
            anchors = {
                speaker: self._voice_vector(
                    waveform,
                    [
                        part
                        for span in raw
                        if span.speaker == speaker
                        for part in subtract_overlap(span, regions)
                    ],
                )
                for speaker in involved
            }
        tracks = [
            MeetingTrack(part.start, part.end, part.speaker, clustered=part.speaker in raw_groups)
            for span in spans
            for part in subtract_overlap(span, regions)
        ]
        for region in sorted(regions, key=lambda item: item.end - item.start, reverse=True):
            for start in range(region.start, region.end, MAX_SEPARATION_SAMPLES * 2):
                end = min(region.end, start + MAX_SEPARATION_SAMPLES * 2)
                separated = self._separate_region(separator, waveform, region, start, end, anchors)
                if separated is None:
                    tracks.append(MeetingTrack(start, end, -1))
                else:
                    tracks.extend(separated)
        vectors.update(
            {speaker: anchor for speaker, anchor in anchors.items() if anchor is not None}
        )
        return combine_tracks(pcm, tracks), vectors

    def _separate_region(
        self,
        separator: MeetingSeparator | None,
        waveform: np.ndarray,
        region: Overlap,
        start: int,
        end: int,
        anchors: dict[int, np.ndarray | None],
    ) -> list[MeetingTrack] | None:
        if separator is None:
            return None
        padding = MAX_SEPARATION_SAMPLES - (end - start) // 2
        left = max(0, start // 2 - min(3200, padding // 2))
        right = min(len(waveform), end // 2 + min(3200, padding - (start // 2 - left)))
        local_start, local_end = start // 2 - left, end // 2 - left
        mixture = waveform[left:right]
        try:
            lanes = []
            if 3 in separator.models:
                estimates = separator.separate(mixture, 3)
                lanes = self._distinct_lanes(estimates, local_start, local_end)
                if len(lanes) >= 2:
                    lanes = contributing_lanes(mixture, lanes, local_start, local_end)
            if len(lanes) >= 3:
                lanes = self._refine_lanes(separator, mixture, lanes, local_start, local_end)
            elif len(region.speakers) > 2:
                return None
            elif len(lanes) < 2:
                lanes = self._distinct_lanes(
                    separator.separate(mixture),
                    local_start,
                    local_end,
                )
        except Exception:
            logger.warning("Meeting overlap separation failed", exc_info=True)
            return None
        if len(lanes) < 2:
            return None
        assigned = assign_lanes(anchors, region.speakers, lanes)
        result = []
        for speaker, lane in zip(assigned, lanes, strict=True):
            anchor = anchors.get(speaker)
            if anchor is None:
                anchors[speaker] = lane.signature
            elif (
                anchor.shape == lane.signature.shape
                and (voice_similarity(anchor, lane.signature) or 0.0) >= 0.56
            ):
                combined = 0.65 * anchor + 0.35 * lane.signature
                anchors[speaker] = combined / np.linalg.norm(combined)
            samples = lane.samples[local_start:local_end]
            audio = (samples * (0.9 * 32768)).astype("<i2").tobytes()
            result.append(MeetingTrack(start, end, speaker, audio, separated=True, clustered=True))
        return result

    def _distinct_lanes(self, estimates: np.ndarray, start: int, end: int) -> list[VoiceLane]:
        partial = estimates[start:end]
        levels = np.sqrt(np.mean(partial**2, axis=0))
        minimum = max(1e-4, float(levels.max()) * 0.14)
        found: list[VoiceLane] = []
        for index in np.argsort(-levels):
            if levels[index] < minimum:
                continue
            samples = estimates[:, index]
            peak = float(np.max(np.abs(samples)))
            samples = samples / max(peak, 1e-6)
            if np.sqrt(np.mean(samples[start:end] ** 2)) < 0.015:
                continue
            with self.lock:
                vector = self._voice_vector(samples, [MeetingSpan(0, samples.size * 2, 0)])
            if vector is None:
                continue
            duplicate = any(
                (voice_similarity(other.signature, vector) or 0.0) > 0.76
                or abs(float(np.corrcoef(other.samples[start:end], samples[start:end])[0, 1]))
                > 0.60
                for other in found
            )
            if not duplicate:
                found.append(VoiceLane(samples, vector))
        return found

    def _refine_lanes(
        self,
        separator: MeetingSeparator,
        mixture: np.ndarray,
        lanes: list[VoiceLane],
        start: int,
        end: int,
    ) -> list[VoiceLane]:
        # When a lane still carries substantially more sound than its peers,
        # test the residual after removing those peers from the original mix.
        deadline = time.monotonic() + 3.5
        while time.monotonic() < deadline:
            matrix = np.column_stack([lane.samples for lane in lanes])
            local = matrix[start:end]
            scales = np.linalg.lstsq(local, mixture[start:end], rcond=None)[0]
            contributions = np.abs(scales) * np.linalg.norm(local, axis=0)
            candidate = int(np.argmax(contributions))
            if contributions[candidate] < 1.18 * np.median(contributions):
                break
            others = [lane for i, lane in enumerate(lanes) if i != candidate]
            residual = mixture - (matrix @ scales - matrix[:, candidate] * scales[candidate])
            children = self._distinct_lanes(separator.separate(residual), start, end)
            if len(children) != 2 or not supports_split(residual, children, start, end):
                break
            similarity = voice_similarity(children[0].signature, children[1].signature)
            if similarity is None or similarity > 0.56:
                break
            if any(
                (voice_similarity(child.signature, other.signature) or 0.0) > 0.68
                for child in children
                for other in others
            ):
                break
            lanes = others + children
        return lanes

    def _voice_vector(self, waveform: np.ndarray, spans: list[MeetingSpan]) -> np.ndarray | None:
        fragments = []
        remaining = 8 * SAMPLE_RATE
        for span in sorted(spans, key=lambda item: item.end - item.start, reverse=True):
            size = min(remaining, (span.end - span.start) // 2, 4 * SAMPLE_RATE)
            fragments.append(waveform[span.start // 2 : span.start // 2 + size])
            remaining -= size
            if not remaining:
                break
        if remaining > 8 * SAMPLE_RATE - SAMPLE_RATE // 2:
            return None
        speech = np.concatenate(fragments)
        primary = self._extract_signature(self.extractor, speech)
        if primary is None or self.detail_extractor is None:
            return primary
        secondary = self._extract_signature(self.detail_extractor, speech)
        if secondary is None:
            return primary
        return np.concatenate((primary * np.sqrt(0.65), secondary * np.sqrt(0.35))).astype(
            np.float32
        )

    @staticmethod
    def _extract_signature(extractor, speech: np.ndarray) -> np.ndarray | None:
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, speech)
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        vector = np.asarray(extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if np.isfinite(norm) and norm > 0 else None


def contributing_lanes(
    mixture: np.ndarray, lanes: list[VoiceLane], start: int, end: int
) -> list[VoiceLane]:
    local = np.column_stack([lane.samples[start:end] for lane in lanes])
    source = mixture[start:end]
    gains = np.linalg.lstsq(local, source, rcond=None)[0]
    contributions = np.abs(gains) * np.linalg.norm(local, axis=0)
    minimum = 0.24 * np.linalg.norm(source)
    return [lane for lane, level in zip(lanes, contributions, strict=True) if level >= minimum]


def supports_split(parent: np.ndarray, children: list[VoiceLane], start: int, end: int) -> bool:
    if end - start < 8000:
        return False
    source = parent[start:end]
    tracks = np.stack([child.samples[start:end] for child in children], axis=1)
    norms = np.linalg.norm(tracks, axis=0)
    if np.any(norms < 1e-6):
        return False
    normalized = tracks / norms
    scales = np.linalg.lstsq(normalized, source, rcond=None)[0]
    level = float(np.linalg.norm(source))
    if min(abs(scales)) < 0.20 * level:
        return False
    if np.linalg.norm(normalized @ scales - source) > 0.57 * level:
        return False
    frame_count = (end - start) // 320
    rms = np.sqrt(np.mean(tracks[: frame_count * 320].reshape(-1, 320, 2) ** 2, axis=1))
    active = (rms > np.maximum(0.012, 0.18 * rms.max(axis=0))).all(axis=1)
    return int(active.sum()) >= 12


def assign_lanes(
    anchors: dict[int, np.ndarray | None], active: tuple[int, ...], lanes: list[VoiceLane]
) -> list[int]:
    fits = {
        speaker: [voice_similarity(anchor, lane.signature) or 0.0 for lane in lanes]
        for speaker, anchor in anchors.items()
        if anchor is not None
    }
    candidates = sorted(
        (
            (score, speaker, index)
            for speaker, scores in fits.items()
            for index, score in enumerate(scores)
        ),
        reverse=True,
    )
    available = set(range(len(lanes)))
    used: set[int] = set()
    assigned = [-1] * len(lanes)
    for score, speaker, index in candidates:
        if index not in available or speaker in used:
            continue
        if score < (0.33 if speaker in active else 0.50):
            continue
        remaining = [value for key, value in fits.items() if key not in used and key != speaker]
        if any(value[index] > score - 0.04 for value in remaining):
            continue
        assigned[index] = speaker
        used.add(speaker)
        available.remove(index)
    unknown = iter(speaker for speaker in active if anchors.get(speaker) is None)
    number = max(anchors.keys() | set(active), default=-1) + 1
    for index in sorted(available):
        speaker = next(unknown, None)
        if speaker is None:
            speaker, number = number, number + 1
        assigned[index] = speaker
    return assigned


def combine_tracks(pcm: bytes, tracks: list[MeetingTrack]) -> list[MeetingTrack]:
    grouped = sorted(tracks, key=lambda item: (item.speaker, item.start, item.end))
    result: list[MeetingTrack] = []
    for track in grouped:
        last = result[-1] if result else None
        if last and last.speaker == track.speaker and last.end == track.start:
            mixed = None
            if last.pcm is not None or track.pcm is not None:
                mixed = (last.pcm or pcm[last.start : last.end]) + (
                    track.pcm or pcm[track.start : track.end]
                )
            result[-1] = MeetingTrack(
                last.start,
                track.end,
                track.speaker,
                mixed,
                last.separated or track.separated,
                last.clustered or track.clustered,
            )
        else:
            result.append(track)
    return sorted(result, key=lambda item: (item.start, item.end, item.speaker))


def voice_similarity(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape == right.shape:
        return float(np.dot(left, right))
    # Legacy CAM++ profiles are 192-dimensional. The first part of a new
    # signature uses the same encoder and can still match an existing profile.
    if min(left.size, right.size) != 192:
        return None
    a, b = left[:192], right[:192]
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator else None


@lru_cache(maxsize=2)
def load_diarizer(purpose: Purpose) -> MeetingDiarizer | None:
    try:
        return MeetingDiarizer(purpose)
    except (ImportError, OSError, RuntimeError):
        logger.warning("Meeting diarization model unavailable", exc_info=True)
        return None
