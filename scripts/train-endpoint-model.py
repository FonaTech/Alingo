#!/usr/bin/env python3
"""Train Alingo's pause predictor from the ASCEND WAV archive and its metadata CSVs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import tarfile
import time
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from alingo.config import Settings
from alingo.services.turn_endpoint import (
    CONTEXT_BYTES,
    FEATURES,
    PAUSE_MS,
    EndpointModel,
    endpoint_features,
)
from alingo.services.voice_activity import FRAME_BYTES, FRAME_MS, SAMPLE_RATE, VoiceActivity

REVISION = "8373177a94199e0dfb50c480f3cef49aae9a88b0"
SOURCE = f"https://huggingface.co/datasets/CAiRE/ASCEND/tree/{REVISION}"
SPLITS = ("train", "validation", "test")
CLIP_NAME = re.compile(r"ses(\d+)_spk[\d_]+_L(\d+)_([\d.]+)_([\d.]+)\.wav")
MAX_PREVIEW_RATE_ON_HOLDS = 0.10


@dataclass(frozen=True)
class Clip:
    split: str
    speaker: str
    session: str
    language: str
    topic: str
    line: int
    start: float
    end: float


def load_clips(directory: Path) -> tuple[dict[str, Clip], dict[int, Clip]]:
    clips = {}
    by_line = {}
    speakers = {}
    for split in SPLITS:
        with (directory / f"{split}_metadata.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                name = Path(row["file_name"]).name
                match = CLIP_NAME.fullmatch(name)
                if match is None:
                    raise ValueError(f"Unexpected ASCEND filename: {name}")
                session, line, start, duration = match.groups()
                clip = Clip(
                    split, row["original_speaker_id"], session, row["language"], row["topic"],
                    int(line), float(start), float(start) + float(duration),
                )
                if speakers.setdefault(clip.speaker, split) != split:
                    raise ValueError(f"Speaker {clip.speaker} appears in multiple splits")
                clips[name] = clip
                by_line[clip.line] = clip
    if len(clips) != len(by_line):
        raise ValueError("ASCEND annotation line numbers must be unique")
    return clips, by_line


def next_clip_label(clip: Clip, following: Clip | None) -> tuple[str, int] | None:
    if following is None or (clip.session, clip.topic) != (following.session, following.topic):
        return None
    gap = round((following.start - clip.end) * 1000)
    if following.speaker == clip.speaker:
        return ("same_speaker", gap) if PAUSE_MS <= gap <= 1800 else None
    if 0 <= gap <= 3000 and following.end - following.start >= 0.75:
        return "speaker_change", gap
    return None


def voice_boundaries(pcm: bytes, min_rms: float) -> tuple[list[tuple[int, int]], int]:
    detector = VoiceActivity()
    gaps = []
    end = 0
    voiced_frames = 0
    for offset in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
        frame = pcm[offset : offset + FRAME_BYTES]
        if not detector.is_speech(frame, min_rms=min_rms, track_prosody=False):
            continue
        gap = (offset - end) // FRAME_BYTES * FRAME_MS
        if gap >= PAUSE_MS and voiced_frames >= 9:
            gaps.append((end, gap))
        end = offset + FRAME_BYTES
        voiced_frames += 1
    # A brief high-energy artifact cannot establish a labelled continuation.
    gaps = [
        (boundary, gap) for boundary, gap in gaps
        if boundary + (gap + 180) * FRAME_BYTES // FRAME_MS <= end
    ]
    return gaps, end if voiced_frames >= 9 else 0


def make_labels(directory: Path, max_clips: int, output: Path) -> tuple[dict, list[bytes]]:
    clips, by_line = load_clips(directory)
    min_rms = Settings().vad_energy_threshold * 0.25
    seen = Counter()
    samples = Counter()
    benchmark = []
    with (
        tarfile.open(directory / "waves.tar.bz2", mode="r|bz2") as archive,
        output.open("w", newline="", encoding="utf-8") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "speaker", "clip", "boundary_ms", "pause_ms", "label", *FEATURES])
        for item in archive:
            name = Path(item.name).name
            clip = clips.get(name)
            if clip is None or clip.language not in {"zh", "mixed"}:
                continue
            source = archive.extractfile(item)
            if source is None:
                continue
            with wave.open(io.BytesIO(source.read()), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                    raise ValueError(f"Unexpected WAV format: {name}")
                pcm = wav.readframes(wav.getnframes())
            gaps, end = voice_boundaries(pcm, min_rms)
            labels = [(offset, "within_clip", gap) for offset, gap in gaps if gap <= 1800]
            following = next_clip_label(clip, by_line.get(clip.line + 2))
            trailing_ms = (len(pcm) - end) * 1000 // (2 * SAMPLE_RATE)
            if following and trailing_ms <= 300:
                kind, gap = following
                labels.append((end, kind, gap + trailing_ms))
            seen[clip.split] += 1
            for offset, kind, gap in labels:
                if offset < CONTEXT_BYTES:
                    continue
                context = pcm[offset - CONTEXT_BYTES : offset]
                if len(benchmark) < 100:
                    benchmark.append(context)
                features = endpoint_features(context)
                writer.writerow([
                    clip.split, clip.speaker, name, offset * 1000 // (2 * SAMPLE_RATE),
                    gap, kind, *features,
                ])
                samples[clip.split, kind] += 1
            if sum(seen.values()) == max_clips:
                break
    report = {
        "clips": dict(seen),
        "label_counts": {
            split: {kind: count for (group, kind), count in samples.items() if split == group}
            for split in SPLITS
        },
    }
    return report, benchmark


def load_labels(path: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    with path.open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split]
    features = np.array([[float(row[key]) for key in FEATURES] for row in rows])
    ends = np.array([row["label"] == "speaker_change" for row in rows])
    gaps = np.array([int(row["pause_ms"]) for row in rows])
    if not ends.any() or ends.all():
        raise ValueError(f"Need both positive and negative labels in {split}")
    return features, ends, gaps, len({row["speaker"] for row in rows})


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def fit(features: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-6)
    design = np.column_stack(((features - mean) / scale, np.ones(len(features))))
    weights = np.where(ends, 0.5 / ends.sum(), 0.5 / (~ends).sum())
    coefficients = np.zeros(design.shape[1])
    regularization = np.diag([0.03] * len(FEATURES) + [0.0])
    for _ in range(12):
        scores = sigmoid(design @ coefficients)
        gradient = design.T @ ((scores - ends) * weights) + regularization @ coefficients
        hessian = design.T @ (design * (scores * (1 - scores) * weights)[:, None])
        coefficients -= np.linalg.solve(hessian + regularization, gradient)
    return mean, scale, coefficients


def metrics(scores, ends, gaps, threshold, speakers, baseline_ms) -> dict:
    preview = scores >= threshold
    # A premature transcription attempt does not submit a turn. Count only
    # pauses that reach the predictor and resume before the fixed endpoint.
    resumptions = ~ends & (gaps >= PAUSE_MS) & (gaps < baseline_ms)
    probabilities = scores[ends][:, None] - scores[~ends][None, :]
    saved = np.where(preview[ends], baseline_ms - PAUSE_MS, 0)
    return {
        "speakers": speakers,
        "turn_ends": int(ends.sum()),
        "continuations": int((~ends).sum()),
        "auc": round(float(np.mean((probabilities > 0) + 0.5 * (probabilities == 0))), 4),
        "ends_previewed": int((ends & preview).sum()),
        "resumptions_eligible_for_preview": int(resumptions.sum()),
        "resumptions_previewed": int((resumptions & preview).sum()),
        "mean_head_start_ms_per_end": round(float(saved.mean()), 1),
        "max_head_start_ms": baseline_ms - PAUSE_MS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="directory with the pinned archive and CSV files")
    parser.add_argument("--max-clips", type=int, default=1500)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report, benchmark = make_labels(args.corpus, args.max_clips, args.labels)
    report["source"] = SOURCE
    report["max_clips"] = args.max_clips
    features, ends, _, _ = load_labels(args.labels, "train")
    mean, scale, coefficients = fit(features, ends)

    def predict(split):
        features, ends, gaps, speakers = load_labels(args.labels, split)
        scores = sigmoid(((features - mean) / scale) @ coefficients[:-1] + coefficients[-1])
        return scores, ends, gaps, speakers

    baseline_ms = Settings().vad_silence_ms
    scores, ends, gaps, speakers = predict("validation")
    resumptions = ~ends & (gaps >= PAUSE_MS) & (gaps < baseline_ms)
    threshold = next(
        candidate for candidate in np.linspace(0.50, 1, 101)
        if not resumptions.any()
        or (scores[resumptions] >= candidate).mean() <= MAX_PREVIEW_RATE_ON_HOLDS
    )
    test_scores, test_ends, test_gaps, test_speakers = predict("test")
    report["validation"] = metrics(scores, ends, gaps, threshold, speakers, baseline_ms)
    report["test"] = metrics(
        test_scores, test_ends, test_gaps, threshold, test_speakers, baseline_ms
    )
    report["baseline_ms"] = baseline_ms
    report["preview_ms"] = PAUSE_MS
    report["preview_threshold"] = float(threshold)
    predictor = EndpointModel(mean, scale, coefficients[:-1], float(coefficients[-1]), threshold)
    timings = []
    for context in benchmark:
        start = time.perf_counter_ns()
        predictor.score(endpoint_features(context))
        timings.append((time.perf_counter_ns() - start) / 1e6)
    report["local_inference_ms"] = {
        "median": round(float(np.median(timings)), 3),
        "p95": round(float(np.percentile(timings, 95)), 3),
    }
    model = {
        "source": SOURCE, "license": "CC-BY-SA-4.0",
        "features": FEATURES, "pause_ms": PAUSE_MS, "mean": mean.tolist(),
        "scale": scale.tolist(), "weights": coefficients[:-1].tolist(),
        "bias": float(coefficients[-1]), "preview_threshold": float(threshold),
    }
    args.model.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
