#!/usr/bin/env python3
"""Train and evaluate a local end-of-turn head using labelled audio."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
import time
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from alingo.services.multilingual_endpoint import (
    PROSODY_FEATURES,
    Classifier,
    neural_logit,
    prosody_features,
    sigmoid,
)
from alingo.services.smart_turn import NEURAL_CONTEXT_BYTES, SmartTurn
from alingo.services.turn_endpoint import FEATURES, PAUSE_MS, load_endpoint_model
from alingo.services.voice_activity import FRAME_BYTES, SAMPLE_RATE, VoiceActivity, resample_pcm

SOURCE_URLS = {
    "pipecat": {
        "train": "https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train/tree/a6f945a",
        "test": "https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test/tree/c195b72",
        "license": "CC-BY-4.0",
    },
    "ascend": {
        "source": "https://huggingface.co/datasets/CAiRE/ASCEND/tree/8373177a94199e0dfb50c480f3cef49aae9a88b0",
        "license": "CC-BY-SA-4.0",
    },
    "tamil-eot": {
        "test": "https://huggingface.co/datasets/santhosh-005/tamil-eot/tree/f498831",
        "license": "CC-BY-4.0",
    },
}
NEGATIVE_PREVIEW_TARGET = 0.10


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    source: str
    group: str
    language: str
    label: bool
    synthetic: bool
    pcm: bytes
    augmented: bool = False


def trim_to_speech(pcm: bytes) -> bytes:
    pcm = pcm[-NEURAL_CONTEXT_BYTES:]
    pcm = pcm[: len(pcm) // FRAME_BYTES * FRAME_BYTES]
    start = max(0, len(pcm) - 120 * FRAME_BYTES)
    vad = VoiceActivity()
    last = 0
    for offset in range(start, len(pcm), FRAME_BYTES):
        if vad.is_speech(pcm[offset : offset + FRAME_BYTES], min_rms=0.003, track_prosody=False):
            last = offset + FRAME_BYTES
    return pcm[:last]


def decode(raw: bytes) -> bytes:
    audio, rate = sf.read(io.BytesIO(raw), dtype="int16", always_2d=True)
    mono = audio[:, 0] if audio.shape[1] == 1 else audio.mean(axis=1)
    # Allow enough leading samples for resampling, then cap the input window.
    pcm = mono[-8 * rate :].astype("<i2").tobytes()
    return trim_to_speech(resample_pcm(pcm, rate))


def pipecat(corpus: Path):
    columns = ["id", "language", "endpoint_bool", "synthetic", "dataset", "audio"]
    for role in ("train", "test"):
        path = corpus / f"smart-{role}.sample.parquet"
        reader = pq.ParquetFile(path)
        for batch in reader.iter_batches(batch_size=32, columns=columns):
            for row in batch.to_pylist():
                if row["endpoint_bool"] is None:
                    continue
                key = row["id"]
                # Deterministic subset of the upstream training shard for local validation.
                held_out = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 5 == 0
                split = "validation" if role == "train" and held_out else role
                yield Example(
                    key,
                    split,
                    "pipecat",
                    row["dataset"],
                    row["language"],
                    row["endpoint_bool"],
                    bool(row["synthetic"]),
                    decode(row["audio"]["bytes"]),
                )


def tamil(corpus: Path):
    path = corpus / "tamil-test.sample.parquet"
    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(
        batch_size=32, columns=["sid", "call", "language", "endpoint_bool", "audio"]
    ):
        for row in batch.to_pylist():
            yield Example(
                row["sid"],
                "test",
                "tamil-eot",
                row["call"],
                row["language"],
                row["endpoint_bool"],
                False,
                decode(row["audio"]["bytes"]),
            )


def ascend(archive: Path, labels: Path):
    by_clip: defaultdict[str, list[dict]] = defaultdict(list)
    with labels.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            by_clip[row["clip"]].append(row)
    with tarfile.open(archive, "r|bz2") as source:
        for member in source:
            name = Path(member.name).name
            rows = by_clip.pop(name, None)
            if rows:
                content = source.extractfile(member)
                if content is None:
                    raise ValueError(f"ASCEND file missing from archive: {name}")
                with wave.open(io.BytesIO(content.read()), "rb") as wav:
                    if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (
                        16000,
                        2,
                        1,
                    ):
                        raise ValueError(f"Invalid ASCEND sample {name}")
                    pcm = wav.readframes(wav.getnframes())
                for row in rows:
                    end = int(row["boundary_ms"]) * SAMPLE_RATE * 2 // 1000
                    yield Example(
                        f"{name}@{end}",
                        row["split"],
                        "ascend",
                        row["speaker"],
                        "zho",
                        row["label"] == "speaker_change",
                        False,
                        pcm[max(0, end - NEURAL_CONTEXT_BYTES) : end],
                    )
            if not by_clip:
                break
    if by_clip:
        raise ValueError(f"ASCEND archive lacked {len(by_clip)} labelled recordings")


def augmented(pcm: bytes, clip_id: str) -> bytes:
    rng = np.random.default_rng(int(hashlib.sha256(clip_id.encode()).hexdigest()[-12:], 16))
    signal = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    level = np.sqrt(np.mean(signal**2))
    noise = rng.normal(0, level * 10 ** (-rng.uniform(18, 28) / 20), signal.shape)
    result = (signal + noise) * rng.uniform(0.55, 1.1)
    return result.clip(-32768, 32767).astype("<i2").tobytes()


def feature_rows(examples, encoder: SmartTurn, workers: int):
    seen: set[tuple[str, str]] = set()

    def filtered():
        for example in examples:
            key = (example.source, example.id)
            if key in seen:
                raise ValueError(f"Duplicate labelled sample: {key}")
            seen.add(key)
            if len(example.pcm) < 8 * FRAME_BYTES:
                continue
            yield example
            if (
                example.split == "train"
                and int(hashlib.sha256(example.id.encode()).hexdigest()[:6], 16) % 4 == 0
            ):
                yield Example(
                    example.id,
                    example.split,
                    example.source,
                    example.group,
                    example.language,
                    example.label,
                    example.synthetic,
                    augmented(example.pcm, example.id),
                    True,
                )

    def extract(item):
        start = time.perf_counter_ns()
        signals = prosody_features(item.pcm)
        acoustic = encoder.score(item.pcm)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        return (
            item.id,
            item.split,
            item.source,
            item.group,
            item.language,
            item.label,
            item.synthetic,
            item.augmented,
            signals,
            acoustic,
            elapsed,
        )

    queue = iter(filtered())
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(queue, 48)):
            rows.extend(pool.map(extract, batch))
            if len(rows) % 480 == 0:
                print(f"Extracted {len(rows)} labelled audio windows", flush=True)
    return rows


def fit(x, y, sample_weight, hidden_size: int = 0, teacher: bool = False) -> Classifier:
    mean = np.average(x, axis=0, weights=sample_weight)
    scale = np.average((x - mean) ** 2, axis=0, weights=sample_weight) ** 0.5
    scale = np.maximum(scale, 1e-6)
    values = np.clip((x - mean) / scale, -8, 8)
    if hidden_size:
        rng = np.random.default_rng(6241)
        params = [
            rng.normal(0, 0.14, (x.shape[1], hidden_size)),
            np.zeros(hidden_size),
            rng.normal(0, 0.08, hidden_size),
            np.zeros(1),
        ]
        moments = [np.zeros_like(value) for value in params]
        variance = [np.zeros_like(value) for value in params]
        for step in range(1, 221):
            w1, b1, w2, bias = params
            hidden = np.tanh(values @ w1 + b1)
            residual = (sigmoid(hidden @ w2 + bias) - y) * sample_weight
            previous = (residual[:, None] * w2) * (1 - hidden**2)
            gradients = [
                values.T @ previous + 0.009 * w1,
                previous.sum(axis=0),
                hidden.T @ residual + 0.009 * w2,
                np.array([residual.sum()]),
            ]
            for weight, moment, second, gradient in zip(
                params, moments, variance, gradients, strict=True
            ):
                moment[...] = 0.9 * moment + 0.1 * gradient
                second[...] = 0.999 * second + 0.001 * gradient**2
                weight -= (
                    0.008
                    * (moment / (1 - 0.9**step))
                    / ((second / (1 - 0.999**step)) ** 0.5 + 1e-8)
                )
        return Classifier(mean, scale, w2, float(bias[0]), 0.5, w1, b1)

    design = np.column_stack((values, np.ones(len(values))))
    penalty = np.full(design.shape[1], 0.035)
    penalty[-1] = 0.001
    prior = np.zeros_like(penalty)
    if teacher:
        prior[-2] = scale[-1]
        prior[-1] = mean[-1]
        penalty[-2] = 0.014
    weights = prior.copy()
    for _ in range(16):
        probabilities = sigmoid(design @ weights)
        curvature = probabilities * (1 - probabilities) * sample_weight
        gradient = design.T @ ((probabilities - y) * sample_weight) + penalty * (weights - prior)
        weights -= np.linalg.solve(
            design.T @ (design * curvature[:, None]) + np.diag(penalty), gradient
        )
    return Classifier(mean, scale, weights[:-1], float(weights[-1]), 0.5)


def choose_threshold(scores, ends):
    holds = np.sort(scores[~ends])[::-1]
    max_previews = int(len(holds) * NEGATIVE_PREVIEW_TARGET)
    return max(0.5, float(np.nextafter(holds[max_previews], np.inf)))


def summarize(scores, ends, threshold):
    total = len(ends)
    positives = int(ends.sum())
    negatives = total - positives
    predicts = scores >= threshold
    tp = int(np.sum(predicts & ends))
    fp = int(np.sum(predicts & ~ends))
    area = None
    balanced = None
    if positives and negatives:
        delta = scores[ends][:, None] - scores[~ends][None, :]
        area = round(float(np.mean((delta > 0) + 0.5 * (delta == 0))), 4)
        balanced = round((tp / positives + 1 - fp / negatives) / 2, 4)
    return {
        "samples": total,
        "turn_ends": positives,
        "continues": negatives,
        "auc": area,
        "balanced_accuracy": balanced,
        "accuracy": round((tp + negatives - fp) / total, 4),
        "ends_previewed": tp,
        "continues_previewed": fp,
        "end_recall": round(tp / positives, 4) if positives else None,
        "continue_preview_rate": round(fp / negatives, 4) if negatives else None,
    }


def model_json(model, threshold):
    payload = {
        "mean": model.mean.tolist(),
        "scale": model.scale.tolist(),
        "output_weights": model.output_weights.tolist(),
        "output_bias": model.output_bias,
        "threshold": threshold,
    }
    if model.hidden_weights is not None:
        payload["hidden_weights"] = model.hidden_weights.tolist()
        payload["hidden_bias"] = model.hidden_bias.tolist()
    return payload


def select_head(candidates, labels, validation, validation_sources):
    def quality(scores):
        results = [
            summarize(scores[mask], labels[mask], 0.5)["auc"]
            for mask in (
                validation & (validation_sources == name)
                for name in np.unique(validation_sources[validation])
            )
            if len(set(labels[mask])) == 2
        ]
        return float(np.mean(results))

    return max(candidates, key=lambda name: quality(candidates[name][0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="directory with .sample.parquet files")
    parser.add_argument("--ascend-archive", type=Path, required=True)
    parser.add_argument("--ascend-labels", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--features-cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    keys = (
        "id",
        "split",
        "source",
        "group",
        "language",
        "label",
        "synthetic",
        "augmented",
        "signals",
        "acoustic",
        "inference_ms",
    )
    if not args.features_cache.exists():
        examples = chain(
            pipecat(args.corpus),
            ascend(args.ascend_archive, args.ascend_labels),
            tamil(args.corpus),
        )
        rows = feature_rows(examples, SmartTurn(str(args.encoder)), args.workers)
        np.savez_compressed(
            args.features_cache,
            **dict(zip(keys, map(np.array, zip(*rows, strict=True)), strict=True)),
        )
    with np.load(args.features_cache) as cache:
        data = {key: cache[key] for key in keys}

    split, source, lang, labels = (data[key] for key in ("split", "source", "language", "label"))
    train, validation, test = (split == role for role in ("train", "validation", "test"))
    signals, acoustic = data["signals"], data["acoustic"]
    combined = np.column_stack((signals, neural_logit(acoustic)))
    subset = np.where(data["synthetic"], "synthetic", "human")
    groups = list(zip(source[train], subset[train], labels[train], strict=True))
    strata = Counter(groups)
    weights = np.array([1.0 / strata[key] for key in groups])
    weights /= weights.sum()

    def fit_candidates(values, teacher=False):
        candidates = {}
        for hidden in (0, 16):
            head = fit(values[train], labels[train], weights, hidden, teacher)
            name = "mlp-16" if hidden else "linear"
            candidates[name] = (head.scores(values), head)
        return candidates

    prosody_candidates = fit_candidates(signals)
    fusion_candidates = fit_candidates(combined, teacher=True)
    prosody_version = select_head(prosody_candidates, labels, validation, source)
    fusion_version = select_head(fusion_candidates, labels, validation, source)
    prosody_scores, prosody_head = prosody_candidates[prosody_version]
    fusion_scores, fusion_head = fusion_candidates[fusion_version]
    original = load_endpoint_model()
    if original is None:
        raise ValueError("Original Mandarin endpoint model required for the comparison")
    logits = (signals[:, : len(FEATURES)] - original.mean) / original.scale @ original.weights
    original_scores = sigmoid(logits + original.bias)
    scores = {
        "original": original_scores,
        "smart_turn_3_2": acoustic,
        "multilingual_prosody": prosody_scores,
        "multilingual_fusion": fusion_scores,
    }
    thresholds = {
        key: choose_threshold(out[validation], labels[validation]) for key, out in scores.items()
    }
    deployed_thresholds = thresholds | {"original": original.preview_threshold}
    validation_masks = {
        name: validation & (source == name) for name in sorted(set(source[validation]))
    }
    corpus_thresholds = {
        key: {
            name: choose_threshold(scores[key][mask], labels[mask])
            for name, mask in validation_masks.items()
        }
        for key in ("smart_turn_3_2", "multilingual_prosody", "multilingual_fusion")
    }
    deployed_thresholds.update(
        {key: max(values.values()) for key, values in corpus_thresholds.items()}
    )

    def evaluate(mask, thresholds_to_use):
        return {
            key: summarize(out[mask], labels[mask], thresholds_to_use[key])
            for key, out in scores.items()
        }

    report = {
        "source_files": {
            name: json.loads((args.corpus / f"{name}.groups.json").read_text())
            for name in ("smart-train", "smart-test", "tamil-test")
        },
        "sources": SOURCE_URLS,
        "encoder_sha256": hashlib.sha256(args.encoder.read_bytes()).hexdigest(),
        "preview_pause_ms": PAUSE_MS,
        "validation_target_continue_preview_rate": NEGATIVE_PREVIEW_TARGET,
        "thresholds_at_same_validation_target": thresholds,
        "calibration_thresholds_by_corpus": corpus_thresholds,
        "deployed_thresholds": deployed_thresholds,
        "headline": {
            "validation": evaluate(validation, deployed_thresholds),
            "test": evaluate(test, deployed_thresholds),
            "test_at_same_validation_target": evaluate(test, thresholds),
        },
        "validation_by_corpus": {
            name: evaluate(mask, deployed_thresholds) for name, mask in validation_masks.items()
        },
        "training": {
            "audio_examples": int((train & ~data["augmented"]).sum()),
            "augmented_examples": int((train & data["augmented"]).sum()),
            "validation_clips": int(validation.sum()),
            "test_clips": int(test.sum()),
            "training_languages": sorted(set(lang[train])),
            "test_languages": sorted(set(lang[test])),
            "source_counts_by_split": {
                role: dict(Counter(source[(split == role) & ~data["augmented"]]))
                for role in ("train", "validation", "test")
            },
        },
        "selected_heads": {"prosody": prosody_version, "fusion": fusion_version},
        "heldout_by_corpus": {
            name: evaluate(test & (source == name), deployed_thresholds)
            for name in sorted(set(source[test]))
        },
        "heldout_by_language": {
            name: evaluate(test & (lang == name), deployed_thresholds)
            for name in sorted(set(lang[test]))
        },
        "heldout_by_audio_origin": {
            name: evaluate(test & (subset == name), deployed_thresholds)
            for name in sorted(set(subset[test]))
        },
        "test_audio_groups": {
            "ascend_speakers": len(set(data["group"][test & (source == "ascend")])),
            "tamil_calls": len(set(data["group"][test & (source == "tamil-eot")])),
        },
        "parallel_feature_extraction_ms": {
            "median": round(float(np.median(data["inference_ms"])), 2),
            "p95": round(float(np.percentile(data["inference_ms"], 95)), 2),
            "workers": args.workers,
        },
    }
    artifact = {
        "features": PROSODY_FEATURES,
        "sources": SOURCE_URLS,
        "license": "CC-BY-SA-4.0",
        "prosody": model_json(prosody_head, deployed_thresholds["multilingual_prosody"]),
        "fusion": model_json(fusion_head, deployed_thresholds["multilingual_fusion"]),
    }
    args.model.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({"training": report["training"], "test": report["headline"]["test"]}, indent=2)
    )


if __name__ == "__main__":
    main()
