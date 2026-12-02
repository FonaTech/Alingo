from __future__ import annotations

import asyncio
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from cryptography.exceptions import InvalidTag
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import Message, MessageRole, RoomSpeaker, utcnow
from ..security import secret_box
from .audio import audio_service
from .meeting_diarization import SPEAKER_MODEL_ID, load_diarizer, voice_similarity
from .rag import embedding_service
from .voice_activity import FRAME_BYTES, SAMPLE_RATE, VoiceActivity

logger = logging.getLogger(__name__)
PCM_SECOND = SAMPLE_RATE * 2
SPEAKER_WINDOW = PCM_SECOND
SPEAKER_STEP = 15 * FRAME_BYTES
ROOM_AUDIO_CHUNK_SECONDS = 16
room_vectors: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()


@dataclass(frozen=True)
class SpeakerSegment:
    pcm: bytes
    embedding: np.ndarray | None
    start: int = 0
    model_id: str | None = None
    separated: bool = False
    group: int | None = None


def join_room_text(parts: list[str]) -> str:
    text = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if text:
            if text[-1] in "，、":
                part = part.lstrip("，、 ")
            if not ("\u3400" <= text[-1] <= "\u9fff" and "\u3400" <= part[:1] <= "\u9fff") and not (
                part[:1] and part[0] in "，。；：！？,.!?"
            ):
                if text[-1].isascii() and part[:1].isascii():
                    text += " "
        text += part
    return text


def speaker_boundaries(centers: list[int], vectors: np.ndarray, threshold: float) -> list[int]:
    if len(centers) < 2:
        return []
    scores = np.sum(vectors[::2] * vectors[1::2], axis=1)
    cuts: list[int] = []
    for index, offset in sorted(enumerate(centers), key=lambda item: scores[item[0]]):
        if scores[index] >= threshold:
            break
        # An isolated low-similarity window is often a short noise or phonetic transition.
        adjacent = any(
            abs(centers[other] - offset) <= SPEAKER_STEP and scores[other] < threshold + 0.12
            for other in (index - 1, index + 1)
            if 0 <= other < len(centers)
        )
        if adjacent and all(abs(offset - cut) >= SPEAKER_WINDOW for cut in cuts):
            cuts.append(offset)
    return sorted(cuts)


async def diarize_room_pcm(
    pcm: bytes, model_id: str | None, threshold: float
) -> list[SpeakerSegment]:
    native = await asyncio.to_thread(load_diarizer, "live")
    if native is not None:
        try:
            spans, vectors = await asyncio.to_thread(native.meeting_tracks, pcm)
            if spans:
                return [
                    SpeakerSegment(
                        span.pcm or pcm[span.start : span.end],
                        vectors.get(span.speaker),
                        span.start,
                        SPEAKER_MODEL_ID,
                        span.separated,
                        span.speaker if span.clustered else None,
                    )
                    for span in spans
                ]
        except Exception:
            logger.warning("Native speaker segmentation failed", exc_info=True)
    detector = VoiceActivity()
    flags = [
        detector.is_speech(pcm[offset : offset + FRAME_BYTES], min_rms=0.003, track_prosody=False)
        for offset in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES)
    ]
    speech = np.flatnonzero(flags)
    if not len(speech):
        return [SpeakerSegment(pcm, None)]
    start, end = int(speech[0]) * FRAME_BYTES, (int(speech[-1]) + 1) * FRAME_BYTES
    if end - start < PCM_SECOND // 2:
        return [SpeakerSegment(pcm, None)]
    prefix = np.concatenate(([0], np.cumsum(flags, dtype=int)))
    centers = []
    windows = []
    for center in range(start + SPEAKER_WINDOW, end - SPEAKER_WINDOW + 1, SPEAKER_STEP):
        left, middle, right = (
            offset // FRAME_BYTES
            for offset in (center - SPEAKER_WINDOW, center, center + SPEAKER_WINDOW)
        )
        if min(prefix[middle] - prefix[left], prefix[right] - prefix[middle]) < 24:
            continue
        centers.append(center)
        windows.extend(
            (pcm[center - SPEAKER_WINDOW : center], pcm[center : center + SPEAKER_WINDOW])
        )
    try:
        cuts = []
        if windows:
            comparison = np.vstack(
                [
                    await audio_service.speaker_embeddings(
                        windows[start : start + 16], model_id=model_id
                    )
                    for start in range(0, len(windows), 16)
                ]
            )
            cuts = speaker_boundaries(centers, comparison, threshold)
        offsets = [0, *cuts, len(pcm)]
        identity_windows = [
            pcm[max(left, start) : min(right, end, max(left, start) + 4 * PCM_SECOND)]
            for left, right in zip(offsets, offsets[1:], strict=False)
        ]
        identities = await audio_service.speaker_embeddings(identity_windows, model_id=model_id)
        return [
            SpeakerSegment(pcm[left:right], vector, left, model_id)
            for left, right, vector in zip(offsets, offsets[1:], identities, strict=False)
        ]
    except Exception:
        logger.warning(
            "Room speaker identification unavailable; preserving transcript", exc_info=True
        )
        return [SpeakerSegment(pcm, None)]


async def fit_room_speaker(
    db: AsyncSession,
    conversation_id: str,
    embedding: np.ndarray | None,
    model_id: str | None,
    *,
    enroll: bool = True,
    learn: bool = True,
    excluded: frozenset[str] = frozenset(),
) -> RoomSpeaker | None:
    if embedding is None:
        return None
    speakers = list(
        (
            await db.scalars(
                select(RoomSpeaker)
                .where(RoomSpeaker.conversation_id == conversation_id)
                .order_by(RoomSpeaker.created_at)
            )
        ).all()
    )
    matches = []
    aad = b"alingo-room-speaker-v1"
    sample_aad = b"alingo-room-speaker-examples-v1"
    for speaker in speakers:
        if speaker.id in excluded:
            continue
        if speaker.embedding_model != model_id and (
            speaker.embedding_model or model_id == SPEAKER_MODEL_ID
        ):
            continue
        try:
            stored = np.frombuffer(
                secret_box.decrypt(speaker.embedding_ciphertext, aad=aad), dtype=np.float32
            )
        except Exception:
            continue
        if stored.shape != embedding.shape and model_id != SPEAKER_MODEL_ID:
            continue
        similarity = voice_similarity(stored, embedding)
        if similarity is None:
            continue
        examples = np.empty((0, stored.size), dtype=np.float32)
        if speaker.embedding_examples_ciphertext:
            try:
                examples = np.frombuffer(
                    secret_box.decrypt(speaker.embedding_examples_ciphertext, aad=sample_aad),
                    dtype=np.float32,
                ).reshape(-1, stored.size)
            except (InvalidTag, ValueError, TypeError):
                pass
        compatible = [
            score
            for sample in examples
            if (score := voice_similarity(sample, embedding)) is not None
        ]
        similarity = 0.78 * similarity + 0.22 * max(compatible) if compatible else similarity
        matches.append((similarity, speaker, stored, examples))
    matches.sort(key=lambda match: match[0], reverse=True)
    threshold = get_settings().speaker_diarization_threshold
    if matches:
        similarity, best, stored, examples = matches[0]
        margin = similarity - matches[1][0] if len(matches) > 1 else 1.0
        if similarity >= threshold and margin >= 0.06:
            if learn and similarity >= min(0.95, threshold + 0.10):
                if stored.shape == embedding.shape:
                    centroid = stored * min(best.sample_count, 20) + embedding
                    centroid /= np.linalg.norm(centroid)
                    examples = np.vstack((examples[-3:], embedding))
                elif embedding.size > stored.size:
                    # The primary encoder is unchanged. Add the new signature after
                    # a high-confidence match to an existing room profile.
                    centroid = embedding
                    examples = embedding[None].copy()
                else:
                    return best
                best.sample_count += 1
                best.embedding_ciphertext = secret_box.encrypt(centroid.tobytes(), aad=aad)
                best.embedding_examples_ciphertext = secret_box.encrypt(
                    examples.tobytes(), aad=sample_aad
                )
                best.updated_at = utcnow()
            return best
        if similarity >= threshold - 0.10:
            return None

    if not enroll:
        return None

    labels = {speaker.label for speaker in speakers}
    number = len(speakers) + 1
    while f"发言者 {number}" in labels:
        number += 1
    speaker = RoomSpeaker(
        conversation_id=conversation_id,
        label=f"发言者 {number}",
        embedding_ciphertext=secret_box.encrypt(embedding.tobytes(), aad=aad),
        embedding_model=model_id,
        embedding_examples_ciphertext=secret_box.encrypt(embedding.tobytes(), aad=sample_aad),
    )
    db.add(speaker)
    await db.flush()
    return speaker


def _terms(value: str) -> set[str]:
    terms = set()
    for word in re.findall(r"[\u3400-\u9fff]+|[^\W\u3400-\u9fff]+", value.casefold()):
        if "\u3400" <= word[0] <= "\u9fff":
            terms.update(word[index : index + 2] for index in range(max(1, len(word) - 1)))
        elif len(word) >= 2:
            terms.add(word)
    return terms


async def search_room_transcript(
    db: AsyncSession,
    conversation_id: str,
    query: str,
    limit: int = 8,
    *,
    exclude_id: str | None = None,
    semantic: bool = False,
) -> list[dict]:
    terms = _terms(query)
    results = await db.execute(
        select(
            Message.id,
            Message.created_at,
            Message.content,
            Message.detected_language,
            Message.speaker_label,
            Message.audio_start_ms,
            Message.capture_mode,
            Message.capture_source,
            RoomSpeaker.id,
            RoomSpeaker.display_name,
            RoomSpeaker.role_name,
            RoomSpeaker.identity_hint,
        )
        .outerjoin(RoomSpeaker, RoomSpeaker.id == Message.speaker_id)
        .where(
            Message.conversation_id == conversation_id,
            Message.role == MessageRole.USER,
            Message.content != "",
            Message.superseded_at.is_(None),
            Message.id != (exclude_id or ""),
        )
        .order_by(Message.created_at.desc())
    )
    ranked: list[tuple[float, dict]] = []
    recent: list[dict] = []
    needle = query.strip().casefold()
    for (
        msg_id,
        created,
        content,
        language,
        label,
        audio_start_ms,
        capture_mode,
        capture_source,
        speaker_id,
        name,
        role,
        hint,
    ) in results:
        speaker = name or label or "参与者"
        identity = f"{speaker} {role or ''} {hint or ''} {capture_source or ''}"
        identity_terms = _terms(identity)
        score = len(terms & _terms(content)) + 2 * len(terms & identity_terms)
        if needle:
            score += 3 * (needle in identity.casefold()) + 2 * (needle in content.casefold())
        item = {
            "message_id": msg_id,
            "created_at": created.isoformat(),
            "text": content,
            "language": language,
            "speaker_id": speaker_id,
            "speaker": speaker,
            "role": role,
            "audio_start_ms": audio_start_ms,
            "capture_mode": capture_mode,
            "capture_source": capture_source,
        }
        if len(recent) < 20:
            recent.append(item)
        if score or not query:
            ranked.append((float(score), item))
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    if semantic and needle:
        candidates = {item["message_id"]: item for item in (*[r[1] for r in ranked[:16]], *recent)}
        by_id = {item["message_id"]: score for score, item in ranked}
        try:
            async with asyncio.timeout(0.75):
                similarities = await _semantic_scores(query, list(candidates.values()))
            ranked = [
                (
                    by_id.get(msg_id, 0) + 3 * max(0, similarities.get(msg_id, 0.0) - 0.65),
                    item,
                )
                for msg_id, item in candidates.items()
                if msg_id in by_id or similarities.get(msg_id, 0.0) >= 0.70
            ] + [(score, item) for score, item in ranked if item["message_id"] not in candidates]
            ranked.sort(key=lambda entry: entry[0], reverse=True)
        except (TimeoutError, RuntimeError, ValueError, OSError):
            logger.debug("Room semantic ranking unavailable", exc_info=True)
    return [entry[1] for entry in ranked[:limit]]


async def _semantic_scores(query: str, items: list[dict]) -> dict[str, float]:
    if not items:
        return {}
    keys = [
        (
            item["message_id"],
            f"{item['speaker']} {item['role'] or ''} {item['capture_source'] or ''} "
            f"{item['text'][:900]}",
        )
        for item in items
    ]
    missing = [key for key in keys if key not in room_vectors]
    query_vector, passages = await asyncio.gather(
        embedding_service.embed([query], query=True),
        embedding_service.embed([key[1] for key in missing]),
    )
    width = query_vector.shape[1]
    room_vectors.update(zip(missing, passages, strict=True))
    scores = {}
    for key in keys:
        vector = room_vectors.get(key)
        if vector is not None and vector.shape == (width,):
            room_vectors.move_to_end(key)
            scores[key[0]] = float(np.dot(query_vector[0], vector))
    while len(room_vectors) > 512:
        room_vectors.popitem(last=False)
    return scores
