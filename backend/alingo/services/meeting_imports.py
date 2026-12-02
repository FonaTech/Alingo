from __future__ import annotations

import asyncio
import json
import logging
import mmap
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import select, update

from ..config import get_settings
from ..db import SessionLocal
from ..models import (
    AudioAsset,
    Conversation,
    MeetingImport,
    Message,
    MessageRole,
    RoomSpeaker,
    User,
    utcnow,
)
from .assets import asset_store
from .audio import audio_service, pcm_to_wav
from .meeting_diarization import (
    PCM_SECOND,
    SPEAKER_MODEL_ID,
    MeetingTrack,
    load_diarizer,
    split_for_transcription,
)
from .model_catalog import model_catalog_service
from .room_transcript import fit_room_speaker, join_room_text
from .transcription import clean_transcript, transcript_similarity

logger = logging.getLogger(__name__)
MEDIA_SUFFIXES = {
    ".aac",
    ".aiff",
    ".avi",
    ".flac",
    ".m4a",
    ".mkv",
    ".mov",
    ".mp3",
    ".mp4",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}
MAX_SECONDS = 2 * 60 * 60
BLOCK_SECONDS = 8 * 60


@dataclass(frozen=True)
class ImportTurn:
    start: int
    end: int
    group: int
    vector: np.ndarray | None
    text: str
    raw: str
    language: str
    separated: bool = False
    pcm: bytes | None = None


class ImportFailure(Exception):
    pass


def import_directory() -> Path:
    directory = get_settings().data_dir / "meeting-imports"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


async def decode_media(source: Path, target: Path) -> None:
    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "aac,aiff,avi,flac,matroska,webm,mov,mp3,ogg,wav",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-t",
        str(MAX_SECONDS + 1),
        "-f",
        "s16le",
        str(target),
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(420):
            _, errors = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        logger.info(
            "Meeting media could not be decoded: %s", errors[-400:].decode(errors="replace")
        )
        raise ImportFailure("无法读取音轨。请检查文件是否有声音，或另存为 WAV、MP3、MP4 再上传。")


class MeetingImports:
    def __init__(self) -> None:
        self.tasks: dict[str, asyncio.Task] = {}
        self.worker = asyncio.Lock()

    def start(self, job_id: str) -> None:
        if job_id not in self.tasks:
            self.tasks[job_id] = asyncio.create_task(
                self._run(job_id), name=f"meeting-import-{job_id}"
            )

    async def resume(self) -> None:
        async with SessionLocal() as db:
            pending = await db.scalars(
                select(MeetingImport.id).where(MeetingImport.status.in_(("queued", "processing")))
            )
            for job_id in pending:
                self.start(job_id)

    async def stop(self) -> None:
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def discard(self, ids: list[str]) -> None:
        tasks = [self.tasks[job_id] for job_id in ids if job_id in self.tasks]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if ids:
            directory = import_directory()
            for job_id in ids:
                for suffix in ("media", "pcm", "ranges.json"):
                    (directory / f"{job_id}.{suffix}").unlink(missing_ok=True)

    async def _run(self, job_id: str) -> None:
        folder = import_directory()
        source, decoded = folder / f"{job_id}.media", folder / f"{job_id}.pcm"
        ranges_file = folder / f"{job_id}.ranges.json"
        finished = False
        try:
            async with self.worker:
                async with SessionLocal() as db:
                    job = await db.get(MeetingImport, job_id)
                    if not job or job.status not in {"queued", "processing"}:
                        finished = True
                        return
                    conversation = await db.get(Conversation, job.conversation_id)
                    if not conversation or not source.is_file():
                        raise ImportFailure("待处理的录音文件已找不到。")
                    owner = await db.get(User, conversation.owner_user_id)
                    asr_models = []
                    for stage in ("asr_primary", "asr_secondary"):
                        choice = model_catalog_service.resolve_local_preferences(
                            owner.pipeline_models or {} if owner else {}, stage
                        )
                        if choice and choice.adapter != "disabled" and choice.id not in asr_models:
                            asr_models.append(choice.id)
                    job.status, job.processed_ms, job.segments = "processing", 0, 0
                    await db.commit()
                replacements = job.replacement_ids or []
                ranges = json.loads(ranges_file.read_text(encoding="utf-8")) if replacements else {}
                diarizer = await asyncio.to_thread(load_diarizer, "import")
                if diarizer is None:
                    raise ImportFailure("本机的会议声纹模型尚未就绪。")
                await decode_media(source, decoded)
                size = decoded.stat().st_size
                if size < PCM_SECOND // 2:
                    raise ImportFailure("文件没有足够长的音频。")
                if size > MAX_SECONDS * PCM_SECOND:
                    raise ImportFailure("音频超过两小时，请拆成几个文件上传。")
                await self._progress(job_id, duration_ms=size // 32)
                turns: list[ImportTurn] = []
                identified: list[ImportTurn] = []
                last_update = asyncio.get_running_loop().time()
                with (
                    decoded.open("rb") as stream,
                    mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as audio,
                ):
                    for block_index, base in enumerate(range(0, size, BLOCK_SECONDS * PCM_SECOND)):
                        end = min(size, base + BLOCK_SECONDS * PCM_SECOND)
                        pcm = audio[base:end]
                        analyze = diarizer.analyze if replacements else diarizer.meeting_tracks
                        spans, vectors = await asyncio.to_thread(analyze, pcm)
                        for span in spans:
                            group = block_index * 100000 + span.speaker
                            vector = vectors.get(span.speaker)
                            if replacements:
                                identified.append(
                                    ImportTurn(
                                        base + span.start,
                                        base + span.end,
                                        group,
                                        vector,
                                        "",
                                        "",
                                        conversation.language,
                                    )
                                )
                                continue
                            texts, raws = [], []
                            language = conversation.language
                            assert isinstance(span, MeetingTrack)
                            clean_audio = span.pcm
                            samples = clean_audio or pcm[span.start : span.end]
                            separated = span.separated
                            for left, right in split_for_transcription(samples, 0, len(samples)):
                                result = await audio_service.transcribe_ensemble(
                                    samples[left:right],
                                    conversation.language,
                                    ensemble=False,
                                    model_ids=asr_models,
                                )
                                text = clean_transcript(result.primary_text)
                                if text:
                                    texts.append(text)
                                    raws.append(result.primary_text)
                                    language = result.language
                            if texts:
                                turns.append(
                                    ImportTurn(
                                        base + span.start,
                                        base + span.end,
                                        group,
                                        vector,
                                        join_room_text(texts),
                                        join_room_text(raws),
                                        language,
                                        separated,
                                        clean_audio if conversation.retain_audio else None,
                                    )
                                )
                            if asyncio.get_running_loop().time() - last_update >= 2:
                                await self._progress(
                                    job_id,
                                    processed_ms=(base + span.end) // 32,
                                    segments=len(turns),
                                )
                                last_update = asyncio.get_running_loop().time()
                        await self._progress(job_id, processed_ms=end // 32, segments=len(turns))
                    if replacements:
                        turns = await self._relabel(
                            replacements, ranges, identified, audio, asr_models
                        )
                    if not turns:
                        raise ImportFailure("没有识别出可转写的发言。")
                    await self._save(job_id, turns, audio, size)
                finished = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Meeting import failed")
            message = (
                str(exc)
                if isinstance(exc, ImportFailure)
                else "本地转写失败，请检查语音服务后重试。"
            )
            await self._progress(job_id, status="failed", error=message)
            finished = True
        finally:
            if finished:
                source.unlink(missing_ok=True)
                ranges_file.unlink(missing_ok=True)
            decoded.unlink(missing_ok=True)
            self.tasks.pop(job_id, None)

    @staticmethod
    async def _relabel(
        ids: list[str],
        ranges: dict,
        spans: list[ImportTurn],
        audio: mmap.mmap,
        asr_models: list[str],
    ) -> list[ImportTurn]:
        async with SessionLocal() as db:
            originals = {
                item.id: item
                for item in (await db.scalars(select(Message).where(Message.id.in_(ids)))).all()
            }
        turns = []
        for key, (start, end) in ranges.items():
            if key not in originals or key not in ids:
                raise ImportFailure("原始转写缺失，未替换会议记录。")
            original = originals[key]
            language = original.detected_language or "auto"
            pieces = [
                (max(start, span.start), min(end, span.end), span)
                for span in spans
                if start < span.end and span.start < end and span.vector is not None
            ]
            support = Counter()
            for left, right, span in pieces:
                support[span.group] += right - left
            informative = [
                (left, right, span)
                for left, right, span in pieces
                if right - left >= PCM_SECOND * 0.85 and support[span.group] >= PCM_SECOND
            ]
            if len({span.group for _, _, span in informative}) >= 2:
                split = []
                for left, right, span in informative:
                    result = await audio_service.transcribe_ensemble(
                        audio[left:right],
                        language,
                        model_ids=asr_models,
                        ensemble=False,
                    )
                    text = clean_transcript(result.primary_text)
                    if text:
                        split.append(
                            ImportTurn(
                                left,
                                right,
                                span.group,
                                span.vector,
                                text,
                                result.primary_text,
                                result.language,
                            )
                        )
                recombined = join_room_text([turn.text for turn in split])
                if (
                    len({turn.group for turn in split}) >= 2
                    and len(recombined) >= 0.9 * len(original.content)
                    and transcript_similarity(recombined, original.content) >= 0.70
                ):
                    turns.extend(split)
                    continue
            primary = support.most_common(1)
            dominant = (
                primary[0][0]
                if primary and primary[0][1] >= max(PCM_SECOND * 0.6, sum(support.values()) * 0.68)
                else -1
            )
            vector = next((span.vector for _, _, span in pieces if span.group == dominant), None)
            turns.append(
                ImportTurn(
                    start,
                    end,
                    dominant,
                    vector,
                    original.content,
                    original.transcript_raw or original.content,
                    language,
                )
            )
        return sorted(turns, key=lambda item: item.start)

    @staticmethod
    async def _progress(job_id: str, **changes) -> None:
        async with SessionLocal() as db:
            await db.execute(
                update(MeetingImport).where(MeetingImport.id == job_id).values(**changes)
            )
            await db.commit()

    @staticmethod
    async def _save(job_id: str, turns: list[ImportTurn], audio: mmap.mmap, size: int) -> None:
        asset_keys: list[str] = []
        try:
            async with SessionLocal() as db:
                job = await db.get(MeetingImport, job_id)
                if not job:
                    return
                conversation = await db.get(Conversation, job.conversation_id)
                if not conversation:
                    return
                replacement_ids = job.replacement_ids or []
                earlier = []
                if replacement_ids:
                    earlier = list(
                        (
                            await db.scalars(
                                select(Message).where(
                                    Message.id.in_(replacement_ids),
                                    Message.conversation_id == conversation.id,
                                    Message.superseded_at.is_(None),
                                )
                            )
                        ).all()
                    )
                    if len(earlier) != len(replacement_ids):
                        raise ImportFailure("原始录音转写已经重整，请刷新房间。")
                    if sum(len(item.text) for item in turns) < 0.75 * sum(
                        len(item.content) for item in earlier
                    ):
                        raise ImportFailure("重整后的转写覆盖不足，已保留原有记录。")
                origin = (
                    min(item.created_at for item in earlier)
                    if earlier
                    else job.created_at - timedelta(milliseconds=size // 32)
                )
                support = Counter()
                separated_groups = {turn.group for turn in turns if turn.separated}
                cooccurring: dict[int, set[int]] = defaultdict(set)
                overlapping: list[ImportTurn] = []
                for turn in turns:
                    support[turn.group] += turn.end - turn.start
                    if turn.separated:
                        overlapping = [item for item in overlapping if item.end > turn.start]
                        for other in overlapping:
                            if other.group != turn.group:
                                cooccurring[other.group].add(turn.group)
                                cooccurring[turn.group].add(other.group)
                        overlapping.append(turn)
                identities: dict[int, RoomSpeaker | None] = {}
                messages: list[tuple[Message, int, int]] = []
                clips: list[tuple[Message, ImportTurn]] = []
                for turn in turns:
                    if turn.group not in identities:
                        identities[turn.group] = await fit_room_speaker(
                            db,
                            conversation.id,
                            turn.vector,
                            SPEAKER_MODEL_ID,
                            enroll=turn.group in separated_groups
                            or support[turn.group] >= 3 * PCM_SECOND,
                            excluded=frozenset(
                                identities[group].id
                                for group in cooccurring[turn.group]
                                if identities.get(group) is not None
                            ),
                        )
                    speaker = identities[turn.group]
                    previous = messages[-1][0] if messages else None
                    if (
                        speaker
                        and previous
                        and previous.speaker_id == speaker.id
                        and turn.start - messages[-1][2] <= 2 * PCM_SECOND
                        and turn.end - messages[-1][1] <= 90 * PCM_SECOND
                    ):
                        previous.content = join_room_text([previous.content, turn.text])
                        previous.transcript_raw = join_room_text(
                            [previous.transcript_raw or "", turn.raw]
                        )
                        previous.audio_end_ms = turn.end // 32
                        previous.overlap_separated = previous.overlap_separated or turn.separated
                        messages[-1] = (previous, messages[-1][1], turn.end)
                        clips.append((previous, turn))
                        continue
                    message = Message(
                        conversation_id=conversation.id,
                        author_user_id=job.author_user_id,
                        role=MessageRole.USER,
                        content=turn.text,
                        transcript_raw=turn.raw,
                        detected_language=turn.language,
                        speaker_id=speaker.id if speaker else None,
                        speaker_label=(speaker.display_name or speaker.label)
                        if speaker
                        else "未辨识发言者",
                        meeting_import_id=job.id,
                        audio_start_ms=turn.start // 32,
                        audio_end_ms=turn.end // 32,
                        overlap_separated=turn.separated,
                        created_at=origin + timedelta(milliseconds=turn.start // 32),
                    )
                    db.add(message)
                    messages.append((message, turn.start, turn.end))
                    clips.append((message, turn))
                await db.flush()
                if conversation.retain_audio and job.author_user_id and not earlier:
                    for message, turn in clips:
                        wav = pcm_to_wav(turn.pcm or audio[turn.start : turn.end])
                        key, digest = asset_store.put(job.author_user_id, wav, suffix=".wav")
                        asset_keys.append(key)
                        db.add(
                            AudioAsset(
                                owner_user_id=job.author_user_id,
                                conversation_id=conversation.id,
                                message_id=message.id,
                                kind="user_utterance",
                                storage_key=key,
                                mime_type="audio/wav",
                                sha256=digest,
                                size_bytes=len(wav),
                            )
                        )
                for original in earlier:
                    original.superseded_at = utcnow()
                job.status, job.processed_ms, job.segments = "completed", size // 32, len(messages)
                conversation.updated_at = utcnow()
                await db.commit()
        except BaseException:
            if asset_keys:
                async with SessionLocal() as verify:
                    committed = await verify.get(MeetingImport, job_id)
                if not committed or committed.status != "completed":
                    for key in asset_keys:
                        with suppress(OSError):
                            asset_store.delete(key)
            raise


meeting_imports = MeetingImports()
