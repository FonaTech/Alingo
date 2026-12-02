#!/usr/bin/env python3
"""Rebuild a shared-microphone transcript from retained, account-labelled audio."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import wave
from datetime import datetime
from pathlib import Path

from alingo.db import SessionLocal, init_db
from alingo.models import AudioAsset, Conversation, MeetingImport, Message, SessionKind, new_id
from alingo.services.assets import asset_store
from alingo.services.audio import wav_to_pcm
from alingo.services.meeting_imports import import_directory, meeting_imports
from alingo.services.voice_activity import SAMPLE_RATE
from sqlalchemy import select


def reconstruct(rows: list[tuple[str, str, str, datetime]], destination: Path) -> None:
    previous: datetime | None = None
    offset = 0
    positions: dict[str, list[int]] = {}
    with wave.open(str(destination), "wb") as writer:
        destination.chmod(0o600)
        writer.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for message_id, storage_key, checksum, created_at in rows:
            wave_data = asset_store.get(storage_key)
            if hashlib.sha256(wave_data).hexdigest() != checksum:
                raise ValueError("Original audio checksum mismatch")
            pcm, rate = wav_to_pcm(wave_data)
            if rate != SAMPLE_RATE:
                raise ValueError("Unexpected audio sample rate")
            if previous:
                silence = (created_at - previous).total_seconds() - len(pcm) / (rate * 2)
                # Legacy timestamps record when transcription completed. Insert silence only
                # for a gap that exceeds the usual variation in processing time.
                if silence >= 2.0:
                    padding = round(min(silence, 2.5) * rate) * 2
                    writer.writeframes(bytes(padding))
                    offset += padding
            writer.writeframes(pcm)
            positions.setdefault(message_id, [offset, 0])[1] = offset + len(pcm)
            offset += len(pcm)
            previous = created_at
    ranges = destination.with_suffix(".ranges.json")
    ranges.write_text(json.dumps(positions), encoding="utf-8")
    ranges.chmod(0o600)


async def repair(room_id: str, apply: bool) -> None:
    if apply:
        await init_db()
    async with SessionLocal() as db:
        room = await db.get(Conversation, room_id)
        if not room or room.kind != SessionKind.ROOM:
            raise ValueError("Room not found")
        pending = await db.scalars(
            select(MeetingImport).where(
                MeetingImport.conversation_id == room_id,
                MeetingImport.status.in_(("queued", "processing")),
            )
        )
        if any(job.replacement_ids for job in pending):
            raise ValueError("A repair is already in progress")
        matches = list(
            (
                await db.execute(
                    select(
                        Message.id,
                        Message.author_user_id,
                        AudioAsset.storage_key,
                        AudioAsset.sha256,
                        AudioAsset.created_at,
                    )
                    .join(AudioAsset, AudioAsset.message_id == Message.id)
                    .where(
                        Message.conversation_id == room_id,
                        Message.meeting_import_id.is_(None),
                        Message.speaker_id.is_(None),
                        Message.superseded_at.is_(None),
                        AudioAsset.kind == "user_utterance",
                    )
                    .order_by(AudioAsset.created_at)
                )
            ).all()
        )
        ids = list(dict.fromkeys(row[0] for row in matches))
        if not ids:
            raise ValueError("No legacy audio clips to repair")
        if len({row[1] for row in matches}) > 1:
            raise ValueError("Recording fragments belong to multiple microphone accounts")
        print(f"{len(matches)} retained clips, {len(ids)} account-labelled messages", flush=True)
        if not apply:
            return
        job_id = new_id()
        source = import_directory() / f"{job_id}.media"
        try:
            await asyncio.to_thread(reconstruct, [(row[0], *row[2:]) for row in matches], source)
            job = MeetingImport(
                id=job_id,
                conversation_id=room_id,
                author_user_id=room.owner_user_id,
                filename="会议原录音 · 重整",
                replacement_ids=ids,
            )
            db.add(job)
            await db.commit()
        except BaseException:
            source.unlink(missing_ok=True)
            source.with_suffix(".ranges.json").unlink(missing_ok=True)
            raise
    meeting_imports.start(job_id)
    await meeting_imports.tasks[job_id]
    async with SessionLocal() as db:
        job = await db.get(MeetingImport, job_id)
        if job.status != "completed":
            raise RuntimeError(job.error or "Repair did not complete")
        room = await db.get(Conversation, room_id)
        room.room_mode = "single_mic"
        await db.commit()
        print(f"Repaired {len(ids)} messages into {job.segments} speaker turns", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room_id")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(repair(args.room_id, args.apply))


if __name__ == "__main__":
    main()
