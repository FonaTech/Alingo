#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import time
import wave
from pathlib import Path
from urllib.parse import urlparse

import httpx
import websockets


def read_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Smoke-test audio must be mono PCM16 WAV")
        return source.readframes(source.getnframes()), source.getframerate()


async def run(
    base_url: str, audio_path: Path, response_model: str | None = None, language: str = "zh"
) -> dict:
    async with httpx.AsyncClient(base_url=base_url, timeout=30) as client:
        setup = (await client.get("/api/v1/setup/status")).json()
        if setup.get("initialized"):
            raise RuntimeError("Run the smoke test on an isolated instance with an empty database")
        model = response_model or setup.get("recommended_model")
        response = await client.post(
            "/api/v1/setup/bootstrap",
            json={
                "username": "smoke-admin",
                "display_name": "Smoke Admin",
                "password": secrets.token_urlsafe(24),
                "default_model": model,
            },
        )
        response.raise_for_status()
        session = await client.post(
            "/api/v1/sessions",
            json={
                "kind": "private",
                "title": "Realtime smoke test",
                "retain_audio": False,
                "language": language,
            },
        )
        session.raise_for_status()
        conversation_id = session.json()["id"]
        catalog = (await client.get("/api/v1/models/catalog")).json()
        token = client.cookies.get("alingo_session")
        if not token:
            raise RuntimeError("Bootstrap did not create an auth cookie")

        parsed = urlparse(base_url)
        websocket_url = f"ws://{parsed.netloc}/api/v1/realtime/{conversation_id}"
        events: list[dict] = []
        event_timings: dict[str, int] = {}
        pcm, sample_rate = read_pcm(audio_path)
        silence = b"\x00\x00" * int(sample_rate * 1.6)
        async with websockets.connect(
            websocket_url,
            origin=base_url,
            additional_headers={"Cookie": f"alingo_session={token}"},
            max_size=8 * 1024 * 1024,
        ) as socket:
            ready = json.loads(await socket.recv())
            if ready.get("type") != "session.ready":
                raise RuntimeError(f"Unexpected initial event: {ready}")
            await socket.send(
                json.dumps(
                    {"type": "audio.start", "sample_rate": sample_rate, "continuous": True}
                )
            )
            turn_started = time.perf_counter()
            input_audio = pcm + silence
            chunk_size = max(2, round(sample_rate / 50) * 2)

            async def replay_audio() -> None:
                for start in range(0, len(input_audio), chunk_size):
                    due = turn_started + (start + chunk_size) / (sample_rate * 2)
                    await asyncio.sleep(max(0, due - time.perf_counter()))
                    await socket.send(input_audio[start : start + chunk_size])

            async def receive_events() -> None:
                while True:
                    packet = await socket.recv()
                    if isinstance(packet, bytes):
                        continue
                    event = json.loads(packet)
                    events.append(event)
                    event_timings.setdefault(
                        str(event.get("type")),
                        int((time.perf_counter() - turn_started) * 1000),
                    )
                    if event.get("type") == "error":
                        raise RuntimeError(f"Realtime error: {event}")
                    if event.get("type") == "response.completed":
                        break

            async with asyncio.timeout(240), asyncio.TaskGroup() as group:
                group.create_task(replay_audio())
                group.create_task(receive_events())

        transcripts = [event for event in events if event.get("type") == "asr.final"]
        completed = [event for event in events if event.get("type") == "response.completed"]
        endpoint = next((event for event in events if event["type"] == "input.committed"), {})
        if not transcripts or transcripts[-1].get("turn_action") != "respond":
            raise RuntimeError(f"Voice turn was not answered: {events}")
        answer = str(completed[-1].get("text", ""))
        if not answer or any(token in answer for token in ("</s>", "<|im_end|>")):
            raise RuntimeError(f"Invalid model answer: {answer!r}")
        history = (await client.get(f"/api/v1/sessions/{conversation_id}/messages")).json()
        if len(history) != 2 or history[-1].get("content") != answer:
            raise RuntimeError("Completed turn was not persisted")

        resolved = {
            stage["id"]: stage.get("resolved_id") for stage in catalog.get("stages", [])
        }
        return {
            "transcript": transcripts[-1].get("text"),
            "turn_confidence": transcripts[-1].get("turn_confidence"),
            "answer": answer,
            "latency_ms": completed[-1].get("latency_ms"),
            "input_audio_ms": round(len(pcm) / (sample_rate * 2) * 1000),
            "endpoint_pause_ms": endpoint.get("pause_ms"),
            "acoustic_end_score": endpoint.get("acoustic_end_score"),
            "acoustic_endpoint_model": endpoint.get("acoustic_endpoint_model"),
            "speculative_asr": endpoint.get("speculative_asr"),
            "asr_wait_ms": transcripts[-1].get("asr_wait_ms"),
            "turn_planning_ms": transcripts[-1].get("turn_planning_ms"),
            "response_model": history[-1].get("model_name"),
            "resolved_pipeline": resolved,
            "first_event_ms": event_timings,
            "event_types": [event.get("type") for event in events],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an isolated Alingo realtime voice smoke test")
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--response-model")
    parser.add_argument("--language", default="zh")
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(run(args.base_url, args.audio, args.response_model, args.language)),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
