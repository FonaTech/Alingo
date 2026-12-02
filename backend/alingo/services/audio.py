from __future__ import annotations

import asyncio
import io
import json
import re
import shutil
import tempfile
import wave
from pathlib import Path

import httpx
import numpy as np

from ..config import get_settings
from .model_catalog import parse_catalog_id
from .transcription import TranscriptCandidate, TranscriptionResult


def pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    target = io.BytesIO()
    with wave.open(target, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm)
    return target.getvalue()


def wav_to_pcm(data: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(data), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("Audio worker must return mono PCM16 WAV")
        return source.readframes(source.getnframes()), source.getframerate()


class AudioService:
    def __init__(self) -> None:
        self._system_voices: dict[str, str] | None = None

    async def worker_status(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                response = await client.get(f"{get_settings().audio_worker_url}/health")
                response.raise_for_status()
                payload = response.json()
                return payload if payload.get("service") == "alingo-audio-worker" else {}
        except (httpx.HTTPError, ValueError):
            return {}

    async def worker_health(self) -> bool:
        return bool(await self.worker_status())

    async def transcribe(
        self, pcm: bytes, language: str = "auto", *, model_ids: list[str] | None = None
    ) -> tuple[str, str]:
        result = await self.transcribe_ensemble(pcm, language, ensemble=False, model_ids=model_ids)
        return result.primary_text, result.language

    async def transcribe_ensemble(
        self,
        pcm: bytes,
        language: str = "auto",
        *,
        ensemble: bool = True,
        model_ids: list[str] | None = None,
    ) -> TranscriptionResult:
        wav = pcm_to_wav(pcm)
        if await self.worker_health():
            try:
                async with httpx.AsyncClient(timeout=120) as client:
                    response = await client.post(
                        f"{get_settings().audio_worker_url}/asr",
                        files={"audio": ("utterance.wav", wav, "audio/wav")},
                        data={
                            "language": language,
                            "ensemble": str(ensemble).lower(),
                            "models": json.dumps(model_ids or []),
                        },
                    )
                    response.raise_for_status()
                    payload = response.json()
                    primary = str(payload.get("text", "")).strip()
                    detected = str(payload.get("language", language))
                    candidates: list[TranscriptCandidate] = []
                    for item in payload.get("candidates", []):
                        if not isinstance(item, dict):
                            continue
                        text = str(item.get("text", "")).strip()
                        if text:
                            candidates.append(
                                TranscriptCandidate(
                                    text=text,
                                    language=str(item.get("language", detected)),
                                    backend=str(item.get("backend", "audio-worker")),
                                )
                            )
                    if primary and not candidates:
                        candidates.append(
                            TranscriptCandidate(
                                text=primary,
                                language=detected,
                                backend=str(payload.get("backend", "audio-worker")),
                            )
                        )
                    return TranscriptionResult(primary, detected, tuple(candidates))
            except httpx.HTTPError:
                pass
        whisper_model: str | None = None
        for selection in model_ids or []:
            try:
                _runtime, adapter, selected_model = parse_catalog_id(selection)
            except ValueError:
                continue
            if adapter == "whisper.cpp":
                whisper_model = selected_model
                break
        if model_ids and not whisper_model:
            raise RuntimeError("The selected ASR models require the local audio worker")
        text, detected = await self._whisper_cpp(wav, language, whisper_model)
        return TranscriptionResult(
            text,
            detected,
            (TranscriptCandidate(text=text, language=detected, backend="whisper.cpp"),)
            if text
            else (),
        )

    async def transcribe_partial(
        self, pcm: bytes, language: str = "auto", *, model_ids: list[str] | None = None
    ) -> tuple[str, str] | None:
        status = await self.worker_status()
        if not status.get("partial_asr"):
            return None
        try:
            async with httpx.AsyncClient(timeout=45) as client:
                response = await client.post(
                    f"{get_settings().audio_worker_url}/asr",
                    files={"audio": ("partial.wav", pcm_to_wav(pcm), "audio/wav")},
                    data={
                        "language": language,
                        "partial": "true",
                        "models": json.dumps(model_ids or []),
                    },
                )
                response.raise_for_status()
                payload = response.json()
                text = str(payload.get("text", "")).strip()
                return (text, str(payload.get("language", language))) if text else None
        except (httpx.HTTPError, ValueError):
            return None

    async def _whisper_cpp(
        self, wav: bytes, language: str, model_path: str | None = None
    ) -> tuple[str, str]:
        settings = get_settings()
        selected_model = Path(model_path) if model_path else settings.whisper_model
        if not settings.whisper_bin or not selected_model:
            raise RuntimeError("ASR is not installed. Run scripts/download-models.sh")
        with tempfile.TemporaryDirectory(dir=settings.data_dir / "tmp") as directory:
            audio_path = Path(directory) / "input.wav"
            output_path = Path(directory) / "result"
            audio_path.write_bytes(wav)
            command = [
                str(settings.whisper_bin),
                "-m",
                str(selected_model),
                "-f",
                str(audio_path),
                "-oj",
                "-of",
                str(output_path),
                "-np",
                "-l",
                language.split("-", 1)[0],
            ]
            process = await asyncio.create_subprocess_exec(
                *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            try:
                _stdout, stderr = await process.communicate()
            except asyncio.CancelledError:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                await process.communicate()
                raise
            if process.returncode:
                raise RuntimeError(stderr.decode(errors="replace")[-1000:])
            payload = json.loads((output_path.with_suffix(".json")).read_text())
            text = "".join(item.get("text", "") for item in payload.get("transcription", []))
            return text.strip(), payload.get("result", {}).get("language", language)

    async def synthesize(
        self,
        text: str,
        *,
        language: str = "auto",
        emotion: str = "neutral",
        reference_audio: bytes | None = None,
        model_id: str | None = None,
    ) -> tuple[bytes, int, str]:
        adapter = ""
        if model_id:
            try:
                _runtime, adapter, _selected_model = parse_catalog_id(model_id)
            except ValueError:
                adapter = ""
        if adapter == "macos-say":
            pcm, sample_rate = await self._macos_say(text, language)
            return pcm, sample_rate, "macos-system"
        if await self.worker_health():
            files = None
            data = {
                "text": text,
                "language": language,
                "emotion": emotion,
                "model": model_id or "",
            }
            if reference_audio:
                files = {"reference": ("reference.wav", reference_audio, "audio/wav")}
            try:
                async with httpx.AsyncClient(timeout=180) as client:
                    response = await client.post(
                        f"{get_settings().audio_worker_url}/tts", data=data, files=files
                    )
                    response.raise_for_status()
                    pcm, sample_rate = wav_to_pcm(response.content)
                    return (
                        pcm,
                        sample_rate,
                        response.headers.get("X-Alingo-Voice-Backend", "audio-worker"),
                    )
            except httpx.HTTPError as exc:
                if reference_audio:
                    raise RuntimeError(f"Voice cloning TTS failed: {exc}") from exc
        if not get_settings().allow_system_tts_fallback:
            raise RuntimeError("Local neural TTS is unavailable")
        pcm, sample_rate = await self._macos_say(text, language)
        return pcm, sample_rate, "macos-system"

    async def speaker_embedding(self, pcm: bytes, *, model_id: str | None = None) -> list[float]:
        status = await self.worker_status()
        if not status.get("speaker_embedding"):
            raise RuntimeError("Speaker verification model is unavailable")
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"{get_settings().audio_worker_url}/speaker/embedding",
                files={"audio": ("speaker.wav", pcm_to_wav(pcm), "audio/wav")},
                data={"model": model_id or ""},
            )
            response.raise_for_status()
            values = response.json().get("embedding")
            if not isinstance(values, list) or not values:
                raise RuntimeError("Speaker model returned an invalid embedding")
            return [float(value) for value in values]

    async def speaker_embeddings(
        self, windows: list[bytes], *, model_id: str | None = None
    ) -> np.ndarray:
        uploads = [("audio", ("speaker.wav", pcm_to_wav(pcm), "audio/wav")) for pcm in windows]
        async with httpx.AsyncClient(timeout=12) as client:
            response = await client.post(
                f"{get_settings().audio_worker_url}/speaker/embeddings",
                files=uploads,
                data={"model": model_id or ""},
            )
            response.raise_for_status()
        vectors = np.asarray(response.json().get("embeddings"), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(windows) or not np.isfinite(vectors).all():
            raise ValueError("Invalid speaker embeddings")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("Empty speaker embeddings")
        return vectors / norms

    async def verify_speaker(
        self,
        reference_wav: bytes,
        consent_wav: bytes,
        *,
        model_id: str | None = None,
    ) -> float:
        status = await self.worker_status()
        if not status.get("speaker_embedding"):
            raise RuntimeError("Speaker verification model is unavailable")
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"{get_settings().audio_worker_url}/speaker/verify",
                files={
                    "reference": ("reference.wav", reference_wav, "audio/wav"),
                    "candidate": ("candidate.wav", consent_wav, "audio/wav"),
                },
                data={"model": model_id or ""},
            )
            response.raise_for_status()
            payload = response.json()
            if not payload.get("verified"):
                raise RuntimeError(
                    f"The consent recording does not match the reference speaker "
                    f"(score {float(payload.get('score', 0)):.2f})"
                )
            return float(payload.get("score", 0))

    async def _system_voice(self, language: str) -> str | None:
        code = language.casefold().replace("_", "-")
        if code == "zh":
            return "Tingting"
        if code in {"auto", "en"}:
            return "Samantha"
        if self._system_voices is None:
            process = await asyncio.create_subprocess_exec(
                "say", "-v", "?", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
            )
            output, _ = await process.communicate()
            voices: dict[str, str] = {}
            for line in output.decode(errors="replace").splitlines():
                match = re.match(r"^(.+?)\s+([a-zA-Z]{2,3}(?:_[a-zA-Z0-9]+)+)\s+#", line)
                if match:
                    name, locale = match.groups()
                    voices.setdefault(locale.casefold().replace("_", "-"), name)
            self._system_voices = voices
        if code == "yue":
            code = "zh-hk"
        base = code.split("-", 1)[0]
        preferred = self._system_voices.get(code) or self._system_voices.get(f"{base}-{base}")
        if preferred:
            return preferred
        return next(
            (name for tag, name in self._system_voices.items() if tag.startswith(base + "-")), None
        )

    async def _macos_say(self, text: str, language: str) -> tuple[bytes, int]:
        if not shutil.which("say") or not shutil.which("ffmpeg"):
            raise RuntimeError("No local TTS backend is available")
        if language == "auto" and re.search(r"[\u3400-\u9fff]", text):
            language = "zh"
        voice = await self._system_voice(language)
        voice_args = ["-v", voice] if voice else []
        settings = get_settings()
        with tempfile.TemporaryDirectory(dir=settings.data_dir / "tmp") as directory:
            aiff = Path(directory) / "speech.aiff"
            wav = Path(directory) / "speech.wav"
            source = Path(directory) / "speech.txt"
            source.write_text(text, encoding="utf-8")
            say = await asyncio.create_subprocess_exec(
                "say", *voice_args, "-o", str(aiff), "-f", str(source)
            )
            if await say.wait():
                say = await asyncio.create_subprocess_exec(
                    "say", "-o", str(aiff), "-f", str(source)
                )
                if await say.wait():
                    raise RuntimeError("macOS speech synthesis failed")
            ffmpeg = await asyncio.create_subprocess_exec(
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(aiff),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                str(wav),
            )
            if await ffmpeg.wait():
                raise RuntimeError("Audio conversion failed")
            return wav_to_pcm(wav.read_bytes())


audio_service = AudioService()
