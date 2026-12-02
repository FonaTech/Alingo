from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .services.model_catalog import parse_catalog_id

CORE_LANGUAGES = {
    "ar",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fi",
    "fr",
    "he",
    "hi",
    "it",
    "ja",
    "ko",
    "ms",
    "nl",
    "no",
    "pl",
    "pt",
    "ru",
    "sv",
    "sw",
    "tr",
    "zh",
}
# whisper-server returns full language names in verbose JSON.
LANGUAGE_ALIASES = {
    "afrikaans": "af",
    "albanian": "sq",
    "amharic": "am",
    "arabic": "ar",
    "armenian": "hy",
    "assamese": "as",
    "azerbaijani": "az",
    "bashkir": "ba",
    "basque": "eu",
    "belarusian": "be",
    "bengali": "bn",
    "bosnian": "bs",
    "breton": "br",
    "bulgarian": "bg",
    "cantonese": "yue",
    "catalan": "ca",
    "chinese": "zh",
    "croatian": "hr",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "estonian": "et",
    "faroese": "fo",
    "finnish": "fi",
    "french": "fr",
    "galician": "gl",
    "georgian": "ka",
    "german": "de",
    "greek": "el",
    "gujarati": "gu",
    "haitian creole": "ht",
    "hausa": "ha",
    "hawaiian": "haw",
    "hebrew": "he",
    "hindi": "hi",
    "hungarian": "hu",
    "icelandic": "is",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "javanese": "jw",
    "kannada": "kn",
    "kazakh": "kk",
    "khmer": "km",
    "korean": "ko",
    "lao": "lo",
    "latin": "la",
    "latvian": "lv",
    "lingala": "ln",
    "lithuanian": "lt",
    "luxembourgish": "lb",
    "macedonian": "mk",
    "malagasy": "mg",
    "malay": "ms",
    "malayalam": "ml",
    "maltese": "mt",
    "maori": "mi",
    "marathi": "mr",
    "mongolian": "mn",
    "myanmar": "my",
    "nepali": "ne",
    "norwegian": "no",
    "nynorsk": "nn",
    "occitan": "oc",
    "pashto": "ps",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "punjabi": "pa",
    "romanian": "ro",
    "russian": "ru",
    "sanskrit": "sa",
    "serbian": "sr",
    "shona": "sn",
    "sindhi": "sd",
    "sinhala": "si",
    "slovak": "sk",
    "slovenian": "sl",
    "somali": "so",
    "spanish": "es",
    "sundanese": "su",
    "swahili": "sw",
    "swedish": "sv",
    "tagalog": "tl",
    "tajik": "tg",
    "tamil": "ta",
    "tatar": "tt",
    "telugu": "te",
    "thai": "th",
    "tibetan": "bo",
    "turkish": "tr",
    "turkmen": "tk",
    "ukrainian": "uk",
    "urdu": "ur",
    "uzbek": "uz",
    "vietnamese": "vi",
    "welsh": "cy",
    "yiddish": "yi",
    "yoruba": "yo",
}

settings = get_settings()
asr_model_id = os.getenv("ALINGO_ASR_REFINER_MODEL", "")
core_tts_model_id = os.getenv("ALINGO_TTS_CORE_MODEL", settings.tts_core_model)
broad_tts_model_id = os.getenv("ALINGO_TTS_BROAD_MODEL", settings.tts_broad_model)
speaker_model_id = os.getenv("ALINGO_SPEAKER_MODEL", settings.speaker_model)
speaker_threshold = float(os.getenv("ALINGO_SPEAKER_THRESHOLD", "0.35"))

asr_model = None
asr_loaded_id: str | None = None
core_tts_model = None
core_tts_loaded_id: str | None = None
broad_tts_model = None
broad_tts_loaded_id: str | None = None
speaker_model = None
speaker_loaded_id: str | None = None
embedding_model = None
embedding_tokenizer = None
embedding_loaded_id: str | None = None
whisper_process: asyncio.subprocess.Process | None = None
asr_lock = asyncio.Lock()
tts_lock = asyncio.Lock()
speaker_lock = asyncio.Lock()
embedding_lock = asyncio.Lock()
tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="alingo-mlx-tts")
asr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="alingo-mlx-asr")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)
    query: bool = False
    model: str | None = None


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _selection(value: str, allowed: set[str]) -> tuple[str, str]:
    try:
        _runtime, adapter, model_id = parse_catalog_id(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid model selection") from exc
    if adapter not in allowed:
        raise HTTPException(status_code=422, detail="Model is incompatible with this stage")
    return adapter, model_id


def _whisper_server_command() -> list[str] | None:
    settings = get_settings()
    if not settings.whisper_bin or not settings.whisper_model:
        return None
    server = settings.whisper_bin.with_name("whisper-server")
    if not server.exists():
        return None
    parsed = urlparse(settings.whisper_server_url)
    return [
        str(server),
        "--model",
        str(settings.whisper_model),
        "--host",
        parsed.hostname or "127.0.0.1",
        "--port",
        str(parsed.port or 8772),
        "--language",
        "auto",
        "--threads",
        str(max(4, min(12, os.cpu_count() or 4))),
        "--processors",
        "1",
        "--convert",
    ]


async def _server_reachable() -> bool:
    try:
        async with httpx.AsyncClient(timeout=0.5) as client:
            response = await client.get(get_settings().whisper_server_url)
            return response.status_code < 500
    except httpx.HTTPError:
        return False


async def _start_whisper_server() -> None:
    global whisper_process
    if await _server_reachable():
        return
    command = _whisper_server_command()
    if not command:
        return
    whisper_process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    for _ in range(120):
        if whisper_process.returncode is not None or await _server_reachable():
            return
        await asyncio.sleep(0.25)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await _start_whisper_server()
    yield
    if whisper_process and whisper_process.returncode is None:
        whisper_process.terminate()
        try:
            await asyncio.wait_for(whisper_process.wait(), timeout=5)
        except TimeoutError:
            whisper_process.kill()


app = FastAPI(title="Alingo Audio Worker", version=__version__, lifespan=lifespan)


def waveform_to_wav(audio, sample_rate: int) -> bytes:  # type: ignore[no-untyped-def]
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    values = np.asarray(audio, dtype=np.float32).squeeze()
    values = np.clip(values, -1, 1)
    pcm = (values * 32767).astype("<i2").tobytes()
    target = io.BytesIO()
    with wave.open(target, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm)
    return target.getvalue()


def _read_wav(raw: bytes, target_rate: int = 16000) -> np.ndarray:
    with wave.open(io.BytesIO(raw), "rb") as source:
        channels = source.getnchannels()
        width = source.getsampwidth()
        source_rate = source.getframerate()
        if width != 2:
            raise ValueError("Speaker audio must be PCM16 WAV")
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(
            np.float32
        )
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    samples /= 32768.0
    if source_rate != target_rate and samples.size:
        source_points = np.arange(samples.size, dtype=np.float64)
        target_size = max(1, round(samples.size * target_rate / source_rate))
        target_points = np.linspace(0, max(0, samples.size - 1), target_size)
        samples = np.interp(target_points, source_points, samples).astype(np.float32)
    return samples


def _language_for(text: str, requested: str) -> str:
    language = requested.casefold().split("-")[0]
    language = LANGUAGE_ALIASES.get(language, language)
    if language not in ("", "auto", "none"):
        return language
    if any("\u3040" <= char <= "\u30ff" for char in text):
        return "ja"
    if any("\uac00" <= char <= "\ud7af" for char in text):
        return "ko"
    if any("\u3400" <= char <= "\u9fff" for char in text):
        return "zh"
    return "en"


@app.get("/health")
async def health() -> dict:
    whisper_online = await _server_reachable()
    return {
        "status": "ok",
        "service": "alingo-audio-worker",
        "asr_backend": (
            "whisper.cpp+qwen3-asr"
            if whisper_online and asr_model_id
            else asr_model_id or ("whisper.cpp" if whisper_online else None)
        ),
        "asr_ensemble": bool(whisper_online and asr_model_id),
        "asr_loaded": asr_model is not None or whisper_online,
        "partial_asr": bool(asr_model_id or whisper_online),
        "tts_routes": {
            "core": core_tts_model_id,
            "broad": broad_tts_model_id,
        },
        "tts_available": {
            "core": _module_available("mlx_audio"),
            "broad": _module_available("omnivoice"),
        },
        "tts_loaded": {
            "core": core_tts_model is not None,
            "broad": broad_tts_model is not None,
        },
        "speaker_model": speaker_model_id,
        "speaker_embedding": _module_available("speechbrain"),
        "speaker_loaded": speaker_model is not None,
        "embedding": _module_available("transformers"),
        "embedding_loaded": embedding_model is not None,
    }


async def _transcribe_whisper(raw: bytes, language: str, model_id: str) -> dict:
    configured = get_settings().whisper_model
    if (
        configured
        and Path(model_id).resolve() == configured.resolve()
        and await _server_reachable()
    ):
        data = {
            "response_format": "verbose_json",
            "no_language_probabilities": "true",
            "language": language.split("-", 1)[0],
            "temperature": "0.0",
        }
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"{get_settings().whisper_server_url}/inference",
                data=data,
                files={"file": ("utterance.wav", raw, "audio/wav")},
            )
            response.raise_for_status()
            payload = response.json()
    else:
        whisper_bin = get_settings().whisper_bin
        if not whisper_bin or not Path(model_id).is_file():
            raise RuntimeError("Selected Whisper model is unavailable")
        with tempfile.TemporaryDirectory(dir=get_settings().data_dir / "tmp") as directory:
            source = Path(directory) / "input.wav"
            output = Path(directory) / "result"
            source.write_bytes(raw)
            command = [
                str(whisper_bin),
                "-m",
                model_id,
                "-f",
                str(source),
                "-oj",
                "-of",
                str(output),
                "-np",
                "-l",
                language.split("-", 1)[0],
            ]
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await process.communicate()
            if process.returncode:
                raise RuntimeError(stderr.decode(errors="replace")[-1000:])
            payload = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
            payload["text"] = "".join(
                item.get("text", "") for item in payload.get("transcription", [])
            )
            payload["language"] = payload.get("result", {}).get("language", language)
    detected = str(payload.get("language", language))
    detected = LANGUAGE_ALIASES.get(detected.casefold(), detected)
    return {
        "text": str(payload.get("text", "")).strip(),
        "language": detected,
        "backend": "whisper.cpp",
    }


async def _transcribe_mlx(raw: bytes, language: str, model_id: str) -> dict:
    def generate() -> dict:
        global asr_loaded_id, asr_model
        with tempfile.NamedTemporaryFile(suffix=".wav") as source:
            source.write(raw)
            source.flush()
            if asr_model is None or asr_loaded_id != model_id:
                from mlx_audio.stt import load

                asr_model = load(model_id)
                asr_loaded_id = model_id
            result = asr_model.generate(
                source.name,
                language=None if language == "auto" else language,
                max_tokens=512,
                verbose=False,
            )
        detected = getattr(result, "language", language)
        if isinstance(detected, list):
            detected = detected[0] if detected else language
        detected = str(detected or language)
        detected = LANGUAGE_ALIASES.get(detected.casefold(), detected)
        return {
            "text": str(getattr(result, "text", result)).strip(),
            "language": str(detected),
            "backend": f"mlx-stt:{Path(model_id).name}",
        }

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(asr_executor, generate)


@app.post("/asr")
async def transcribe(
    audio: UploadFile = File(...),
    language: str = Form("auto"),
    partial: bool = Form(False),
    ensemble: bool = Form(False),
    models: str = Form(""),
) -> dict:
    raw = await audio.read()
    async with asr_lock:
        try:
            selected_values = json.loads(models) if models else []
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid ASR model list") from exc
        if not isinstance(selected_values, list):
            raise HTTPException(status_code=422, detail="Invalid ASR model list")
        selections: list[tuple[str, str]] = []
        for value in selected_values:
            selections.append(_selection(str(value), {"whisper.cpp", "mlx-stt"}))
        if not selections:
            if asr_model_id:
                selections.append(("mlx-stt", asr_model_id))
            if get_settings().whisper_model:
                selections.append(("whisper.cpp", str(get_settings().whisper_model)))
        if not ensemble or partial:
            selections = selections[:1]
        jobs: list[asyncio.Task[dict]] = []
        for adapter, model_id in selections:
            if adapter == "whisper.cpp":
                jobs.append(asyncio.create_task(_transcribe_whisper(raw, language, model_id)))
            else:
                jobs.append(asyncio.create_task(_transcribe_mlx(raw, language, model_id)))

        if jobs:
            results = await asyncio.gather(*jobs, return_exceptions=True)
            candidates = [item for item in results if isinstance(item, dict) and item.get("text")]
            if candidates:
                if language == "auto":
                    detected = next(
                        (item["language"] for item in candidates if item["language"] != "auto"),
                        "auto",
                    )
                    for item in candidates:
                        if item["language"] == "auto":
                            item["language"] = detected
                primary = candidates[0]
                return {
                    **primary,
                    "partial": partial,
                    "ensemble": ensemble and len(candidates) > 1,
                    "candidates": candidates,
                }
            errors = [str(item) for item in results if isinstance(item, BaseException)]
            if not errors:
                return {"text": "", "language": language, "candidates": []}
            raise HTTPException(
                status_code=500,
                detail=f"ASR failed: {'; '.join(errors) or 'no transcript'}",
            )
    raise HTTPException(status_code=503, detail="No local ASR backend is available")


async def _generate_chatterbox(
    text: str,
    language: str,
    emotion: str,
    reference_path: str | None,
    model_id: str,
) -> tuple[object, int]:
    def generate() -> tuple[np.ndarray, int]:
        global core_tts_loaded_id, core_tts_model
        if core_tts_model is None or core_tts_loaded_id != model_id:
            from mlx_audio.tts.utils import load_model

            core_tts_model = load_model(model_id)
            core_tts_loaded_id = model_id
        exaggeration = {
            "serious": 0.2,
            "empathetic": 0.3,
            "warm": 0.38,
            "cheerful": 0.62,
            "excited": 0.72,
        }.get(emotion, 0.38)
        kwargs: dict[str, object] = {
            "text": text,
            "lang_code": language,
            "exaggeration": exaggeration,
            "verbose": False,
        }
        if reference_path:
            kwargs["ref_audio"] = reference_path
        results = list(core_tts_model.generate(**kwargs))
        if not results:
            raise RuntimeError("model returned no audio")
        # Materialize the lazy MLX tensor on the same thread that owns its Metal stream.
        return np.asarray(results[0].audio, dtype=np.float32), int(results[0].sample_rate)

    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(tts_executor, generate)
    except Exception as exc:
        raise RuntimeError(f"Chatterbox failed: {exc}") from exc


async def _generate_omnivoice(
    text: str,
    language: str,
    emotion: str,
    reference_path: str | None,
    model_id: str,
) -> tuple[object, int]:
    def generate() -> tuple[np.ndarray, int]:
        global broad_tts_loaded_id, broad_tts_model
        if broad_tts_model is None or broad_tts_loaded_id != model_id:
            from omnivoice.mlx import OmniVoiceMLX

            broad_tts_model = OmniVoiceMLX.from_pretrained(
                model_id,
                dtype="float16",
                audio_tokenizer_device="cpu",
            )
            broad_tts_loaded_id = model_id
        kwargs: dict[str, object] = {
            "text": text,
            "language": language,
            "num_step": 16,
        }
        if reference_path:
            kwargs["ref_audio"] = reference_path
        else:
            instruction, speed = {
                "serious": ("female, low pitch", 0.94),
                "empathetic": ("female, low pitch", 0.88),
                "cheerful": ("female, high pitch", 1.07),
                "excited": ("female, very high pitch", 1.12),
            }.get(emotion, ("female, moderate pitch", 1.0))
            kwargs.update(instruct=instruction, speed=speed)
        results = broad_tts_model.generate(**kwargs)
        if not results:
            raise RuntimeError("model returned no audio")
        return np.asarray(results[0], dtype=np.float32), int(broad_tts_model.sampling_rate)

    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(tts_executor, generate)
    except Exception as exc:
        raise RuntimeError(f"OmniVoice failed: {exc}") from exc


@app.post("/tts")
async def synthesize(
    text: str = Form(...),
    language: str = Form("auto"),
    emotion: str = Form("warm"),
    reference: UploadFile | None = File(None),
    model: str = Form(""),
) -> Response:
    reference_raw = await reference.read() if reference else None
    chosen_language = _language_for(text, language)
    if model:
        adapter, selected_model = _selection(model, {"mlx-tts", "omnivoice-mlx"})
    elif chosen_language in CORE_LANGUAGES:
        adapter, selected_model = "mlx-tts", core_tts_model_id
    else:
        adapter, selected_model = "omnivoice-mlx", broad_tts_model_id
    backend = adapter
    async with tts_lock:
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav") as ref_file:
                reference_path = None
                if reference_raw:
                    ref_file.write(reference_raw)
                    ref_file.flush()
                    reference_path = ref_file.name
                if adapter == "mlx-tts":
                    audio, sample_rate = await _generate_chatterbox(
                        text, chosen_language, emotion, reference_path, selected_model
                    )
                else:
                    audio, sample_rate = await _generate_omnivoice(
                        text, chosen_language, emotion, reference_path, selected_model
                    )
            payload = waveform_to_wav(audio, sample_rate)
            return Response(
                payload,
                media_type="audio/wav",
                headers={"X-Alingo-Voice-Backend": backend},
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Required {backend} TTS backend failed: {exc}",
            ) from exc


async def _embedding(raw: bytes, model_id: str) -> np.ndarray:
    return (await _speaker_embeddings([_read_wav(raw)], model_id))[0]


async def _speaker_embeddings(waveforms: list[np.ndarray], model_id: str) -> np.ndarray:
    global speaker_loaded_id, speaker_model
    async with speaker_lock:
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import FetchConfig

            if speaker_model is None or speaker_loaded_id != model_id:
                device = os.getenv("ALINGO_SPEAKER_DEVICE", "cpu")
                cache = get_settings().models_dir / "speechbrain" / Path(model_id).name
                cache.mkdir(parents=True, exist_ok=True)
                source = str(Path(model_id).resolve())
                speaker_model = await asyncio.to_thread(
                    EncoderClassifier.from_hparams,
                    source=source,
                    savedir=str(cache),
                    overrides={"pretrained_path": source},
                    fetch_config=FetchConfig(allow_network=False),
                    run_opts={"device": device},
                )
                speaker_loaded_id = model_id
            sizes = np.array([samples.size for samples in waveforms])
            if np.any(sizes < 8000):
                raise ValueError("Speaker sample must be at least 0.5 seconds")
            width = int(sizes.max())
            padded = np.stack([np.pad(samples, (0, width - len(samples))) for samples in waveforms])
            tensor = torch.from_numpy(padded)
            lengths = torch.from_numpy((sizes / width).astype(np.float32))
            value = await asyncio.to_thread(speaker_model.encode_batch, tensor, lengths)
            vectors = value.detach().float().cpu().numpy().reshape(len(waveforms), -1)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or np.any(norms <= 0):
                raise ValueError("Speaker model returned an empty embedding")
            return vectors / norms
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Speaker embedding failed: {exc}") from exc


@app.post("/speaker/embedding")
async def create_speaker_embedding(audio: UploadFile = File(...), model: str = Form("")) -> dict:
    selected_model = _selection(model, {"speechbrain"})[1] if model else speaker_model_id
    vector = await _embedding(await audio.read(), selected_model)
    return {"embedding": vector.tolist(), "model": selected_model}


@app.post("/speaker/embeddings")
async def create_speaker_embeddings(audio: list[UploadFile] = File(...), model: str = Form("")):
    if not 1 <= len(audio) <= 40:
        raise HTTPException(status_code=400, detail="Expected 1 to 40 speaker windows")
    selected_model = _selection(model, {"speechbrain"})[1] if model else speaker_model_id
    waveforms = [_read_wav(await item.read()) for item in audio]
    if any(len(samples) > 8 * 16000 for samples in waveforms):
        raise HTTPException(status_code=400, detail="Speaker windows must be 8 seconds or less")
    batches = []
    for offset in range(0, len(waveforms), 8):
        batches.append(await _speaker_embeddings(waveforms[offset : offset + 8], selected_model))
    vectors = np.concatenate(batches)
    return {"embeddings": vectors.tolist(), "model": selected_model}


@app.post("/speaker/verify")
async def verify_speaker(
    reference: UploadFile = File(...),
    candidate: UploadFile = File(...),
    model: str = Form(""),
) -> dict:
    selected_model = _selection(model, {"speechbrain"})[1] if model else speaker_model_id
    first, second = await asyncio.gather(
        _embedding(await reference.read(), selected_model),
        _embedding(await candidate.read(), selected_model),
    )
    score = float(np.dot(first, second))
    return {
        "verified": score >= speaker_threshold,
        "score": score,
        "threshold": speaker_threshold,
        "model": selected_model,
    }


@app.post("/embed")
async def create_embeddings(payload: EmbedRequest) -> dict:
    global embedding_loaded_id, embedding_model, embedding_tokenizer
    async with embedding_lock:
        try:
            import torch
            import torch.nn.functional as functional
            from transformers import AutoModel, AutoTokenizer

            model_id = (
                _selection(payload.model, {"transformers-embedding"})[1]
                if payload.model
                else get_settings().embedding_model
            )
            if (
                embedding_model is None
                or embedding_tokenizer is None
                or embedding_loaded_id != model_id
            ):
                embedding_tokenizer = await asyncio.to_thread(
                    AutoTokenizer.from_pretrained, model_id
                )
                embedding_model = await asyncio.to_thread(AutoModel.from_pretrained, model_id)
                embedding_model.eval()
                embedding_loaded_id = model_id
            values = [
                ("query: " if payload.query else "passage: ") + text for text in payload.texts
            ]
            encoded = embedding_tokenizer(
                values,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.inference_mode():
                output = embedding_model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(output.dtype)
                pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normalized = functional.normalize(pooled, p=2, dim=1)
            return {
                "embeddings": normalized.float().cpu().numpy().tolist(),
                "model": model_id,
            }
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Embedding failed: {exc}") from exc


def run() -> None:
    import uvicorn

    port = urlparse(settings.audio_worker_url).port or 8771
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    run()
