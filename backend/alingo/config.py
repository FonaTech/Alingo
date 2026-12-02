from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="ALINGO_", case_sensitive=False, extra="ignore"
    )

    env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = Path("./data")
    frontend_dist: Path = Path("./frontend/dist")
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_context_length: int = 8192
    turn_planner_model: str = "qwen3:4b-instruct-2507-q8_0"
    continuation_grace_seconds: float = 1.8
    local_timezone: str = "Asia/Shanghai"
    cookie_secure: bool = False
    allowed_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8870",
        "http://127.0.0.1:8870",
        "https://alingo.local",
    ]
    session_days: int = 30
    max_upload_mb: int = 100
    meeting_upload_mb: int = 512
    max_backup_mb: int = 2048
    whisper_bin: Path | None = None
    whisper_model: Path | None = None
    whisper_server_url: str = "http://127.0.0.1:8772"
    audio_worker_url: str = "http://127.0.0.1:8771"
    embedding_model: str = "intfloat/multilingual-e5-small"
    tts_core_model: str = "mlx-community/chatterbox-4bit"
    tts_broad_model: str = "mlx-community/OmniVoice-4bit"
    speaker_model: str = "speechbrain/spkrec-ecapa-voxceleb"
    allow_system_tts_fallback: bool = True
    vad_energy_threshold: float = 0.012
    vad_min_speech_ms: int = 180
    vad_silence_ms: int = 900
    vad_prosody_extension_ms: int = 350
    vad_predict_endpoint: bool = True
    vad_pre_roll_ms: int = 320
    vad_barge_in_multiplier: float = 1.6
    vad_max_utterance_seconds: int = 45
    asr_partial_interval_ms: int = 1600
    max_realtime_connections: int = 10
    speaker_diarization_threshold: float = 0.376
    speaker_change_similarity: float = 0.242

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def parse_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("ollama_context_length")
    @classmethod
    def validate_ollama_context(cls, value: int) -> int:
        if value < 2048 or value > 131072:
            raise ValueError("ollama_context_length must be between 2048 and 131072")
        return value

    @property
    def database_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.data_dir.resolve() / 'alingo.db'}"

    @property
    def assets_dir(self) -> Path:
        return self.data_dir / "assets"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.assets_dir, self.models_dir, self.data_dir / "tmp"):
            path.mkdir(parents=True, exist_ok=True)
        default_whisper_bin = self.data_dir / "runtime/whisper.cpp/build/bin/whisper-cli"
        default_whisper_model = self.models_dir / "whisper/ggml-small-q5_1.bin"
        if self.whisper_bin is None and default_whisper_bin.exists():
            self.whisper_bin = default_whisper_bin
        if self.whisper_model is None and default_whisper_model.exists():
            self.whisper_model = default_whisper_model
        local_models = self.models_dir / "huggingface"
        for field in ("embedding_model", "tts_core_model", "tts_broad_model", "speaker_model"):
            model_id = getattr(self, field)
            local = local_models / str(model_id).replace("/", "--")
            if (local / ".alingo-complete").is_file():
                setattr(self, field, str(local.resolve()))


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
