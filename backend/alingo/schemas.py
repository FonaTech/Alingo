from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .models import LibraryScope, MemoryMode, MemoryStatus, ProviderKind, SessionKind

InterfaceLocale = Literal["system", "en", "zh-CN"]


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class SetupStatus(BaseModel):
    initialized: bool
    ollama_available: bool = False
    ollama_models: list[dict] = []
    recommended_model: str | None = None


class BootstrapRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    display_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=10, max_length=200)
    default_model: str | None = None
    locale: InterfaceLocale = "system"


class LoginRequest(BaseModel):
    username: str
    password: str


class InviteCreate(BaseModel):
    expires_hours: int = Field(default=72, ge=1, le=720)


class RegisterRequest(BootstrapRequest):
    invite_token: str


class UserOut(ORMModel):
    id: str
    username: str
    display_name: str
    role: str
    memory_mode: MemoryMode | None
    locale: str
    default_provider_id: str | None
    default_model: str | None
    pipeline_models: dict[str, str]


class UserPreferences(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    locale: InterfaceLocale = "system"
    memory_mode: MemoryMode | None = None
    default_provider_id: str | None = None
    default_model: str | None = None
    pipeline_models: dict[str, str] | None = None


class ProviderCreate(BaseModel):
    kind: ProviderKind
    label: str = Field(min_length=1, max_length=120)
    base_url: str
    api_key: str | None = None

    @field_validator("base_url")
    @classmethod
    def normalize_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must use http or https")
        return value.rstrip("/")


class ProviderOut(ORMModel):
    id: str
    owner_user_id: str | None
    kind: ProviderKind
    label: str
    base_url: str
    is_local: bool
    is_enabled: bool
    discovered_models: list
    last_scanned_at: datetime | None


class ConversationCreate(BaseModel):
    kind: SessionKind = SessionKind.PRIVATE
    title: str = Field(default="新对话", max_length=200)
    retain_audio: bool
    language: str = "auto"
    provider_id: str | None = None
    model_name: str | None = None
    voice_profile_id: str | None = None
    agent_name: str = "Alingo"
    agent_prompt: str = Field(default="", max_length=8000)
    room_mode: str | None = None


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    provider_id: str | None = None
    model_name: str | None = None
    voice_profile_id: str | None = None
    language: str | None = None
    agent_name: str | None = Field(default=None, max_length=120)
    agent_prompt: str | None = Field(default=None, max_length=8000)
    is_archived: bool | None = None
    room_mode: Literal["multi_device", "single_mic", "hybrid"] | None = None


class ConversationOut(ORMModel):
    id: str
    kind: SessionKind
    owner_user_id: str
    title: str
    agent_name: str
    agent_prompt: str
    provider_id: str | None
    model_name: str | None
    voice_profile_id: str | None
    language: str
    retain_audio: bool
    room_mode: str | None
    external_disclosure: bool
    summary: str
    created_at: datetime
    updated_at: datetime


class MessageCreate(BaseModel):
    content: str = Field(min_length=1, max_length=100_000)


class MessageOut(ORMModel):
    id: str
    conversation_id: str
    author_user_id: str | None
    role: str
    content: str
    transcript_raw: str | None
    detected_language: str | None
    speaker_label: str | None
    speaker_id: str | None
    meeting_import_id: str | None
    audio_start_ms: int | None
    audio_end_ms: int | None
    capture_mode: str | None
    capture_source: str | None
    overlap_separated: bool
    status: str
    provider_label: str | None
    model_name: str | None
    generation_id: str | None
    latency_ms: int | None
    created_at: datetime


class RoomSpeakerOut(ORMModel):
    id: str
    label: str
    display_name: str | None
    role_name: str | None
    identity_hint: str | None
    sample_count: int


class MeetingImportOut(ORMModel):
    id: str
    filename: str
    status: str
    duration_ms: int | None
    processed_ms: int
    segments: int
    error: str | None
    created_at: datetime


class RoomSpeakerUpdate(BaseModel):
    display_name: str | None = Field(default=None, max_length=120)
    role_name: str | None = Field(default=None, max_length=120)


class MemoryCreate(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    category: str = Field(default="fact", max_length=50)
    status: MemoryStatus = MemoryStatus.ACTIVE


class MemoryUpdate(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=4000)
    category: str | None = Field(default=None, max_length=50)
    status: MemoryStatus | None = None


class MemoryOut(ORMModel):
    id: str
    user_id: str
    category: str
    content: str
    status: MemoryStatus
    confidence: float
    created_by: str
    created_at: datetime


class MemoryShareOut(BaseModel):
    memory_id: str
    conversation_id: str
    room_title: str


class LibraryCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    scope: LibraryScope
    conversation_id: str | None = None
    description: str = Field(default="", max_length=2000)


class LibraryOut(ORMModel):
    id: str
    name: str
    scope: LibraryScope
    owner_user_id: str | None
    conversation_id: str | None
    description: str
    created_at: datetime


class DocumentOut(ORMModel):
    id: str
    library_id: str
    filename: str
    mime_type: str
    status: str
    error: str | None
    created_at: datetime


class VoiceChallenge(BaseModel):
    challenge_id: str
    phrase: str
    expires_at: datetime


class VoiceOut(ORMModel):
    id: str
    name: str
    language: str
    is_verified: bool
    verification_score: float | None
    speaker_model: str | None
    created_at: datetime


class HealthOut(BaseModel):
    status: str
    version: str
    database: str
    ollama: str
    audio_worker: str
    active_realtime_connections: int
