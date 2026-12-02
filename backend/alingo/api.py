from __future__ import annotations

import asyncio
import difflib
import ipaddress
import secrets
import tarfile
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, PlainTextResponse
from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask

from . import __version__
from .config import get_settings
from .db import SessionLocal, engine, get_db, init_db
from .deps import get_admin, get_current_user, require_conversation_access
from .models import (
    AudioAsset,
    AuditEvent,
    AuthSession,
    Conversation,
    ConversationMember,
    Document,
    Invite,
    Library,
    LibraryScope,
    MeetingImport,
    MemberRole,
    MemoryItem,
    MemoryMode,
    MemoryStatus,
    Message,
    MessageRole,
    Provider,
    ProviderKind,
    RoomMemoryGrant,
    RoomSpeaker,
    SessionKind,
    User,
    UserRole,
    VoiceProfile,
    new_id,
    utcnow,
)
from .schemas import (
    BootstrapRequest,
    ConversationCreate,
    ConversationOut,
    ConversationUpdate,
    DocumentOut,
    HealthOut,
    InviteCreate,
    LibraryCreate,
    LibraryOut,
    LoginRequest,
    MeetingImportOut,
    MemoryCreate,
    MemoryOut,
    MemoryShareOut,
    MemoryUpdate,
    MessageCreate,
    MessageOut,
    ProviderCreate,
    ProviderOut,
    RegisterRequest,
    RoomSpeakerOut,
    RoomSpeakerUpdate,
    SetupStatus,
    UserOut,
    UserPreferences,
    VoiceChallenge,
    VoiceOut,
)
from .security import (
    hash_password,
    hash_token,
    new_token,
    secret_box,
    session_expiry,
    verify_password,
)
from .services.assets import asset_store
from .services.audio import audio_service, wav_to_pcm
from .services.backup import create_backup, restore_backup
from .services.meeting_imports import MEDIA_SUFFIXES, import_directory, meeting_imports
from .services.model_catalog import PIPELINE_STAGES, model_catalog_service
from .services.providers import provider_service
from .services.rag import index_document, search_libraries
from .services.room_transcript import search_room_transcript

router = APIRouter(prefix="/api/v1")
voice_challenges: dict[str, tuple[str, str, datetime, str]] = {}
CONSENT_PHRASES = {
    "zh": (
        "我确认这是我本人的声音，并授权 Alingo 在我的账户中创建本地音色。",
        "我自愿授权 Alingo 使用这段录音生成仅供我使用的本地语音。",
        "这段声音属于我本人，我同意在 Alingo 中建立受保护的声音档案。",
    ),
    "en": (
        "I confirm this is my voice and authorize Alingo to create a local voice in my account.",
        "I authorize Alingo to use this recording to generate a local voice for my own use.",
        "This is my voice, and I consent to creating a protected voice profile in Alingo.",
    ),
}


async def audit(
    db: AsyncSession,
    actor: str | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    metadata: dict | None = None,
) -> None:
    db.add(
        AuditEvent(
            actor_user_id=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            metadata_json=metadata or {},
        )
    )


def set_session_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        "alingo_session",
        token,
        max_age=settings.session_days * 86400,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


async def create_auth_session(db: AsyncSession, user: User, response: Response) -> None:
    token = new_token()
    db.add(AuthSession(user_id=user.id, token_hash=hash_token(token), expires_at=session_expiry()))
    set_session_cookie(response, token)


async def normalize_audio(raw: bytes, sample_rate: int) -> bytes:
    with tempfile.TemporaryDirectory(dir=get_settings().data_dir / "tmp") as directory:
        source = Path(directory) / "source.audio"
        target = Path(directory) / "normalized.wav"
        source.write_bytes(raw)
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(target),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _stdout, stderr = await process.communicate()
        if process.returncode or not target.exists():
            raise ValueError(f"Invalid audio: {stderr.decode(errors='replace')[-300:]}")
        return target.read_bytes()


@router.get("/setup/status", response_model=SetupStatus)
async def setup_status(db: AsyncSession = Depends(get_db)) -> SetupStatus:
    initialized = (await db.scalar(select(func.count(User.id)))) > 0
    models: list[dict] = []
    available = False
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            response = await client.get(f"{get_settings().ollama_url}/api/tags")
            response.raise_for_status()
            available = True
            for item in response.json().get("models", []):
                details = item.get("details", {})
                models.append(
                    {
                        "id": item.get("name"),
                        "size": item.get("size"),
                        "parameter_size": details.get("parameter_size"),
                        "quantization": details.get("quantization_level"),
                    }
                )
            models.sort(key=lambda item: (item.get("size") is None, item.get("size") or 0))
    except (httpx.HTTPError, ValueError):
        pass
    recommended = get_settings().turn_planner_model
    if not any(item.get("id") == recommended for item in models):
        recommended = models[0].get("id") if models else None
    return SetupStatus(
        initialized=initialized,
        ollama_available=available,
        ollama_models=models,
        recommended_model=recommended,
    )


@router.post("/setup/bootstrap", response_model=UserOut, status_code=201)
async def bootstrap(
    payload: BootstrapRequest, response: Response, db: AsyncSession = Depends(get_db)
) -> User:
    if (await db.scalar(select(func.count(User.id)))) > 0:
        raise HTTPException(status_code=409, detail="Alingo is already initialized")
    provider = await provider_service.ensure_ollama(db)
    try:
        await provider_service.scan(provider)
    except HTTPException:
        pass
    available_models = provider.discovered_models or []
    recommended = get_settings().turn_planner_model
    if not any(item.get("id") == recommended for item in available_models):
        recommended = available_models[0].get("id") if available_models else None
    user = User(
        username=payload.username.lower(),
        display_name=payload.display_name,
        password_hash=hash_password(payload.password),
        role=UserRole.ADMIN,
        memory_mode=None,
        locale=payload.locale,
        default_provider_id=provider.id,
        default_model=payload.default_model or recommended,
    )
    db.add(user)
    await db.flush()
    await create_auth_session(db, user, response)
    await audit(db, user.id, "setup.bootstrap", "user", user.id)
    await db.commit()
    return user


@router.post("/auth/login", response_model=UserOut)
async def login(
    payload: LoginRequest, response: Response, db: AsyncSession = Depends(get_db)
) -> User:
    user = await db.scalar(select(User).where(User.username == payload.username.lower()))
    if not user or not verify_password(user.password_hash, payload.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account disabled")
    await create_auth_session(db, user, response)
    await audit(db, user.id, "auth.login", "user", user.id)
    await db.commit()
    return user


@router.post("/auth/logout", status_code=204)
async def logout(
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    token = request.cookies.get("alingo_session")
    if token:
        await db.execute(delete(AuthSession).where(AuthSession.token_hash == hash_token(token)))
    await audit(db, user.id, "auth.logout", "user", user.id)
    await db.commit()
    response.delete_cookie("alingo_session", path="/")


@router.get("/auth/me", response_model=UserOut)
async def me(user: User = Depends(get_current_user)) -> User:
    return user


@router.patch("/auth/me", response_model=UserOut)
async def update_me(
    payload: UserPreferences,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> User:
    updates = payload.model_dump(exclude_unset=True)
    if updates.get("default_provider_id"):
        provider = await db.get(Provider, updates["default_provider_id"])
        if not provider or provider.owner_user_id not in (None, user.id):
            raise HTTPException(status_code=403, detail="Provider access denied")
    requested_pipeline = updates.pop("pipeline_models", None)
    if requested_pipeline is not None:
        unknown = set(requested_pipeline) - set(PIPELINE_STAGES)
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown model stage: {', '.join(sorted(unknown))}",
            )
        catalog = await model_catalog_service.catalog(db, user)
        valid = {
            str(stage["id"]): {str(model["id"]) for model in stage["models"]}
            for stage in catalog["stages"]
        }
        merged = dict(user.pipeline_models or {})
        for stage, selection in requested_pipeline.items():
            if not selection:
                merged.pop(stage, None)
            elif selection not in valid.get(stage, set()):
                raise HTTPException(
                    status_code=422,
                    detail=f"Selected model is unavailable for stage {stage}",
                )
            else:
                merged[stage] = selection
        user.pipeline_models = merged
        updates["pipeline_models"] = merged
    for key, value in updates.items():
        setattr(user, key, value)
    await audit(db, user.id, "user.preferences.update", "user", user.id, updates)
    await db.commit()
    return user


@router.get("/models/catalog")
async def model_catalog(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> dict:
    return await model_catalog_service.catalog(db, user)


@router.post("/models/scan")
async def scan_models(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> dict:
    payload = await model_catalog_service.catalog(db, user, refresh=True)
    await db.commit()
    return payload


@router.post("/auth/invites", status_code=201)
async def create_invite(
    payload: InviteCreate,
    admin: User = Depends(get_admin),
    db: AsyncSession = Depends(get_db),
) -> dict:
    token = new_token()
    invite = Invite(
        token_hash=hash_token(token),
        created_by=admin.id,
        expires_at=utcnow() + timedelta(hours=payload.expires_hours),
    )
    db.add(invite)
    await audit(db, admin.id, "invite.create", "invite", invite.id)
    await db.commit()
    return {"token": token, "expires_at": invite.expires_at}


@router.post("/auth/register", response_model=UserOut, status_code=201)
async def register(
    payload: RegisterRequest, response: Response, db: AsyncSession = Depends(get_db)
) -> User:
    invite = await db.scalar(
        select(Invite).where(Invite.token_hash == hash_token(payload.invite_token))
    )
    expired = (
        invite
        and invite.expires_at.replace(tzinfo=invite.expires_at.tzinfo or utcnow().tzinfo)
        <= utcnow()
    )
    if not invite or invite.used_at or expired:
        raise HTTPException(status_code=400, detail="Invalid or expired invite")
    if await db.scalar(select(User.id).where(User.username == payload.username.lower())):
        raise HTTPException(status_code=409, detail="Username already exists")
    provider = await provider_service.ensure_ollama(db)
    discovered = provider.discovered_models
    if not discovered:
        try:
            discovered = await provider_service.scan(provider)
        except HTTPException:
            discovered = []
    recommended = get_settings().turn_planner_model
    if not any(item.get("id") == recommended for item in discovered):
        recommended = discovered[0].get("id") if discovered else None
    user = User(
        username=payload.username.lower(),
        display_name=payload.display_name,
        password_hash=hash_password(payload.password),
        locale=payload.locale,
        default_provider_id=provider.id,
        default_model=payload.default_model or recommended,
    )
    db.add(user)
    invite.used_at = utcnow()
    await db.flush()
    await create_auth_session(db, user, response)
    await audit(db, user.id, "auth.register", "user", user.id)
    await db.commit()
    return user


@router.get("/providers", response_model=list[ProviderOut])
async def list_providers(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> list[Provider]:
    return list(
        (
            await db.scalars(
                select(Provider)
                .where(or_(Provider.owner_user_id.is_(None), Provider.owner_user_id == user.id))
                .order_by(Provider.is_local.desc(), Provider.created_at)
            )
        ).all()
    )


def is_local_url(value: str) -> bool:
    host = urlparse(value).hostname
    if host in ("localhost", None):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.endswith(".local")


@router.post("/providers", response_model=ProviderOut, status_code=201)
async def create_provider(
    payload: ProviderCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Provider:
    if payload.kind == ProviderKind.OLLAMA and not is_local_url(payload.base_url):
        raise HTTPException(status_code=400, detail="Ollama providers must be local")
    provider = Provider(
        owner_user_id=user.id,
        kind=payload.kind,
        label=payload.label,
        base_url=payload.base_url,
        api_key_ciphertext=secret_box.encrypt(payload.api_key) if payload.api_key else None,
        is_local=is_local_url(payload.base_url),
    )
    db.add(provider)
    await db.flush()
    await provider_service.scan(provider)
    await audit(
        db,
        user.id,
        "provider.create",
        "provider",
        provider.id,
        {"kind": payload.kind.value, "base_url": payload.base_url},
    )
    await db.commit()
    return provider


@router.post("/providers/{provider_id}/scan", response_model=ProviderOut)
async def scan_provider(
    provider_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Provider:
    provider = await db.get(Provider, provider_id)
    if not provider or provider.owner_user_id not in (None, user.id):
        raise HTTPException(status_code=404, detail="Provider not found")
    await provider_service.scan(provider)
    await db.commit()
    return provider


@router.delete("/providers/{provider_id}", status_code=204)
async def delete_provider(
    provider_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    provider = await db.get(Provider, provider_id)
    if not provider or provider.owner_user_id != user.id:
        raise HTTPException(status_code=404, detail="Provider not found")
    await audit(db, user.id, "provider.delete", "provider", provider.id)
    await db.delete(provider)
    await db.commit()


@router.get("/sessions", response_model=list[ConversationOut])
async def list_sessions(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> list[Conversation]:
    statement = (
        select(Conversation)
        .join(ConversationMember)
        .where(ConversationMember.user_id == user.id, Conversation.is_archived.is_(False))
        .order_by(Conversation.updated_at.desc())
    )
    return list((await db.scalars(statement)).unique().all())


@router.post("/sessions", response_model=ConversationOut, status_code=201)
async def create_session(
    payload: ConversationCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Conversation:
    if payload.kind == SessionKind.ROOM and payload.room_mode not in (
        "multi_device",
        "single_mic",
        "hybrid",
    ):
        raise HTTPException(status_code=400, detail="Invalid room capture mode")
    if payload.kind == SessionKind.ROOM and payload.room_mode == "single_mic":
        worker = await audio_service.worker_status()
        if not worker.get("speaker_embedding"):
            raise HTTPException(
                status_code=409,
                detail="Single-microphone rooms require the local speaker model",
            )
    provider = await db.get(Provider, payload.provider_id) if payload.provider_id else None
    if provider and provider.owner_user_id not in (None, user.id):
        raise HTTPException(status_code=403, detail="Provider access denied")
    conversation = Conversation(
        kind=payload.kind,
        owner_user_id=user.id,
        title=payload.title,
        retain_audio=payload.retain_audio,
        language=payload.language,
        provider_id=payload.provider_id,
        model_name=payload.model_name,
        voice_profile_id=payload.voice_profile_id,
        agent_name=payload.agent_name,
        agent_prompt=payload.agent_prompt,
        room_mode=payload.room_mode,
        external_disclosure=bool(provider and not provider.is_local),
    )
    db.add(conversation)
    await db.flush()
    db.add(
        ConversationMember(conversation_id=conversation.id, user_id=user.id, role=MemberRole.OWNER)
    )
    await audit(db, user.id, "conversation.create", "conversation", conversation.id)
    await db.commit()
    return conversation


@router.get("/sessions/{conversation_id}", response_model=ConversationOut)
async def get_session(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Conversation:
    return await require_conversation_access(conversation_id, user, db)


@router.patch("/sessions/{conversation_id}", response_model=ConversationOut)
async def update_session(
    conversation_id: str,
    payload: ConversationUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Conversation:
    conversation = await require_conversation_access(conversation_id, user, db)
    membership = await db.scalar(
        select(ConversationMember).where(
            ConversationMember.conversation_id == conversation_id,
            ConversationMember.user_id == user.id,
        )
    )
    persona_fields = {"agent_name", "agent_prompt"}
    owner_only_fields = {"provider_id", "model_name"}
    updates = payload.model_dump(exclude_unset=True)
    if "room_mode" in updates:
        if conversation.kind != SessionKind.ROOM or updates["room_mode"] is None:
            raise HTTPException(status_code=400, detail="收音方式仅适用于房间")
        if not membership or membership.role not in (MemberRole.OWNER, MemberRole.MODERATOR):
            raise HTTPException(status_code=403, detail="需要房主或协管权限")
        if updates["room_mode"] == "single_mic":
            worker = await audio_service.worker_status()
            if not worker.get("speaker_embedding"):
                raise HTTPException(status_code=409, detail="本机声纹服务尚未就绪")
    if conversation.kind == SessionKind.ROOM and persona_fields.intersection(updates):
        if membership.role not in (MemberRole.OWNER, MemberRole.MODERATOR):
            raise HTTPException(status_code=403, detail="Moderator required")
    if conversation.kind == SessionKind.ROOM and owner_only_fields.intersection(updates):
        if membership.role != MemberRole.OWNER:
            raise HTTPException(status_code=403, detail="Only the room owner can change its model")
    if updates.get("provider_id"):
        provider = await db.get(Provider, updates["provider_id"])
        if not provider or provider.owner_user_id not in (None, user.id):
            raise HTTPException(status_code=403, detail="Provider access denied")
        conversation.external_disclosure = not provider.is_local
    if updates.get("voice_profile_id"):
        voice = await db.get(VoiceProfile, updates["voice_profile_id"])
        if not voice or voice.owner_user_id != user.id:
            raise HTTPException(status_code=403, detail="Voice profile access denied")
    for key, value in updates.items():
        setattr(conversation, key, value)
    conversation.updated_at = utcnow()
    await audit(db, user.id, "conversation.update", "conversation", conversation.id, updates)
    await db.commit()
    return conversation


@router.delete("/sessions/{conversation_id}", status_code=204)
async def delete_session(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    conversation = await require_conversation_access(conversation_id, user, db)
    if conversation.owner_user_id != user.id:
        raise HTTPException(status_code=403, detail="Only the owner can delete this conversation")
    assets = (
        await db.scalars(select(AudioAsset).where(AudioAsset.conversation_id == conversation.id))
    ).all()
    for item in assets:
        asset_store.delete(item.storage_key)
    jobs = list(
        (
            await db.scalars(
                select(MeetingImport.id).where(MeetingImport.conversation_id == conversation.id)
            )
        ).all()
    )
    await audit(db, user.id, "conversation.delete", "conversation", conversation.id)
    await db.delete(conversation)
    await db.commit()
    await meeting_imports.discard(jobs)


@router.get("/sessions/{conversation_id}/messages", response_model=list[MessageOut])
async def list_messages(
    conversation_id: str,
    limit: int = 200,
    originals: bool = False,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[Message | MessageOut]:
    await require_conversation_access(conversation_id, user, db)
    statement = (
        select(Message)
        .where(
            Message.conversation_id == conversation_id,
            Message.superseded_at.is_not(None) if originals else Message.superseded_at.is_(None),
        )
        .order_by(Message.created_at.desc())
        .limit(min(limit, 500))
    )
    messages = list(reversed(list((await db.scalars(statement)).all())))
    speaker_ids = {message.speaker_id for message in messages if message.speaker_id}
    if speaker_ids:
        speakers = (
            await db.scalars(
                select(RoomSpeaker).where(
                    RoomSpeaker.conversation_id == conversation_id,
                    RoomSpeaker.id.in_(speaker_ids),
                )
            )
        ).all()
        labels = {speaker.id: speaker.display_name or speaker.label for speaker in speakers}
        return [
            MessageOut.model_validate(message).model_copy(
                update={"speaker_label": labels.get(message.speaker_id, message.speaker_label)}
            )
            for message in messages
        ]
    return messages


@router.post("/sessions/{conversation_id}/messages", response_model=MessageOut, status_code=201)
async def append_message(
    conversation_id: str,
    payload: MessageCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Message:
    conversation = await require_conversation_access(conversation_id, user, db)
    message = Message(
        conversation_id=conversation.id,
        author_user_id=user.id,
        role=MessageRole.USER,
        content=payload.content,
    )
    db.add(message)
    conversation.updated_at = utcnow()
    await db.commit()
    return message


@router.get("/rooms/{conversation_id}/imports", response_model=list[MeetingImportOut])
async def list_meeting_imports(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[MeetingImport]:
    room = await require_conversation_access(conversation_id, user, db)
    if room.kind != SessionKind.ROOM:
        raise HTTPException(status_code=404, detail="Room not found")
    imports = await db.scalars(
        select(MeetingImport)
        .where(MeetingImport.conversation_id == conversation_id)
        .order_by(MeetingImport.created_at.desc())
        .limit(50)
    )
    return list(imports.all())


@router.post("/rooms/{conversation_id}/imports", response_model=MeetingImportOut, status_code=202)
async def create_meeting_import(
    conversation_id: str,
    media: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MeetingImport:
    room = await require_conversation_access(conversation_id, user, db)
    if room.kind != SessionKind.ROOM:
        raise HTTPException(status_code=404, detail="Room not found")
    filename = Path(media.filename or "").name[:255]
    if Path(filename).suffix.casefold() not in MEDIA_SUFFIXES:
        raise HTTPException(status_code=415, detail="请选择常见的录音或视频文件")
    limit = get_settings().meeting_upload_mb * 1024**2
    if media.size and media.size > limit:
        raise HTTPException(status_code=413, detail="文件超过会议上传限制")
    job_id = new_id()
    target = import_directory() / f"{job_id}.media"
    try:
        size = 0
        with target.open("xb") as stream:
            target.chmod(0o600)
            while block := await media.read(1024**2):
                size += len(block)
                if size > limit:
                    raise HTTPException(status_code=413, detail="文件超过会议上传限制")
                stream.write(block)
        if not size:
            raise HTTPException(status_code=400, detail="文件为空")
        job = MeetingImport(
            id=job_id, conversation_id=conversation_id, author_user_id=user.id, filename=filename
        )
        db.add(job)
        await db.commit()
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    meeting_imports.start(job.id)
    return job


@router.get("/rooms/{conversation_id}/imports/{job_id}/transcript")
async def download_meeting_transcript(
    conversation_id: str,
    job_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> PlainTextResponse:
    await require_conversation_access(conversation_id, user, db)
    job = await db.get(MeetingImport, job_id)
    if not job or job.conversation_id != conversation_id or job.status != "completed":
        raise HTTPException(status_code=404, detail="转写尚未完成")
    rows = await db.execute(
        select(Message, RoomSpeaker.display_name)
        .outerjoin(RoomSpeaker, RoomSpeaker.id == Message.speaker_id)
        .where(Message.meeting_import_id == job_id, Message.superseded_at.is_(None))
        .order_by(Message.audio_start_ms, Message.created_at)
    )

    def timestamp(milliseconds: int) -> str:
        minutes, seconds = divmod(milliseconds // 1000, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    lines = [
        f"{timestamp(message.audio_start_ms or 0)}  "
        f"{name or message.speaker_label or '未辨识发言者'}\n{message.content}\n"
        for message, name in rows
    ]
    return PlainTextResponse(
        "\n".join(lines),
        headers={"Content-Disposition": 'attachment; filename="meeting-transcript.txt"'},
    )


@router.get("/rooms/{conversation_id}/transcript")
async def room_transcript(
    conversation_id: str,
    q: str = Query(default="", max_length=300),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    conversation = await require_conversation_access(conversation_id, user, db)
    if conversation.kind != SessionKind.ROOM:
        raise HTTPException(status_code=404, detail="Room not found")
    return await search_room_transcript(db, conversation_id, q.strip(), limit=25)


@router.get("/rooms/{conversation_id}/speakers", response_model=list[RoomSpeakerOut])
async def list_room_speakers(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[RoomSpeaker]:
    conversation = await require_conversation_access(conversation_id, user, db)
    if conversation.kind != SessionKind.ROOM:
        raise HTTPException(status_code=404, detail="Room not found")
    return list(
        (
            await db.scalars(
                select(RoomSpeaker)
                .where(
                    RoomSpeaker.conversation_id == conversation_id,
                )
                .order_by(RoomSpeaker.created_at)
            )
        ).all()
    )


@router.patch("/rooms/{conversation_id}/speakers/{speaker_id}", response_model=RoomSpeakerOut)
async def update_room_speaker(
    conversation_id: str,
    speaker_id: str,
    payload: RoomSpeakerUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> RoomSpeaker:
    conversation = await require_conversation_access(conversation_id, user, db)
    if conversation.kind != SessionKind.ROOM:
        raise HTTPException(status_code=404, detail="Room not found")
    membership = await db.scalar(
        select(ConversationMember).where(
            ConversationMember.conversation_id == conversation_id,
            ConversationMember.user_id == user.id,
        )
    )
    if not membership or membership.role not in (MemberRole.OWNER, MemberRole.MODERATOR):
        raise HTTPException(status_code=403, detail="需要房主或协管权限")
    speaker = await db.get(RoomSpeaker, speaker_id)
    if not speaker or speaker.conversation_id != conversation_id:
        raise HTTPException(status_code=404, detail="Speaker not found")
    for name, value in payload.model_dump(exclude_unset=True).items():
        setattr(speaker, name, (value or "").strip() or None)
    speaker.updated_at = utcnow()
    await db.commit()
    return speaker


@router.post("/rooms/{conversation_id}/members", status_code=201)
async def add_room_member(
    conversation_id: str,
    username: str = Form(...),
    role: MemberRole = Form(MemberRole.MEMBER),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    conversation = await require_conversation_access(conversation_id, user, db)
    if conversation.kind != SessionKind.ROOM:
        raise HTTPException(status_code=400, detail="Not a room")
    current = await db.scalar(
        select(ConversationMember).where(
            ConversationMember.conversation_id == conversation_id,
            ConversationMember.user_id == user.id,
        )
    )
    if current.role not in (MemberRole.OWNER, MemberRole.MODERATOR):
        raise HTTPException(status_code=403, detail="Moderator required")
    if role == MemberRole.OWNER:
        raise HTTPException(status_code=400, detail="Room ownership cannot be assigned here")
    if role == MemberRole.MODERATOR and current.role != MemberRole.OWNER:
        raise HTTPException(status_code=403, detail="Only the owner can assign moderators")
    target = await db.scalar(select(User).where(User.username == username.lower()))
    if not target:
        raise HTTPException(status_code=404, detail="User not found")
    existing = await db.scalar(
        select(ConversationMember).where(
            ConversationMember.conversation_id == conversation_id,
            ConversationMember.user_id == target.id,
        )
    )
    if existing:
        existing.role = role
    else:
        db.add(ConversationMember(conversation_id=conversation_id, user_id=target.id, role=role))
    await audit(
        db,
        user.id,
        "room.member.add",
        "conversation",
        conversation_id,
        {"user": target.id},
    )
    await db.commit()
    return {"user_id": target.id, "username": target.username, "role": role}


@router.get("/memories", response_model=list[MemoryOut])
async def list_memories(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> list[MemoryItem]:
    return list(
        (
            await db.scalars(
                select(MemoryItem)
                .where(MemoryItem.user_id == user.id)
                .order_by(MemoryItem.updated_at.desc())
            )
        ).all()
    )


@router.get("/memories/shares", response_model=list[MemoryShareOut])
async def list_memory_shares(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> list[MemoryShareOut]:
    rows = (
        await db.execute(
            select(RoomMemoryGrant.memory_id, Conversation.id, Conversation.title)
            .join(MemoryItem, MemoryItem.id == RoomMemoryGrant.memory_id)
            .join(Conversation, Conversation.id == RoomMemoryGrant.conversation_id)
            .where(
                MemoryItem.user_id == user.id,
                RoomMemoryGrant.revoked_at.is_(None),
            )
            .order_by(Conversation.title)
        )
    ).all()
    return [
        MemoryShareOut(memory_id=memory_id, conversation_id=room_id, room_title=title)
        for memory_id, room_id, title in rows
    ]


@router.post("/memories", response_model=MemoryOut, status_code=201)
async def create_memory(
    payload: MemoryCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MemoryItem:
    if user.memory_mode == MemoryMode.OFF:
        raise HTTPException(status_code=409, detail="Long-term memory is disabled")
    memory = MemoryItem(
        user_id=user.id,
        content=payload.content,
        category=payload.category,
        status=payload.status,
        created_by="user",
    )
    db.add(memory)
    await audit(db, user.id, "memory.create", "memory", memory.id)
    await db.commit()
    return memory


@router.patch("/memories/{memory_id}", response_model=MemoryOut)
async def update_memory(
    memory_id: str,
    payload: MemoryUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MemoryItem:
    memory = await db.get(MemoryItem, memory_id)
    if not memory or memory.user_id != user.id:
        raise HTTPException(status_code=404, detail="Memory not found")
    for key, value in payload.model_dump(exclude_unset=True).items():
        setattr(memory, key, value)
    memory.updated_at = utcnow()
    await audit(db, user.id, "memory.update", "memory", memory.id)
    await db.commit()
    return memory


@router.delete("/memories/{memory_id}", status_code=204)
async def delete_memory(
    memory_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    memory = await db.get(MemoryItem, memory_id)
    if not memory or memory.user_id != user.id:
        raise HTTPException(status_code=404, detail="Memory not found")
    await audit(db, user.id, "memory.delete", "memory", memory.id)
    await db.delete(memory)
    await db.commit()


@router.post("/memories/{memory_id}/share/{conversation_id}", status_code=201)
async def share_memory(
    memory_id: str,
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    memory = await db.get(MemoryItem, memory_id)
    if not memory or memory.user_id != user.id or memory.status != MemoryStatus.ACTIVE:
        raise HTTPException(status_code=404, detail="Active memory not found")
    conversation = await require_conversation_access(conversation_id, user, db)
    if conversation.kind != SessionKind.ROOM:
        raise HTTPException(status_code=400, detail="Memories can only be shared to rooms")
    grant = await db.scalar(
        select(RoomMemoryGrant).where(
            RoomMemoryGrant.memory_id == memory_id,
            RoomMemoryGrant.conversation_id == conversation_id,
        )
    )
    if grant:
        grant.revoked_at = None
    else:
        grant = RoomMemoryGrant(
            memory_id=memory_id, conversation_id=conversation_id, granted_by=user.id
        )
        db.add(grant)
    await audit(db, user.id, "memory.share", "memory", memory_id, {"room": conversation_id})
    await db.commit()
    return {"shared": True}


@router.delete("/memories/{memory_id}/share/{conversation_id}", status_code=204)
async def revoke_memory_share(
    memory_id: str,
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    grant = await db.scalar(
        select(RoomMemoryGrant).where(
            RoomMemoryGrant.memory_id == memory_id,
            RoomMemoryGrant.conversation_id == conversation_id,
            RoomMemoryGrant.granted_by == user.id,
        )
    )
    if not grant:
        raise HTTPException(status_code=404, detail="Grant not found")
    grant.revoked_at = utcnow()
    await audit(db, user.id, "memory.share.revoke", "memory", memory_id)
    await db.commit()


async def accessible_library_ids(
    db: AsyncSession, user: User, conversation_id: str | None = None
) -> list[str]:
    clauses = [
        Library.scope == LibraryScope.SYSTEM,
        (Library.scope == LibraryScope.USER) & (Library.owner_user_id == user.id),
    ]
    if conversation_id:
        await require_conversation_access(conversation_id, user, db)
        clauses.append(
            (Library.scope == LibraryScope.ROOM) & (Library.conversation_id == conversation_id)
        )
    return list((await db.scalars(select(Library.id).where(or_(*clauses)))).all())


@router.get("/libraries", response_model=list[LibraryOut])
async def list_libraries(
    conversation_id: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[Library]:
    ids = await accessible_library_ids(db, user, conversation_id)
    return list((await db.scalars(select(Library).where(Library.id.in_(ids)))).all()) if ids else []


@router.post("/libraries", response_model=LibraryOut, status_code=201)
async def create_library(
    payload: LibraryCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Library:
    if payload.scope == LibraryScope.SYSTEM and user.role != UserRole.ADMIN:
        raise HTTPException(status_code=403, detail="Admin required for system libraries")
    if payload.scope == LibraryScope.ROOM:
        if not payload.conversation_id:
            raise HTTPException(status_code=400, detail="Room library needs conversation_id")
        conversation = await require_conversation_access(payload.conversation_id, user, db)
        if conversation.kind != SessionKind.ROOM:
            raise HTTPException(status_code=400, detail="Not a room")
        membership = await db.scalar(
            select(ConversationMember).where(
                ConversationMember.conversation_id == conversation.id,
                ConversationMember.user_id == user.id,
            )
        )
        if membership.role not in (MemberRole.OWNER, MemberRole.MODERATOR):
            raise HTTPException(status_code=403, detail="Moderator required")
    library = Library(
        name=payload.name,
        scope=payload.scope,
        owner_user_id=None if payload.scope == LibraryScope.SYSTEM else user.id,
        conversation_id=payload.conversation_id,
        description=payload.description,
    )
    db.add(library)
    await audit(db, user.id, "library.create", "library", library.id)
    await db.commit()
    return library


@router.get("/libraries/{library_id}/documents", response_model=list[DocumentOut])
async def list_documents(
    library_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[Document]:
    if library_id not in await accessible_library_ids(db, user):
        library = await db.get(Library, library_id)
        if not library or not library.conversation_id:
            raise HTTPException(status_code=404, detail="Library not found")
        if library_id not in await accessible_library_ids(db, user, library.conversation_id):
            raise HTTPException(status_code=404, detail="Library not found")
    return list((await db.scalars(select(Document).where(Document.library_id == library_id))).all())


async def run_index(document_id: str) -> None:
    async with SessionLocal() as db:
        await index_document(db, document_id)


@router.post("/libraries/{library_id}/documents", response_model=DocumentOut, status_code=202)
async def upload_document(
    library_id: str,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Document:
    library = await db.get(Library, library_id)
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    can_write = library.owner_user_id == user.id or (
        library.scope == LibraryScope.SYSTEM and user.role == UserRole.ADMIN
    )
    if library.scope == LibraryScope.ROOM and library.conversation_id:
        conversation = await require_conversation_access(library.conversation_id, user, db)
        membership = await db.scalar(
            select(ConversationMember).where(
                ConversationMember.conversation_id == conversation.id,
                ConversationMember.user_id == user.id,
            )
        )
        can_write = bool(membership and membership.role in (MemberRole.OWNER, MemberRole.MODERATOR))
    if not can_write:
        raise HTTPException(status_code=403, detail="Library write denied")
    suffix = Path(file.filename or "document").suffix.lower()
    allowed = {".pdf", ".docx", ".md", ".txt", ".html", ".htm", ".csv", ".xlsx", ".pptx"}
    if suffix not in allowed:
        raise HTTPException(status_code=415, detail="Unsupported document format")
    raw = await file.read(get_settings().max_upload_mb * 1024 * 1024 + 1)
    if len(raw) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Document is too large")
    key, digest = asset_store.put(user.id, raw, suffix=suffix)
    document = Document(
        library_id=library.id,
        uploaded_by=user.id,
        filename=file.filename or f"document{suffix}",
        mime_type=file.content_type or "application/octet-stream",
        storage_key=key,
        sha256=digest,
    )
    db.add(document)
    await db.flush()
    await audit(db, user.id, "document.upload", "document", document.id)
    await db.commit()
    background.add_task(run_index, document.id)
    return document


@router.post(
    "/documents/{document_id}/publish/{conversation_id}",
    response_model=DocumentOut,
    status_code=202,
)
async def publish_document_to_room(
    document_id: str,
    conversation_id: str,
    background: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Document:
    source = await db.get(Document, document_id)
    if not source:
        raise HTTPException(status_code=404, detail="Document not found")
    source_library = await db.get(Library, source.library_id)
    if not source_library or source_library.id not in await accessible_library_ids(db, user):
        raise HTTPException(status_code=404, detail="Document not found")
    conversation = await require_conversation_access(conversation_id, user, db)
    if conversation.kind != SessionKind.ROOM:
        raise HTTPException(status_code=400, detail="Documents can only be published to rooms")
    membership = await db.scalar(
        select(ConversationMember).where(
            ConversationMember.conversation_id == conversation.id,
            ConversationMember.user_id == user.id,
        )
    )
    if not membership or membership.role not in (MemberRole.OWNER, MemberRole.MODERATOR):
        raise HTTPException(status_code=403, detail="Moderator required")
    target_library = await db.scalar(
        select(Library).where(
            Library.scope == LibraryScope.ROOM,
            Library.conversation_id == conversation.id,
            Library.name == "共享资料",
        )
    )
    if not target_library:
        target_library = Library(
            name="共享资料",
            scope=LibraryScope.ROOM,
            owner_user_id=conversation.owner_user_id,
            conversation_id=conversation.id,
            description="由房间成员明确发布的资料",
        )
        db.add(target_library)
        await db.flush()
    raw = asset_store.get(source.storage_key)
    suffix = Path(source.filename).suffix.lower()
    key, digest = asset_store.put(user.id, raw, suffix=suffix)
    published = Document(
        library_id=target_library.id,
        uploaded_by=user.id,
        filename=source.filename,
        mime_type=source.mime_type,
        storage_key=key,
        sha256=digest,
    )
    db.add(published)
    await db.flush()
    await audit(
        db,
        user.id,
        "document.publish",
        "document",
        published.id,
        {"source": source.id, "room": conversation.id},
    )
    await db.commit()
    background.add_task(run_index, published.id)
    return published


@router.get("/knowledge/search")
async def knowledge_search(
    q: str,
    conversation_id: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[dict]:
    ids = await accessible_library_ids(db, user, conversation_id)
    selection = model_catalog_service.resolve_local_stage(user, "text_embedding")
    return await search_libraries(db, ids, q, model_id=selection.id if selection else None)


@router.post("/voices/challenge", response_model=VoiceChallenge)
async def voice_challenge(
    request: Request, user: User = Depends(get_current_user)
) -> VoiceChallenge:
    challenge_id = secrets.token_urlsafe(24)
    locale = user.locale
    if locale == "system":
        locale = request.headers.get("accept-language", "").split(",", 1)[0].split(";", 1)[0]
    language = "zh" if locale.strip().casefold().split("-", 1)[0] == "zh" else "en"
    phrase = secrets.choice(CONSENT_PHRASES[language])
    expires = utcnow() + timedelta(minutes=10)
    voice_challenges[challenge_id] = (user.id, phrase, expires, language)
    return VoiceChallenge(challenge_id=challenge_id, phrase=phrase, expires_at=expires)


@router.get("/voices", response_model=list[VoiceOut])
async def list_voices(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> list[VoiceProfile]:
    return list(
        (
            await db.scalars(
                select(VoiceProfile)
                .where(VoiceProfile.owner_user_id == user.id)
                .order_by(VoiceProfile.created_at.desc())
            )
        ).all()
    )


@router.post("/voices", response_model=VoiceOut, status_code=201)
async def create_voice(
    challenge_id: str = Form(...),
    name: str = Form(...),
    language: str = Form("auto"),
    reference: UploadFile = File(...),
    consent: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> VoiceProfile:
    challenge = voice_challenges.pop(challenge_id, None)
    if not challenge or challenge[0] != user.id or challenge[2] <= utcnow():
        raise HTTPException(status_code=400, detail="Invalid or expired consent challenge")
    _, phrase, _, consent_language = challenge
    reference_raw = await reference.read(20 * 1024 * 1024 + 1)
    consent_raw = await consent.read(20 * 1024 * 1024 + 1)
    if not reference_raw or not consent_raw:
        raise HTTPException(status_code=400, detail="Both recordings are required")
    if len(reference_raw) > 20 * 1024 * 1024 or len(consent_raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Voice recording is too large")
    try:
        reference_wav, consent_wav = await asyncio.gather(
            normalize_audio(reference_raw, 24000),
            normalize_audio(consent_raw, 16000),
        )
        consent_pcm, _sample_rate = wav_to_pcm(consent_wav)
        asr_models = []
        for stage in ("asr_primary", "asr_secondary"):
            selection = model_catalog_service.resolve_local_stage(user, stage)
            if selection and selection.adapter != "disabled" and selection.id not in asr_models:
                asr_models.append(selection.id)
        speaker_selection = model_catalog_service.resolve_local_stage(user, "speaker_embedding")
        transcript, _detected = await audio_service.transcribe(
            consent_pcm, consent_language, model_ids=asr_models
        )
        verification_score = await audio_service.verify_speaker(
            reference_wav,
            consent_wav,
            model_id=speaker_selection.id if speaker_selection else None,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Consent verification failed: {exc}") from exc

    def normalize(value: str) -> str:
        return "".join(char for char in value.lower() if char.isalnum())

    expected = normalize(phrase)
    actual = normalize(transcript)
    phrase_score = difflib.SequenceMatcher(None, expected, actual).ratio()
    if phrase_score < 0.62:
        raise HTTPException(status_code=422, detail="Consent phrase did not match")

    ref_key, ref_hash = asset_store.put(user.id, reference_wav, suffix=".voice.wav")
    consent_key, consent_hash = asset_store.put(user.id, consent_wav, suffix=".consent.wav")
    ref_asset = AudioAsset(
        owner_user_id=user.id,
        kind="voice_reference",
        storage_key=ref_key,
        mime_type="audio/wav",
        sha256=ref_hash,
        size_bytes=len(reference_wav),
    )
    consent_asset = AudioAsset(
        owner_user_id=user.id,
        kind="voice_consent",
        storage_key=consent_key,
        mime_type="audio/wav",
        sha256=consent_hash,
        size_bytes=len(consent_wav),
    )
    db.add_all([ref_asset, consent_asset])
    await db.flush()
    profile = VoiceProfile(
        owner_user_id=user.id,
        name=name[:120],
        reference_asset_id=ref_asset.id,
        consent_asset_id=consent_asset.id,
        consent_phrase=phrase,
        language=language,
        is_verified=True,
        verification_score=verification_score,
        speaker_model=speaker_selection.model_id if speaker_selection else None,
    )
    db.add(profile)
    await audit(db, user.id, "voice.create", "voice", profile.id)
    await db.commit()
    return profile


@router.delete("/voices/{voice_id}", status_code=204)
async def delete_voice(
    voice_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    profile = await db.get(VoiceProfile, voice_id)
    if not profile or profile.owner_user_id != user.id:
        raise HTTPException(status_code=404, detail="Voice not found")
    for asset_id in (profile.reference_asset_id, profile.consent_asset_id):
        asset = await db.get(AudioAsset, asset_id)
        if asset:
            asset_store.delete(asset.storage_key)
            await db.delete(asset)
    await audit(db, user.id, "voice.delete", "voice", profile.id)
    await db.delete(profile)
    await db.commit()


@router.get("/admin/health", response_model=HealthOut)
async def health(
    _admin: User = Depends(get_admin), db: AsyncSession = Depends(get_db)
) -> HealthOut:
    from .realtime import realtime_manager

    ollama = "offline"
    try:
        async with httpx.AsyncClient(timeout=1) as client:
            response = await client.get(f"{get_settings().ollama_url}/api/version")
            if response.status_code == 200:
                ollama = response.json().get("version", "online")
    except (httpx.HTTPError, ValueError):
        pass
    return HealthOut(
        status="ok",
        version=__version__,
        database="ok" if await db.scalar(select(func.count(User.id))) is not None else "error",
        ollama=ollama,
        audio_worker="online" if await audio_service.worker_health() else "fallback",
        active_realtime_connections=realtime_manager.connection_count,
    )


@router.get("/admin/backup", response_class=FileResponse)
async def download_backup(_admin: User = Depends(get_admin)) -> FileResponse:
    archive = await asyncio.to_thread(create_backup)
    return FileResponse(
        archive,
        media_type="application/gzip",
        filename=archive.name,
        background=BackgroundTask(archive.unlink, missing_ok=True),
    )


@router.post("/admin/restore")
async def restore_instance(
    response: Response,
    backup: UploadFile = File(...),
    _admin: User = Depends(get_admin),
) -> dict:
    settings = get_settings()
    maximum = settings.max_backup_mb * 1024 * 1024
    total = 0
    with tempfile.NamedTemporaryFile(
        suffix=".tar.gz", dir=settings.data_dir / "tmp", delete=False
    ) as target:
        target_path = Path(target.name)
        while chunk := await backup.read(1024 * 1024):
            total += len(chunk)
            if total > maximum:
                target_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Backup is too large")
            target.write(chunk)
    try:
        await engine.dispose()
        await asyncio.to_thread(restore_backup, target_path)
        await init_db()
    except (ValueError, OSError, tarfile.TarError) as exc:
        raise HTTPException(status_code=422, detail=f"Restore failed: {exc}") from exc
    finally:
        target_path.unlink(missing_ok=True)
    response.delete_cookie("alingo_session", path="/")
    return {"restored": True, "reauthenticate": True}
