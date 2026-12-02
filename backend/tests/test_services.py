from __future__ import annotations

import asyncio
import io
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from alingo import audio_worker
from alingo.models import SessionKind
from alingo.realtime import RealtimeConnection, RealtimeManager
from alingo.services.audio import pcm_to_wav, wav_to_pcm
from alingo.services.meeting_diarization import (
    PCM_SECOND,
    MeetingSpan,
    exclusive_spans,
    overlap_regions,
    split_for_transcription,
    voice_similarity,
)
from alingo.services.model_catalog import CatalogModel, ModelCatalogService
from alingo.services.multilingual_endpoint import Prediction
from alingo.services.providers import sanitize_model_text, sanitize_stream_chunk
from alingo.services.rag import extract_sections
from alingo.services.room_transcript import SPEAKER_STEP, join_room_text, speaker_boundaries
from alingo.services.smart_turn import load_smart_turn, log_mel
from alingo.services.transcription import (
    TranscriptCandidate,
    clean_transcript,
    consensus_confidence,
    correct_known_terms,
    rank_transcripts,
)
from docx import Document


def test_pcm_wav_roundtrip():
    pcm = b"\x00\x00\x10\x00" * 800
    restored, sample_rate = wav_to_pcm(pcm_to_wav(pcm, 16000))
    assert restored == pcm
    assert sample_rate == 16000


async def test_whisper_server_preserves_detected_language(monkeypatch, tmp_path):
    model = tmp_path / "whisper.bin"
    monkeypatch.setattr(
        audio_worker,
        "get_settings",
        lambda: SimpleNamespace(whisper_model=model, whisper_server_url="http://127.0.0.1:8772"),
    )
    monkeypatch.setattr(audio_worker, "_server_reachable", AsyncMock(return_value=True))
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"text": "Rozpocznijmy spotkanie.", "language": "polish"},
    )
    post = AsyncMock(return_value=response)
    client = AsyncMock()
    client.__aenter__.return_value.post = post
    monkeypatch.setattr(audio_worker.httpx, "AsyncClient", lambda **_: client)

    result = await audio_worker._transcribe_whisper(b"audio", "auto", str(model))

    assert result["language"] == "pl"
    assert result["text"] == "Rozpocznijmy spotkanie."
    assert post.call_args.kwargs["data"]["response_format"] == "verbose_json"
    assert post.call_args.kwargs["data"]["no_language_probabilities"] == "true"


def test_docx_extraction():
    document = Document()
    document.add_heading("Alingo", level=1)
    document.add_paragraph("Local knowledge stays on this machine.")
    target = io.BytesIO()
    document.save(target)
    sections = extract_sections("knowledge.docx", target.getvalue())
    assert "Alingo" in sections[0][1]
    assert "Local knowledge" in sections[0][1]


def test_sentence_segmentation_and_emotion():
    manager = RealtimeManager()
    sentences, remainder = manager._take_sentences("你好！这是第二句，还没有结束")
    assert sentences == ["你好！"]
    assert remainder == "这是第二句，还没有结束"
    assert manager._infer_emotion("太棒了！") == "cheerful"
    assert manager._rule_memory_candidates("我喜欢简洁的回答") == [
        {
            "content": "用户偏好简洁的回答",
            "category": "preference",
            "confidence": 0.92,
            "created_by": "agent-rule",
        }
    ]
    assert manager._rule_memory_candidates("我喜欢使用密码 123456") == []


def test_transcript_artifacts_are_removed_before_fusion():
    assert clean_transcript("(字幕製作:貝爾) (字幕製作:貝爾) 哈囉") == "哈囉"
    assert clean_transcript("(字幕制作：测试)") == ""
    assert clean_transcript("[BLANK_AUDIO]") == ""
    assert clean_transcript("ʕ ʔ ʔ ʔ ʔ") == ""
    assert clean_transcript("[BLANK_AUDIO] 嗯，第二个") == "嗯，第二个"
    assert clean_transcript("Oui") == "Oui"
    assert clean_transcript("۲") == "۲"
    assert correct_known_terms("你好 Olingo", ("Alingo",)) == "你好 Alingo"


def test_transcript_candidates_receive_normalized_consensus_weights():
    candidates = (
        TranscriptCandidate("你好，这里是 Olingo", "zh", "qwen3-asr"),
        TranscriptCandidate("你好,这里是Olingo", "zh", "whisper.cpp"),
    )
    ranked = rank_transcripts(candidates, "你好这里是Olingo")
    assert ranked[0].backend == "qwen3-asr"
    assert sum(item.weight for item in ranked) == pytest.approx(1.0)
    assert consensus_confidence(ranked) > 0.9


@pytest.mark.parametrize("confidence", (0.32, 0.96))
def test_agent_questions_keep_short_user_answers(confidence):
    payload = {
        "addressee": "unclear",
        "utterance_state": "incomplete",
        "next_turn_owner": "speaker",
        "decision_confidence": confidence,
        "answers_agent_question": True,
    }
    for private in (True, False):
        plan = RealtimeManager._parse_turn_plan(
            payload, continuation_timeout=False, recent_agent_question=True, private=private
        )
        assert (plan.action, plan.reason) == ("respond", "answer_to_agent")


@pytest.mark.parametrize("next_turn_owner", ("agent", "other_participant", "group"))
def test_room_discussion_is_recorded_and_acoustic_endpoint_can_end_private_wait(next_turn_owner):
    payload = {
        "addressee": "group",
        "utterance_state": "complete",
        "next_turn_owner": next_turn_owner,
        "decision_confidence": 0.99,
    }
    plan = RealtimeManager._parse_turn_plan(payload, continuation_timeout=False, private=False)
    assert (plan.action, plan.reason) == ("record", "room_conversation")
    payload.update(addressee="agent", utterance_state="incomplete", next_turn_owner="speaker")
    plan = RealtimeManager._parse_turn_plan(
        payload, continuation_timeout=False, acoustic_end_supported=True
    )
    assert plan.action == "respond"


def test_turn_planner_distinguishes_noise_from_a_contextual_answer():
    payload = {
        "addressee": "none",
        "utterance_state": "incomplete",
        "next_turn_owner": "none",
        "speech_quality": "noise",
        "decision_confidence": 0.92,
        "answers_agent_question": True,
    }
    for private in (True, False):
        plan = RealtimeManager._parse_turn_plan(
            payload, continuation_timeout=False, recent_agent_question=True, private=private
        )
        assert (plan.action, plan.reason) == ("ignore", "non_speech")
    plan = RealtimeManager._parse_turn_plan(
        {**payload, "speech_quality": "speech"},
        continuation_timeout=False,
        recent_agent_question=True,
        private=False,
    )
    assert (plan.action, plan.reason) == ("respond", "answer_to_agent")


def test_speaker_cut_requires_a_supported_change():
    voice = [1.0, 0.0]
    new_voice = [0.0, 1.0]
    centers = [SPEAKER_STEP * i for i in range(1, 5)]
    vectors = np.asarray([voice, voice, voice, new_voice, voice, new_voice, new_voice, new_voice])
    assert speaker_boundaries(centers, vectors, 0.34) == [centers[1]]
    vectors[5] = voice
    assert speaker_boundaries(centers, vectors, 0.34) == []


def test_meeting_overlap_has_single_copy_and_same_speaker_pauses_bridge():
    segments = [
        MeetingSpan(0, 4 * PCM_SECOND, 2),
        MeetingSpan(4 * PCM_SECOND + 6400, 7 * PCM_SECOND, 2),
        MeetingSpan(6 * PCM_SECOND, 9 * PCM_SECOND, 3),
    ]
    first, second = exclusive_spans(segments, 10 * PCM_SECOND)
    assert first == MeetingSpan(0, 6 * PCM_SECOND + PCM_SECOND // 2, 2)
    assert second.start == first.end
    assert second.speaker == 3


def test_meeting_overlap_keeps_every_active_cluster():
    spans = [
        MeetingSpan(0, 3 * PCM_SECOND, 1),
        MeetingSpan(PCM_SECOND, 4 * PCM_SECOND, 2),
        MeetingSpan(2 * PCM_SECOND, 4 * PCM_SECOND, 3),
    ]
    overlaps = overlap_regions(spans, 4 * PCM_SECOND)
    assert [(span.start // PCM_SECOND, span.speakers) for span in overlaps] == [
        (1, (1, 2)),
        (2, (1, 2, 3)),
        (3, (2, 3)),
    ]


def test_new_room_voice_signature_accepts_an_existing_profile():
    primary = np.zeros(192, dtype=np.float32)
    primary[0] = 1
    detailed = np.zeros(448, dtype=np.float32)
    detailed[0] = np.sqrt(0.65)
    detailed[192] = np.sqrt(0.35)
    assert voice_similarity(primary, detailed) == pytest.approx(1.0)


def test_long_meeting_asr_slices_preserve_every_sample():
    samples = np.full(31 * 16000, 3500, dtype="<i2")
    samples[19 * 16000 : 20 * 16000] = 0
    pcm = samples.tobytes()
    first, second = split_for_transcription(pcm, 0, len(pcm))
    assert 19 * PCM_SECOND <= first[1] < 20 * PCM_SECOND
    assert first[0] == 0 and first[1] == second[0] and second[1] == len(pcm)
    assert join_room_text(["这个方案能不能", "接着讨论"]) == "这个方案能不能接着讨论"
    assert join_room_text(["this proposal", "needs more time"]) == "this proposal needs more time"


def test_turn_plan_validation_and_timeout_are_generic():
    payload = {
        "addressee": "agent",
        "addressee_evidence": "The agent owns the active exchange.",
        "utterance_state": "complete",
        "next_turn_owner": "agent",
        "decision_confidence": 0.91,
        "intent_summary": "The participant expects the agent to take the floor.",
        "response_guidance": "Use the trusted runtime context where relevant.",
    }
    plan = RealtimeManager._parse_turn_plan(payload, continuation_timeout=False)
    assert plan.action == "respond"
    assert plan.confidence == pytest.approx(0.91)

    payload["utterance_state"] = "incomplete"
    payload["next_turn_owner"] = "speaker"
    timed_out = RealtimeManager._parse_turn_plan(payload, continuation_timeout=True)
    assert timed_out.action == "respond"
    assert timed_out.reason == "clarify_incomplete_turn"
    with pytest.raises(ValueError):
        RealtimeManager._parse_turn_plan(
            {**payload, "addressee": "somebody"}, continuation_timeout=False
        )


def test_pending_segments_preserve_language_boundaries_and_model_output_is_clean():
    assert RealtimeManager._combine_utterances("我想问", "现在的安排") == "我想问现在的安排"
    assert RealtimeManager._combine_utterances("please tell", "me more") == "please tell me more"
    assert sanitize_model_text("回答完成</s><|im_end|>") == "回答完成"
    first, pending = sanitize_stream_chunk("", "回答完成</")
    second, pending = sanitize_stream_chunk(pending, "s><|im_")
    third, pending = sanitize_stream_chunk(pending, "end|>")
    assert first + second + third + sanitize_model_text(pending) == "回答完成"


def test_model_catalog_prefers_explicit_then_recommended_then_compatible():
    service = ModelCatalogService()
    compact = CatalogModel(
        id="compact",
        name="Compact",
        runtime="provider",
        adapter="provider-a",
        model_id="compact",
        stages=("turn_planner",),
        size=1,
    )
    recommended = CatalogModel(
        id="recommended",
        name="Recommended",
        runtime="provider",
        adapter="provider-a",
        model_id="recommended",
        stages=("turn_planner",),
        size=4,
        recommended_stages=("turn_planner",),
    )
    models = [compact, recommended]
    assert service.choose(models, "turn_planner", "compact") == compact
    assert service.choose(models, "turn_planner", "missing") == recommended
    assert service.choose([compact], "turn_planner", "missing") == compact


class _RealtimeSocket:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.events.append(payload)

    async def send_bytes(self, _payload: bytes) -> None:
        return None


def _voice_connection(*, sample_rate=16000) -> RealtimeConnection:
    return RealtimeConnection(
        websocket=_RealtimeSocket(),  # type: ignore[arg-type]
        user=SimpleNamespace(id="user"),  # type: ignore[arg-type]
        conversation=SimpleNamespace(  # type: ignore[arg-type]
            id="conversation", language="zh", kind=SessionKind.PRIVATE
        ),
        sample_rate=sample_rate,
        recording_active=True,
        continuous_audio=True,
    )


def _voiced_pcm(sample_rate=16000, *, rising=False) -> bytes:
    t = np.arange(round(sample_rate * 0.6)) / sample_rate
    pitch = 115 * np.exp(1.55 * t) if rising else np.full_like(t, 180)
    phase = 2 * np.pi * np.cumsum(pitch) / sample_rate
    voice = 1600 * np.sin(phase) + 1700 * np.sin(4 * phase) + 1100 * np.sin(8 * phase)
    if not rising:
        voice *= 0.65 + 0.35 * np.sin(2 * np.pi * 3 * t)
    return voice.astype("<i2").tobytes()


def test_packaged_smart_turn_accepts_short_audio():
    voiced = _voiced_pcm()
    features = log_mel(voiced)
    assert features.shape == (80, 800)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()

    model = load_smart_turn()
    assert model is not None
    assert 0 <= model.score(voiced) <= 1


@pytest.mark.asyncio
async def test_continuous_vad_keeps_only_preroll_after_background_noise():
    connection = _voice_connection()
    manager = RealtimeManager()
    noise = np.random.default_rng(1).normal(0, 1200, 16000).astype("<i2").tobytes()
    offset = np.full(16000, 4000, dtype="<i2").tobytes()
    await manager._accept_audio(connection, noise + offset)
    assert len(connection.audio) <= connection.sample_rate * 2 * 0.32
    assert not connection.speech_detected
    assert not connection.websocket.events


@pytest.mark.asyncio
async def test_continuous_vad_commits_after_short_pause_and_fragmented_44100_hz_input():
    connection = _voice_connection(sample_rate=44100)
    manager = RealtimeManager()
    start = AsyncMock()
    manager._start_generation = start  # type: ignore[method-assign]
    voice = _voiced_pcm(connection.sample_rate)
    silence = b"\0\0" * (connection.sample_rate // 2)
    stream = voice + silence + voice
    for offset in range(0, len(stream), 1051):
        await manager._accept_audio(connection, stream[offset : offset + 1051])
    assert connection.speech_detected
    start.assert_not_awaited()
    await manager._accept_audio(connection, silence + silence)
    start.assert_awaited_once()
    assert len(start.call_args.kwargs["pcm"]) == 16000 * 2 * 2.6
    assert [event["type"] for event in connection.websocket.events] == [
        "input.speech_started",
        "input.committed",
    ]
    assert connection.recording_active


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "resumes"), [("en-US", True), ("ja", False), ("tam", False)])
async def test_endpoint_prediction_only_starts_transcription_speculatively(
    monkeypatch, language, resumes
):
    def predict(_pcm):
        return Prediction(0.9, 0.8, "multilingual-fusion")

    async def transcribe(_connection, _pcm):
        if resumes:
            await asyncio.Future()
        return None

    monkeypatch.setattr("alingo.realtime.predict_endpoint", predict)
    connection = _voice_connection()
    connection.conversation.language = language
    manager = RealtimeManager()
    start = AsyncMock()
    manager._start_generation = start  # type: ignore[method-assign]
    manager._preview_transcription = transcribe  # type: ignore[method-assign]

    voice = _voiced_pcm()
    await manager._accept_audio(connection, voice + b"\0\0" * 8000)
    assert connection.endpoint_task is not None
    await connection.endpoint_task
    preview = connection.preview_task
    assert preview is not None
    start.assert_not_awaited()
    assert connection.speech_detected

    if resumes:
        await manager._accept_audio(connection, voice)
        with pytest.raises(asyncio.CancelledError):
            await preview
        assert connection.preview_task is None
        start.assert_not_awaited()
    else:
        await manager._accept_audio(connection, b"\0\0" * 6400)
        await preview
        start.assert_awaited_once()
        assert start.call_args.kwargs["preview"] is preview
        assert connection.websocket.events[-1]["speculative_asr"]
        assert connection.websocket.events[-1]["acoustic_endpoint_model"] == "multilingual-fusion"
        assert connection.websocket.events[-1]["pause_ms"] == 900


@pytest.mark.asyncio
async def test_slow_endpoint_model_does_not_delay_normal_commit(monkeypatch):
    started = Event()
    release = Event()

    def predict(_pcm):
        started.set()
        release.wait(timeout=3)
        return Prediction(0.9, 0.8, "multilingual-fusion")

    monkeypatch.setattr("alingo.realtime.predict_endpoint", predict)
    connection = _voice_connection()
    manager = RealtimeManager()
    start = AsyncMock()
    manager._start_generation = start  # type: ignore[method-assign]
    preview = AsyncMock()
    manager._preview_transcription = preview  # type: ignore[method-assign]

    try:
        await manager._accept_audio(connection, _voiced_pcm() + b"\0\0" * 8000)
        assert await asyncio.to_thread(started.wait, 1)
        pending = connection.endpoint_task
        assert pending is not None
        await manager._accept_audio(connection, b"\0\0" * 6400)
        start.assert_awaited_once()
        assert start.call_args.kwargs["preview"] is None
        with pytest.raises(asyncio.CancelledError):
            await pending
        preview.assert_not_awaited()
    finally:
        release.set()


@pytest.mark.asyncio
async def test_rising_pitch_extends_endpoint_pause():
    connection = _voice_connection()
    manager = RealtimeManager()
    start = AsyncMock()
    manager._start_generation = start  # type: ignore[method-assign]
    await manager._accept_audio(connection, _voiced_pcm(rising=True))
    await manager._accept_audio(connection, b"\0\0" * 14400)
    assert connection.speech_detected
    start.assert_not_awaited()
    await manager._accept_audio(connection, b"\0\0" * 6400)
    start.assert_awaited_once()


@pytest.mark.asyncio
async def test_continuous_audio_rejoins_speech_during_transcription():
    connection = _voice_connection()
    manager = RealtimeManager()
    first_started = asyncio.Event()
    first_cancelled = asyncio.Event()
    clips = []

    async def transcribe(_connection, *, pcm, **_kwargs):
        clips.append(pcm)
        if len(clips) == 1:
            first_started.set()
            try:
                await asyncio.Future()
            finally:
                first_cancelled.set()

    manager._process_turn = transcribe  # type: ignore[method-assign]
    voice = _voiced_pcm()
    silence = b"\0\0" * 14400
    await manager._accept_audio(connection, voice + silence)
    await asyncio.wait_for(first_started.wait(), 1)
    assert connection.recording_active
    await manager._accept_audio(connection, voice + silence)
    await connection.generation_task
    assert first_cancelled.is_set()
    assert clips == [voice + silence, voice + silence + b"\0\0" * 1920 + voice + silence]


@pytest.mark.asyncio
async def test_pending_utterance_replans_after_generic_grace(monkeypatch):
    from alingo.config import get_settings

    socket = _RealtimeSocket()
    connection = RealtimeConnection(
        websocket=socket,  # type: ignore[arg-type]
        user=SimpleNamespace(id="user"),  # type: ignore[arg-type]
        conversation=SimpleNamespace(id="conversation"),  # type: ignore[arg-type]
    )
    manager = RealtimeManager()
    revision = manager._store_pending(
        connection,
        text="我想问一下",
        raw_text="我想问一下",
        language="zh",
        confidence=0.8,
        alternatives=[],
        pcm=b"\x00\x00" * 1600,
    )
    start = AsyncMock()
    manager._start_generation = start  # type: ignore[method-assign]
    monkeypatch.setattr(get_settings(), "continuation_grace_seconds", 0.0)

    manager._schedule_continuation(connection, revision)
    task = connection.continuation_task
    assert task is not None
    await task

    start.assert_awaited_once_with(
        connection,
        text="我想问一下",
        continuation_timeout=True,
    )
