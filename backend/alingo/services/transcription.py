from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_ARTIFACT_BLOCKS = re.compile(
    r"[\(（\[]\s*(?:字幕(?:制作|製作|提供|翻译|翻譯)|subtitles?\s+(?:by|provided)|"
    r"captions?\s+(?:by|provided))[^\)）\]]{0,100}[\)）\]]",
    re.IGNORECASE,
)
_ARTIFACT_ONLY = re.compile(
    r"^(?:字幕(?:制作|製作|提供|翻译|翻譯).{0,60}|"
    r"subtitles?\s+(?:by|provided).{0,60}|"
    r"(?:thanks|thank you)\s+for\s+watching[.!！。]?|"
    r"请(?:点赞|訂閱|订阅|关注).{0,40}|"
    r"[\[【]?(?:music|silence|applause|音乐|音樂|掌声|掌聲)[\]】]?)$",
    re.IGNORECASE,
)
_NONSPEECH_TAG = re.compile(
    r"[\[【(（<]\s*(?:blank[\s_-]*audio|no[\s_-]*speech|silence|inaudible|"
    r"unintelligible|noise|music|applause)\s*[\]】)）>]",
    re.IGNORECASE,
)
_PHONETIC_NOISE = re.compile(r"(?:[ʕʔ]\s*)+")
_SPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]+", re.UNICODE)
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9._-]{2,}")


@dataclass(frozen=True, slots=True)
class TranscriptCandidate:
    text: str
    language: str
    backend: str


@dataclass(frozen=True, slots=True)
class WeightedTranscript:
    text: str
    raw_text: str
    language: str
    backend: str
    weight: float


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    primary_text: str
    language: str
    candidates: tuple[TranscriptCandidate, ...]


def clean_transcript(text: str) -> str:
    value = _ARTIFACT_BLOCKS.sub(" ", text)
    value = _NONSPEECH_TAG.sub(" ", value)
    value = _SPACE.sub(" ", value).strip(" \t\r\n,，.。;；:：-—")
    if (
        _ARTIFACT_ONLY.fullmatch(value)
        or _PHONETIC_NOISE.fullmatch(value)
        or not any(character.isalnum() for character in value)
    ):
        return ""
    return value


def _normalized(text: str) -> str:
    return _NON_WORD.sub("", text.casefold())


def transcript_similarity(first: str, second: str) -> float:
    left = _normalized(first)
    right = _normalized(second)
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def correct_known_terms(text: str, known_terms: tuple[str, ...]) -> str:
    replacements: list[tuple[int, int, str]] = []
    words = list(_LATIN_WORD.finditer(text))
    for term in known_terms:
        value = term.strip()
        if not _LATIN_WORD.fullmatch(value):
            continue
        best: tuple[float, re.Match[str]] | None = None
        for match in words:
            similarity = SequenceMatcher(None, match.group().casefold(), value.casefold()).ratio()
            if similarity < 0.72 or match.group().casefold() == value.casefold():
                continue
            if best is None or similarity > best[0]:
                best = (similarity, match)
        if best:
            replacements.append((best[1].start(), best[1].end(), value))
    for start, end, replacement in sorted(replacements, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _backend_reliability(backend: str) -> float:
    lowered = backend.casefold()
    if "qwen3" in lowered:
        return 0.54
    if "whisper" in lowered:
        return 0.46
    return 0.42


def rank_transcripts(
    candidates: tuple[TranscriptCandidate, ...], partial_text: str = ""
) -> list[WeightedTranscript]:
    prepared = [
        (candidate, clean_transcript(candidate.text))
        for candidate in candidates
        if candidate.text.strip()
    ]
    prepared = [(candidate, text) for candidate, text in prepared if text]
    if not prepared:
        return []

    raw_scores: list[float] = []
    for index, (candidate, text) in enumerate(prepared):
        others = [
            transcript_similarity(text, other_text)
            for other_index, (_other, other_text) in enumerate(prepared)
            if other_index != index
        ]
        agreement = sum(others) / len(others) if others else 1.0
        stability = transcript_similarity(text, partial_text) if partial_text else agreement
        reliability = _backend_reliability(candidate.backend)
        raw_scores.append(reliability * (0.55 + 0.30 * agreement + 0.15 * stability))

    total = sum(raw_scores) or 1.0
    ranked = [
        WeightedTranscript(
            text=text,
            raw_text=candidate.text,
            language=candidate.language,
            backend=candidate.backend,
            weight=score / total,
        )
        for (candidate, text), score in zip(prepared, raw_scores, strict=True)
    ]
    return sorted(ranked, key=lambda item: item.weight, reverse=True)


def consensus_confidence(candidates: list[WeightedTranscript]) -> float:
    if not candidates:
        return 0.0
    if len(candidates) == 1:
        return min(0.78, 0.48 + candidates[0].weight * 0.25)
    agreement = 0.0
    pair_weight = 0.0
    for index, candidate in enumerate(candidates):
        for other in candidates[index + 1 :]:
            weight = candidate.weight * other.weight
            agreement += transcript_similarity(candidate.text, other.text) * weight
            pair_weight += weight
    agreement = agreement / pair_weight if pair_weight else 0.0
    return max(0.0, min(0.98, 0.50 + 0.46 * agreement))
