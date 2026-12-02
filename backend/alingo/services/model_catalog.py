from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import Provider, User
from .providers import provider_service

PIPELINE_STAGES = {
    "turn_planner": ("轮次理解", "判断语义、说话是否完成以及是否应当回应"),
    "asr_primary": ("主语音识别", "生成当前语音片段的主要转写候选"),
    "asr_secondary": ("辅助语音识别", "与主识别并行采样，可关闭"),
    "tts": ("语音合成", "把最终模型回答转换为语音"),
    "text_embedding": ("文本向量", "用于本地知识库索引与检索"),
    "speaker_embedding": ("说话人向量", "用于房间说话人聚类与音色授权验证"),
}
LOCAL_STAGES = set(PIPELINE_STAGES) - {"turn_planner"}


def catalog_id(runtime: str, adapter: str, model_id: str) -> str:
    return f"{runtime}::{adapter}::{quote(model_id, safe='')}"


def parse_catalog_id(value: str) -> tuple[str, str, str]:
    parts = value.split("::", 2)
    if len(parts) != 3:
        raise ValueError("Invalid model catalog id")
    return parts[0], parts[1], unquote(parts[2])


@dataclass(frozen=True)
class CatalogModel:
    id: str
    name: str
    runtime: str
    adapter: str
    model_id: str
    stages: tuple[str, ...]
    size: int | None = None
    recommended_stages: tuple[str, ...] = ()
    provider_id: str | None = None
    details: dict[str, object] | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "runtime": self.runtime,
            "adapter": self.adapter,
            "model_id": self.model_id,
            "stages": list(self.stages),
            "size": self.size,
            "recommended_stages": list(self.recommended_stages),
            "provider_id": self.provider_id,
            "details": self.details or {},
        }


def _directory_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


class ModelCatalogService:
    def __init__(self) -> None:
        self._local_cache: tuple[float, list[CatalogModel]] | None = None

    def scan_local(self, *, refresh: bool = False) -> list[CatalogModel]:
        if self._local_cache and not refresh and time.monotonic() - self._local_cache[0] < 15:
            return self._local_cache[1]
        settings = get_settings()
        models: list[CatalogModel] = []
        whisper_root = settings.models_dir / "whisper"
        for path in sorted(whisper_root.glob("*.bin")):
            model_id = str(path.resolve())
            models.append(
                CatalogModel(
                    id=catalog_id("audio-worker", "whisper.cpp", model_id),
                    name=f"Whisper ({path.stem})",
                    runtime="audio-worker",
                    adapter="whisper.cpp",
                    model_id=model_id,
                    stages=("asr_primary", "asr_secondary"),
                    size=path.stat().st_size,
                    recommended_stages=("asr_secondary",),
                    details={"format": "ggml/gguf"},
                )
            )

        root = settings.models_dir / "huggingface"
        for path in sorted(item for item in root.glob("*") if item.is_dir()):
            config = _read_json(path / "config.json")
            model_type = str(config.get("model_type", "")).casefold()
            architectures = [str(item) for item in config.get("architectures") or []]
            architecture_text = " ".join(architectures).casefold()
            has_weights = any(path.glob("*.safetensors")) or any(path.rglob("*.ckpt"))
            if not config or not has_weights:
                continue
            display_name = path.name.replace("--", "/", 1)
            resolved = str(path.resolve())
            stages: tuple[str, ...] = ()
            adapter = ""
            recommended: tuple[str, ...] = ()
            if "asr" in model_type or "speech" in architecture_text:
                stages = ("asr_primary", "asr_secondary")
                adapter = "mlx-stt"
                if model_type == "qwen3_asr":
                    recommended = ("asr_primary",)
            elif model_type == "omnivoice":
                stages = ("tts",)
                adapter = "omnivoice-mlx"
            elif "tts" in model_type or model_type == "chatterbox":
                stages = ("tts",)
                adapter = "mlx-tts"
                if model_type == "chatterbox" and not settings.allow_system_tts_fallback:
                    recommended = ("tts",)
            elif (path / "hyperparams.yaml").is_file():
                stages = ("speaker_embedding",)
                adapter = "speechbrain"
                recommended = ("speaker_embedding",)
            elif (path / "modules.json").is_file() or model_type in {
                "bert",
                "distilbert",
                "roberta",
                "xlm-roberta",
            }:
                stages = ("text_embedding",)
                adapter = "transformers-embedding"
                recommended = ("text_embedding",)
            if not stages:
                continue
            models.append(
                CatalogModel(
                    id=catalog_id("audio-worker", adapter, resolved),
                    name=display_name,
                    runtime="audio-worker",
                    adapter=adapter,
                    model_id=resolved,
                    stages=stages,
                    size=_directory_size(path),
                    recommended_stages=recommended,
                    details={"model_type": model_type, "architectures": architectures},
                )
            )

        models.append(
            CatalogModel(
                id=catalog_id("builtin", "disabled", "disabled"),
                name="关闭辅助识别",
                runtime="builtin",
                adapter="disabled",
                model_id="disabled",
                stages=("asr_secondary",),
            )
        )
        if settings.allow_system_tts_fallback:
            models.append(
                CatalogModel(
                    id=catalog_id("builtin", "macos-say", "default"),
                    name="macOS 系统语音",
                    runtime="builtin",
                    adapter="macos-say",
                    model_id="default",
                    stages=("tts",),
                    recommended_stages=("tts",),
                )
            )
        self._local_cache = (time.monotonic(), models)
        return models

    async def scan_llms(
        self, db: AsyncSession, user: User, *, refresh: bool = False
    ) -> list[CatalogModel]:
        providers = list(
            (
                await db.scalars(
                    select(Provider).where(
                        or_(Provider.owner_user_id.is_(None), Provider.owner_user_id == user.id)
                    )
                )
            ).all()
        )
        if not providers:
            providers = [await provider_service.ensure_ollama(db)]
        result: list[CatalogModel] = []
        recommended_name = get_settings().turn_planner_model
        for provider in providers:
            if not provider.is_local:
                continue
            discovered = provider.discovered_models
            if refresh or not discovered:
                try:
                    discovered = await provider_service.scan(provider)
                except Exception:
                    discovered = provider.discovered_models or []
            for item in discovered:
                model_id = str(item.get("id") or item.get("name") or "").strip()
                if not model_id:
                    continue
                result.append(
                    CatalogModel(
                        id=catalog_id("provider", provider.id, model_id),
                        name=str(item.get("name") or model_id),
                        runtime="provider",
                        adapter=provider.id,
                        model_id=model_id,
                        stages=("turn_planner",),
                        size=item.get("size") if isinstance(item.get("size"), int) else None,
                        recommended_stages=("turn_planner",)
                        if model_id == recommended_name
                        else (),
                        provider_id=provider.id,
                        details={
                            "provider": provider.label,
                            "parameter_size": item.get("parameter_size"),
                            "quantization": item.get("quantization"),
                        },
                    )
                )
        return result

    @staticmethod
    def choose(
        models: list[CatalogModel], stage: str, selected_id: str | None
    ) -> CatalogModel | None:
        candidates = [item for item in models if stage in item.stages]
        if selected_id:
            selected = next((item for item in candidates if item.id == selected_id), None)
            if selected:
                return selected
        recommended = next(
            (item for item in candidates if stage in item.recommended_stages), None
        )
        if recommended:
            return recommended
        candidates.sort(key=lambda item: (item.size is None, item.size or 0, item.name.casefold()))
        return candidates[0] if candidates else None

    def resolve_local_stage(self, user: User, stage: str) -> CatalogModel | None:
        return self.resolve_local_preferences(user.pipeline_models or {}, stage)

    def resolve_local_preferences(
        self, preferences: dict[str, str], stage: str
    ) -> CatalogModel | None:
        if stage not in LOCAL_STAGES:
            raise ValueError(f"Not a local model stage: {stage}")
        selected = preferences.get(stage)
        return self.choose(self.scan_local(), stage, selected)

    async def resolve_planner(
        self, db: AsyncSession, user: User
    ) -> tuple[Provider, str, CatalogModel]:
        models = await self.scan_llms(db, user)
        selected = (user.pipeline_models or {}).get("turn_planner")
        choice = self.choose(models, "turn_planner", selected)
        if not choice or not choice.provider_id:
            raise RuntimeError("No scanned local model can perform turn planning")
        provider = await db.get(Provider, choice.provider_id)
        if not provider or not provider.is_local:
            raise RuntimeError("The selected turn planner is unavailable")
        return provider, choice.model_id, choice

    async def catalog(
        self, db: AsyncSession, user: User, *, refresh: bool = False
    ) -> dict[str, object]:
        models = self.scan_local(refresh=refresh) + await self.scan_llms(
            db, user, refresh=refresh
        )
        preferences = user.pipeline_models or {}
        stages = []
        for stage, (label, description) in PIPELINE_STAGES.items():
            choices = [item for item in models if stage in item.stages]
            resolved = self.choose(choices, stage, preferences.get(stage))
            recommended = next(
                (item for item in choices if stage in item.recommended_stages), None
            )
            stages.append(
                {
                    "id": stage,
                    "label": label,
                    "description": description,
                    "selected_id": preferences.get(stage),
                    "resolved_id": resolved.id if resolved else None,
                    "recommended_id": recommended.id if recommended else None,
                    "models": [item.as_dict() for item in choices],
                }
            )
        return {"stages": stages, "scanned_at": time.time()}


model_catalog_service = ModelCatalogService()
