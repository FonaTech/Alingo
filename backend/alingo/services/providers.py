from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import Provider, ProviderKind, User, utcnow
from ..security import secret_box

CONTROL_TOKENS = ("</s>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>")


def sanitize_model_text(value: str) -> str:
    for token in CONTROL_TOKENS:
        value = value.replace(token, "")
    return value


def sanitize_stream_chunk(pending: str, chunk: str) -> tuple[str, str]:
    value = pending + chunk
    output: list[str] = []
    cursor = 0
    while True:
        matches = [
            (position, token)
            for token in CONTROL_TOKENS
            if (position := value.find(token, cursor)) >= 0
        ]
        if not matches:
            break
        position, token = min(matches, key=lambda item: item[0])
        output.append(value[cursor:position])
        cursor = position + len(token)
    remainder = value[cursor:]
    keep = 0
    for token in CONTROL_TOKENS:
        for length in range(min(len(remainder), len(token) - 1), 0, -1):
            if remainder.endswith(token[:length]):
                keep = max(keep, length)
                break
    if keep:
        output.append(remainder[:-keep])
        return "".join(output), remainder[-keep:]
    output.append(remainder)
    return "".join(output), ""


class ProviderService:
    def __init__(self) -> None:
        self.timeout = httpx.Timeout(60, connect=5)

    async def ensure_ollama(self, db: AsyncSession) -> Provider:
        provider = await db.scalar(
            select(Provider).where(
                Provider.kind == ProviderKind.OLLAMA,
                Provider.owner_user_id.is_(None),
            )
        )
        if provider:
            return provider
        provider = Provider(
            owner_user_id=None,
            kind=ProviderKind.OLLAMA,
            label="Local Ollama",
            base_url=get_settings().ollama_url,
            is_local=True,
        )
        db.add(provider)
        await db.flush()
        return provider

    async def scan(self, provider: Provider) -> list[dict]:
        headers = self._headers(provider)
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                if provider.kind == ProviderKind.OLLAMA:
                    response = await client.get(f"{provider.base_url}/api/tags")
                    response.raise_for_status()
                    models = []
                    for item in response.json().get("models", []):
                        details = item.get("details", {})
                        models.append(
                            {
                                "id": item.get("name") or item.get("model"),
                                "name": item.get("name") or item.get("model"),
                                "size": item.get("size"),
                                "parameter_size": details.get("parameter_size"),
                                "quantization": details.get("quantization_level"),
                                "local": True,
                            }
                        )
                else:
                    response = await client.get(f"{provider.base_url}/v1/models", headers=headers)
                    response.raise_for_status()
                    models = [
                        {"id": item.get("id"), "name": item.get("id"), "local": False}
                        for item in response.json().get("data", [])
                    ]
                models.sort(
                    key=lambda item: (
                        item.get("size") is None,
                        item.get("size") or 0,
                        item.get("name") or item.get("id") or "",
                    )
                )
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(status_code=502, detail=f"Provider scan failed: {exc}") from exc
        provider.discovered_models = models
        provider.last_scanned_at = utcnow()
        return models

    def _headers(self, provider: Provider) -> dict[str, str]:
        if not provider.api_key_ciphertext:
            return {}
        key = secret_box.decrypt(provider.api_key_ciphertext).decode()
        return {"Authorization": f"Bearer {key}"}

    async def resolve(
        self,
        db: AsyncSession,
        user: User,
        provider_id: str | None,
        model_name: str | None,
    ) -> tuple[Provider, str]:
        chosen_id = provider_id or user.default_provider_id
        provider = await db.get(Provider, chosen_id) if chosen_id else None
        if not provider:
            provider = await self.ensure_ollama(db)
        if provider.owner_user_id not in (None, user.id):
            raise HTTPException(status_code=403, detail="Provider is not owned by this user")
        model = model_name or user.default_model
        if not model:
            discovered = provider.discovered_models or await self.scan(provider)
            if not discovered:
                raise HTTPException(status_code=409, detail="No model selected")
            model = discovered[0]["id"]
        return provider, model

    async def stream_chat(
        self,
        provider: Provider,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 420,
    ) -> AsyncIterator[str]:
        headers = self._headers(provider)
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                if provider.kind == ProviderKind.OLLAMA:
                    pending = ""
                    async with client.stream(
                        "POST",
                        f"{provider.base_url}/api/chat",
                        json={
                            "model": model,
                            "messages": messages,
                            "stream": True,
                            "think": False,
                            "options": {
                                "temperature": temperature,
                                "num_predict": max_tokens,
                                "num_ctx": get_settings().ollama_context_length,
                            },
                        },
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line:
                                continue
                            payload = json.loads(line)
                            text, pending = sanitize_stream_chunk(
                                pending,
                                str(payload.get("message", {}).get("content", "")),
                            )
                            if text:
                                yield text
                    if pending:
                        tail = sanitize_model_text(pending)
                        if tail:
                            yield tail
                else:
                    pending = ""
                    async with client.stream(
                        "POST",
                        f"{provider.base_url}/v1/chat/completions",
                        headers=headers,
                        json={
                            "model": model,
                            "messages": messages,
                            "temperature": temperature,
                            "max_tokens": max_tokens,
                            "stream": True,
                        },
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                break
                            payload = json.loads(data)
                            text, pending = sanitize_stream_chunk(
                                pending,
                                str(
                                    payload.get("choices", [{}])[0]
                                    .get("delta", {})
                                    .get("content", "")
                                ),
                            )
                            if text:
                                yield text
                    if pending:
                        tail = sanitize_model_text(pending)
                        if tail:
                            yield tail
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

    async def complete_chat(
        self,
        provider: Provider,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 700,
        json_mode: bool = False,
    ) -> str:
        headers = self._headers(provider)
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                if provider.kind == ProviderKind.OLLAMA:
                    payload: dict = {
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "think": False,
                        "options": {
                            "temperature": temperature,
                            "num_predict": max_tokens,
                            "num_ctx": get_settings().ollama_context_length,
                        },
                    }
                    if json_mode:
                        payload["format"] = "json"
                    response = await client.post(f"{provider.base_url}/api/chat", json=payload)
                    response.raise_for_status()
                    return sanitize_model_text(
                        str(response.json().get("message", {}).get("content", ""))
                    ).strip()
                payload = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
                response = await client.post(
                    f"{provider.base_url}/v1/chat/completions", headers=headers, json=payload
                )
                response.raise_for_status()
                return sanitize_model_text(
                    str(
                        response.json()
                        .get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                ).strip()
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise RuntimeError(f"LLM maintenance request failed: {exc}") from exc

    async def complete_json(
        self,
        provider: Provider,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 700,
    ) -> dict:
        value = await self.complete_chat(
            provider,
            model,
            messages,
            temperature=0.1,
            max_tokens=max_tokens,
            json_mode=True,
        )
        if value.startswith("```"):
            value = value.removeprefix("```json").removeprefix("```")
            value = value.rsplit("```", 1)[0].strip()
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end < start:
            raise RuntimeError("LLM returned no JSON object")
        payload = json.loads(value[start : end + 1])
        if not isinstance(payload, dict):
            raise RuntimeError("LLM returned invalid JSON")
        return payload


provider_service = ProviderService()
