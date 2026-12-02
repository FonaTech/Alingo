from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_bootstrap_login_and_private_session(client, monkeypatch):
    from alingo.services.providers import provider_service

    async def fake_scan(provider):
        provider.discovered_models = [
            {"id": "local-test:1b", "name": "local-test:1b", "local": True}
        ]
        return provider.discovered_models

    monkeypatch.setattr(provider_service, "scan", fake_scan)
    response = await client.post(
        "/api/v1/setup/bootstrap",
        json={
            "username": "admin",
            "display_name": "Admin",
            "password": "correct-horse-battery",
            "default_model": "local-test:1b",
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["role"] == "admin"
    assert response.json()["locale"] == "system"
    assert response.json()["pipeline_models"] == {}
    assert client.cookies.get("alingo_session")

    catalog = await client.get("/api/v1/models/catalog")
    assert catalog.status_code == 200, catalog.text
    planner = next(item for item in catalog.json()["stages"] if item["id"] == "turn_planner")
    assert planner["resolved_id"]
    selected = planner["models"][0]["id"]
    updated = await client.patch(
        "/api/v1/auth/me", json={"pipeline_models": {"turn_planner": selected}}
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["pipeline_models"]["turn_planner"] == selected

    response = await client.patch("/api/v1/auth/me", json={"memory_mode": "confirm"})
    assert response.status_code == 200
    assert response.json()["memory_mode"] == "confirm"
    assert response.json()["locale"] == "system"

    english = (await client.post("/api/v1/voices/challenge")).json()["phrase"]
    assert english.isascii()
    system_chinese = await client.post(
        "/api/v1/voices/challenge", headers={"Accept-Language": "zh-TW,zh;q=0.8"}
    )
    assert not system_chinese.json()["phrase"].isascii()
    updated = await client.patch("/api/v1/auth/me", json={"locale": "zh-CN"})
    assert updated.status_code == 200
    assert updated.json()["locale"] == "zh-CN"
    assert updated.json()["memory_mode"] == "confirm"
    assert (await client.get("/api/v1/auth/me")).json()["locale"] == "zh-CN"
    chinese = (await client.post("/api/v1/voices/challenge")).json()["phrase"]
    assert not chinese.isascii()
    assert (await client.patch("/api/v1/auth/me", json={"locale": "es"})).status_code == 422

    response = await client.post(
        "/api/v1/sessions",
        json={
            "kind": "private",
            "title": "Test conversation",
            "retain_audio": False,
            "language": "zh",
        },
    )
    assert response.status_code == 201, response.text
    conversation_id = response.json()["id"]

    message = await client.post(
        f"/api/v1/sessions/{conversation_id}/messages", json={"content": "hello"}
    )
    assert message.status_code == 201
    history = await client.get(f"/api/v1/sessions/{conversation_id}/messages")
    assert [item["content"] for item in history.json()] == ["hello"]


@pytest.mark.asyncio
async def test_invited_user_is_isolated(client, monkeypatch):
    from alingo.services.providers import provider_service

    async def fake_scan(provider):
        provider.discovered_models = [{"id": "tiny", "name": "tiny", "local": True}]
        return provider.discovered_models

    monkeypatch.setattr(provider_service, "scan", fake_scan)
    await client.post(
        "/api/v1/setup/bootstrap",
        json={
            "username": "owner",
            "display_name": "Owner",
            "password": "a-secure-owner-password",
            "default_model": "tiny",
        },
    )
    first = await client.post(
        "/api/v1/sessions",
        json={"kind": "private", "title": "Private", "retain_audio": False},
    )
    private_id = first.json()["id"]
    invite = await client.post("/api/v1/auth/invites", json={"expires_hours": 24})
    token = invite.json()["token"]
    await client.post("/api/v1/auth/logout")

    registered = await client.post(
        "/api/v1/auth/register",
        json={
            "username": "member",
            "display_name": "Member",
            "password": "a-secure-member-password",
            "invite_token": token,
            "default_model": "tiny",
            "locale": "zh-CN",
        },
    )
    assert registered.status_code == 201, registered.text
    assert registered.json()["locale"] == "zh-CN"
    denied = await client.get(f"/api/v1/sessions/{private_id}")
    assert denied.status_code == 403


@pytest.mark.asyncio
async def test_memory_off_blocks_writes(client, monkeypatch):
    from alingo.services.providers import provider_service

    async def fake_scan(provider):
        return []

    monkeypatch.setattr(provider_service, "scan", fake_scan)
    await client.post(
        "/api/v1/setup/bootstrap",
        json={
            "username": "admin",
            "display_name": "Admin",
            "password": "long-enough-password",
        },
    )
    await client.patch("/api/v1/auth/me", json={"memory_mode": "off"})
    response = await client.post(
        "/api/v1/memories",
        json={"content": "I prefer concise answers", "category": "preference"},
    )
    assert response.status_code == 409
