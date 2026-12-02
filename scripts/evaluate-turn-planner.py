#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
from alingo.config import get_settings
from alingo.realtime import (
    TURN_PLANNER_FEW_SHOTS,
    TURN_PLANNER_SYSTEM_PROMPT,
    UTTERANCE_COMPLETENESS_FEW_SHOTS,
    UTTERANCE_COMPLETENESS_PROMPT,
    RealtimeManager,
)
from alingo.services.providers import sanitize_model_text

SCENARIOS = (
    {
        "name": "private_direct",
        "kind": "private",
        "text": "现在几点了？",
        "history": [],
        "timeout": False,
        "actions": {"respond"},
        "complete": True,
    },
    {
        "name": "room_addressed",
        "kind": "room",
        "text": "Alingo，你觉得这个方案怎么样？",
        "history": [],
        "timeout": False,
        "actions": {"respond"},
        "complete": True,
    },
    {
        "name": "room_side_conversation",
        "kind": "room",
        "text": "小王，你把文件发给我。",
        "history": [],
        "timeout": False,
        "actions": {"ignore"},
        "complete": True,
    },
    {
        "name": "unfinished_private",
        "kind": "private",
        "text": "我想问一下，关于那个",
        "history": [],
        "timeout": False,
        "actions": {"wait"},
        "complete": False,
    },
    {
        "name": "room_follow_up",
        "kind": "room",
        "text": "具体应该怎么做？",
        "history": [
            {"role": "assistant", "content": "你们想先讨论成本还是进度？"},
            {"role": "user", "content": "先说进度。"},
        ],
        "timeout": False,
        "actions": {"respond"},
        "complete": True,
    },
    {
        "name": "continuation_timeout",
        "kind": "private",
        "text": "我想问一下，关于那个",
        "history": [],
        "timeout": True,
        "actions": {"respond", "ignore"},
        "complete": False,
    },
)


async def evaluate(model: str | None) -> dict:
    settings = get_settings()
    async with httpx.AsyncClient(base_url=settings.ollama_url, timeout=120) as client:
        tags = (await client.get("/api/tags")).json().get("models", [])
        available = [str(item.get("name") or item.get("model")) for item in tags]
        selected = model or settings.turn_planner_model
        if selected not in available:
            selected = available[0] if available else ""
        if not selected:
            raise RuntimeError("No scanned Ollama model is available")

        results = []
        failures = []
        now = datetime.now(ZoneInfo(settings.local_timezone))
        for scenario in SCENARIOS:
            text = str(scenario["text"])
            user_payload = {
                "session_kind": scenario["kind"],
                "known_agent_name": "Alingo",
                "algorithm_choice": text,
                "streaming_partial": text,
                "retained_utterance": "",
                "candidates": [{"backend": "evaluation", "weight": 1.0, "text": text}],
                "recent_conversation": scenario["history"],
                "runtime_context": {
                    "captured_at": now.isoformat(timespec="seconds"),
                    "timezone": settings.local_timezone,
                    "session": {"kind": scenario["kind"], "agent_name": "Alingo"},
                },
                "continuation_timeout": scenario["timeout"],
            }
            response = await client.post(
                "/api/chat",
                json={
                    "model": selected,
                    "messages": [
                        {"role": "system", "content": TURN_PLANNER_SYSTEM_PROMPT},
                        *TURN_PLANNER_FEW_SHOTS,
                        {
                            "role": "user",
                            "content": json.dumps(user_payload, ensure_ascii=False),
                        },
                    ],
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_predict": 360, "num_ctx": 8192},
                },
            )
            response.raise_for_status()
            content = sanitize_model_text(
                str(response.json().get("message", {}).get("content", ""))
            )
            payload = json.loads(content)
            if str(payload.get("utterance_state", "")).casefold() == "incomplete":
                verification_response = await client.post(
                    "/api/chat",
                    json={
                        "model": selected,
                        "messages": [
                            {"role": "system", "content": UTTERANCE_COMPLETENESS_PROMPT},
                            *UTTERANCE_COMPLETENESS_FEW_SHOTS,
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "utterance": text,
                                        "recent_conversation": scenario["history"],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        ],
                        "stream": False,
                        "think": False,
                        "format": "json",
                        "options": {"temperature": 0.1, "num_predict": 100, "num_ctx": 8192},
                    },
                )
                verification_response.raise_for_status()
                verification = json.loads(
                    sanitize_model_text(
                        str(
                            verification_response.json()
                            .get("message", {})
                            .get("content", "")
                        )
                    )
                )
                if verification.get("utterance_complete") is True:
                    payload["utterance_state"] = "complete"
                    payload["intent_summary"] = verification.get("evidence", "")
                    if payload.get("addressee") in {"agent", "group"}:
                        payload["next_turn_owner"] = "agent"
            plan = RealtimeManager._parse_turn_plan(
                payload, continuation_timeout=bool(scenario["timeout"])
            )
            action = plan.action
            complete = plan.utterance_complete
            passed = action in scenario["actions"] and complete is scenario["complete"]
            result = {
                "name": scenario["name"],
                "action": action,
                "addressee": payload.get("addressee"),
                "addressed_to_agent": plan.addressed_to_agent,
                "next_turn_owner": payload.get("next_turn_owner"),
                "utterance_complete": complete,
                "confidence": payload.get("decision_confidence"),
                "transcript": payload.get("transcript"),
                "intent_summary": payload.get("intent_summary"),
                "passed": passed,
            }
            results.append(result)
            if not passed:
                failures.append(result)
        if failures:
            raise RuntimeError(
                json.dumps({"model": selected, "failures": failures}, ensure_ascii=False)
            )
        return {"model": selected, "passed": len(results), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Alingo's generic turn planner")
    parser.add_argument("--model")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.model)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
