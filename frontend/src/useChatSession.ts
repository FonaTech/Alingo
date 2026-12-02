import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { RealtimeAudio } from "./audio";
import type { ConnectionState } from "./audio";
import type { Conversation, Message, RealtimeEvent, RoomCapture } from "./types";

export function messageTimestamp(value: string): number {
  return Date.parse(/[Zz]$|[+-]\d\d:\d\d$/.test(value) ? value : `${value}Z`);
}

function byTime(a: Message, b: Message): number {
  return messageTimestamp(a.created_at) - messageTimestamp(b.created_at);
}

function pendingMessage(
  conversationId: string,
  id: string,
  role: Message["role"],
  content: string,
  event?: RealtimeEvent,
): Message {
  return {
    id,
    conversation_id: conversationId,
    author_user_id: null,
    role,
    content,
    transcript_raw: event?.raw_text ?? null,
    detected_language: event?.language ?? null,
    speaker_label: event?.speaker_label,
    speaker_id: event?.speaker_id,
    capture_mode: event?.capture_mode,
    capture_source: event?.capture_source,
    overlap_separated: event?.overlap_separated,
    status: role === "assistant" ? "streaming" : "completed",
    provider_label: event?.provider ?? null,
    model_name: event?.model ?? null,
    generation_id: event?.generation_id ?? null,
    latency_ms: null,
    created_at: event?.created_at ?? new Date().toISOString(),
    transient: true,
    recognition_confidence: event?.confidence,
  };
}

export function useChatSession(conversation: Conversation, muted: boolean) {
  const { id, kind, language, room_mode: roomMode, voice_profile_id: voiceProfileId } = conversation;
  const [messages, setMessages] = useState<Message[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [historyError, setHistoryError] = useState("");
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const [retry, setRetry] = useState(0);
  const [agentState, setAgentState] = useState("listening");
  const [recording, setRecording] = useState(false);
  const [speechActive, setSpeechActive] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [micBusy, setMicBusy] = useState(false);
  const [partial, setPartial] = useState("");
  const [note, setNote] = useState("");
  const [fallback, setFallback] = useState(false);
  const [error, setError] = useState("");
  const [citations, setCitations] = useState<RealtimeEvent["citations"]>([]);
  const realtime = useRef<RealtimeAudio | null>(null);
  const playbackMuted = useRef(muted);
  const historyRequest = useRef<AbortController | null>(null);
  const nextTypedId = useRef(0);

  const refreshHistory = useCallback(async () => {
    historyRequest.current?.abort();
    const request = new AbortController();
    historyRequest.current = request;
    setHistoryError("");
    try {
      const saved = await api<Message[]>(`/sessions/${id}/messages`, { signal: request.signal });
      if (request.signal.aborted) return;
      const savedIds = new Set(saved.map((message) => message.id));
      const savedTurns = new Set(
        saved.filter((message) => message.generation_id)
          .map((message) => `${message.role}:${message.generation_id}`),
      );
      setMessages((current) => {
        const liveById = new Map(current.map((message) => [message.id, message]));
        const savedMessages = saved.map((message) => {
          const live = liveById.get(message.id);
          if (message.status === "streaming" && live?.transient) return live;
          if (live && !live.transient && live.content === message.content
              && live.status === message.status && live.latency_ms === message.latency_ms) {
            return live;
          }
          return message;
        });
        const pending = current.filter((message) => message.transient
          && !savedIds.has(message.id)
          && !savedTurns.has(`${message.role}:${message.generation_id}`));
        return kind === "room" ? [...savedMessages, ...pending].sort(byTime) : [...savedMessages, ...pending];
      });
    } catch (reason) {
      if (!request.signal.aborted) {
        setHistoryError(reason instanceof Error ? reason.message : "历史消息加载失败");
      }
    } finally {
      if (!request.signal.aborted) setLoadingHistory(false);
    }
  }, [id, kind]);

  useEffect(() => {
    void refreshHistory();
    return () => historyRequest.current?.abort();
  }, [refreshHistory]);

  useEffect(() => {
    playbackMuted.current = muted;
    realtime.current?.setPlaybackMuted(muted);
  }, [muted]);

  useEffect(() => {
    let active = true;
    let frame: number | null = null;
    const deltas = new Map<string, string>();

    function flushDeltas() {
      frame = null;
      if (!deltas.size) return;
      const queued = new Map(deltas);
      deltas.clear();
      setMessages((current) => current.map((message) => (
        queued.has(message.id) ? { ...message, content: message.content + queued.get(message.id) } : message
      )));
    }

    function finishReply(event: RealtimeEvent, status: Message["status"]) {
      if (frame !== null) window.cancelAnimationFrame(frame);
      flushDeltas();
      setMessages((current) => current.map((message) => (
        message.role === "assistant"
        && (event.message_id ? message.id === event.message_id : message.status === "streaming")
          ? {
              ...message,
              status,
              content: event.text ?? message.content,
              latency_ms: event.latency_ms ?? message.latency_ms,
            }
          : message
      )));
      void refreshHistory();
    }

    function onEvent(event: RealtimeEvent) {
      if (!active) return;
      if (event.state) setAgentState(event.state);
      switch (event.type) {
        case "input.speech_started":
          setSpeechActive(true);
          setNote("");
          break;
        case "input.committed":
        case "input.stopped":
          setSpeechActive(false);
          setPartial("");
          break;
        case "session.ready":
          if (kind === "room") void refreshHistory();
          setError("");
          break;
        case "input.ready":
          setError("");
          break;
        case "asr.partial":
          setPartial(event.text || "");
          setNote("");
          break;
        case "asr.pending":
          setPartial(event.text || "");
          setNote(event.message || "等待续说");
          break;
        case "asr.ignored":
          setPartial("");
          setNote(event.message || "已识别为无需回应的语音");
          break;
        case "memory.updated":
          setNote(event.message || "长期记忆已更新");
          break;
        case "asr.final":
          setPartial("");
          setNote("");
          if (event.text) {
            const message = pendingMessage(id, event.message_id || `speech-${event.generation_id}`, "user", event.text, event);
            setMessages((current) => {
              const next = [...current.filter((item) => item.id !== message.id), message];
              return kind === "room" ? next.sort(byTime) : next;
            });
          }
          break;
        case "room.message":
          if (event.entry?.conversation_id === id) {
            const incoming = { ...event.entry, transient: true };
            setMessages((current) => [
              ...current.filter((item) => item.id !== incoming.id), incoming,
            ].sort(byTime));
          }
          break;
        case "response.started": {
          setCitations(event.citations || []);
          setFallback(false);
          if (!event.message_id) break;
          const message = pendingMessage(id, event.message_id, "assistant", "", event);
          setMessages((current) => {
            const hasUser = current.some((item) => item.role === "user" && item.generation_id === event.generation_id);
            const typed = hasUser ? -1 : current.findIndex((item) => item.transient && item.id.startsWith("typed-") && !item.generation_id);
            const linked = typed < 0 ? current : current.map((item, index) => (
              index === typed ? { ...item, generation_id: event.generation_id ?? null } : item
            ));
            return linked.some((item) => item.id === message.id) ? linked : [...linked, message];
          });
          break;
        }
        case "response.text.delta":
          if (event.delta && event.message_id) {
            deltas.set(event.message_id, (deltas.get(event.message_id) || "") + event.delta);
            if (frame === null) frame = window.requestAnimationFrame(flushDeltas);
          }
          break;
        case "response.audio.fallback":
          setFallback(true);
          break;
        case "response.audio.unavailable":
          setNote("部分朗读失败，文字回复仍可查看");
          break;
        case "response.completed":
          finishReply(event, "completed");
          break;
        case "response.cancelled":
          setAgentState("listening");
          finishReply(event, "interrupted");
          break;
        case "playback.error":
          setError("浏览器无法播放回复音频");
          break;
        case "error":
          setError(event.message || "实时处理失败");
          setAgentState("listening");
          finishReply(event, "error");
          break;
      }
    }

    const client = new RealtimeAudio(onEvent, (state) => {
      if (!active) return;
      setConnection(state);
      if (state === "open") setError("");
      if (state === "closed" || state === "error") {
        setRecording(false);
        setSpeechActive(false);
        setAgentState("listening");
      }
      if (state === "error") client.disconnect();
    }, (value) => { if (active) setPlaying(value); });
    realtime.current = client;
    setRecording(false);
    setSpeechActive(false);
    setMicBusy(false);
    setPlaying(false);
    setPartial("");
    setAgentState("listening");
    client.setPlaybackMuted(playbackMuted.current);
    client.connect(id);
    return () => {
      active = false;
      realtime.current = null;
      if (frame !== null) window.cancelAnimationFrame(frame);
      void client.dispose();
    };
  }, [id, kind, language, roomMode, voiceProfileId, retry, refreshHistory]);

  function send(text: string): boolean {
    if (!realtime.current?.sendText(text)) return false;
    setNote("");
    setFallback(false);
    setError("");
    setAgentState("thinking");
    const message = pendingMessage(id, `typed-${nextTypedId.current++}`, "user", text);
    setMessages((current) => [...current, message]);
    return true;
  }

  async function toggleRecording(capture?: RoomCapture) {
    const client = realtime.current;
    if (micBusy || !client) return;
    setMicBusy(true);
    setError("");
    try {
      if (recording) {
        await client.stopRecording();
        if (client === realtime.current) {
          setRecording(false);
          setSpeechActive(false);
        }
      } else {
        setPartial("");
        setNote("");
        await client.startRecording(capture);
        if (client === realtime.current) setRecording(true);
      }
    } catch (reason) {
      if (client !== realtime.current) return;
      setRecording(false);
      setError(reason instanceof DOMException && reason.name === "NotAllowedError"
        ? "请在浏览器地址栏允许访问麦克风"
        : reason instanceof Error ? reason.message : "无法启动麦克风");
    } finally {
      if (client === realtime.current) setMicBusy(false);
    }
  }

  function stopReply() {
    realtime.current?.cancel();
    setAgentState("listening");
    setMessages((current) => current.map((message) => (
      message.status === "streaming" ? { ...message, status: "interrupted" } : message
    )));
  }

  return {
    messages, loadingHistory, historyError, refreshHistory, connection,
    reconnect: () => setRetry((value) => value + 1), agentState, recording,
    speechActive, playing, micBusy, partial, note, fallback, error, citations,
    clearError: () => setError(""), send, toggleRecording, stopReply,
  };
}
