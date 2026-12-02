import {
  ArrowDown, AudioLines, Bot, Check, CircleStop, Copy, FileText, Globe2,
  LoaderCircle, Mic, MicOff, RefreshCw, Send, Settings2, ShieldCheck,
  UserPlus, Volume2, VolumeX, X,
} from "lucide-react";
import { memo, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { speakerLabel, useI18n } from "./i18n";
import { api } from "./api";
import type { Conversation, Message, Provider, RealtimeEvent, RoomCapture, User, VoiceProfile } from "./types";
import { ConversationLanguageSelect, Field, IconButton, Notice } from "./ui";
import { messageTimestamp, useChatSession } from "./useChatSession";

const clockFormats = {
  en: new Intl.DateTimeFormat("en", { hour: "2-digit", minute: "2-digit" }),
  "zh-CN": new Intl.DateTimeFormat("zh-CN", { hour: "2-digit", minute: "2-digit" }),
};
const markdownPlugins = [remarkGfm];

const MessageRow = memo(function MessageRow({
  message, agentName, userName,
}: {
  message: Message;
  agentName: string;
  userName: string;
}) {
  const { t, locale } = useI18n();
  const [copyState, setCopyState] = useState<"idle" | "copied" | "error">("idle");
  const copyTimer = useRef<number | null>(null);
  const assistant = message.role === "assistant";
  const label = assistant ? agentName : message.role === "system" ? t("系统") : speakerLabel(t, message.speaker_label || userName);
  const time = new Date(messageTimestamp(message.created_at));

  useEffect(() => () => {
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
  }, []);

  async function copy() {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopyState("copied");
    } catch {
      setCopyState("error");
    }
    if (copyTimer.current !== null) window.clearTimeout(copyTimer.current);
    copyTimer.current = window.setTimeout(() => setCopyState("idle"), 1800);
  }

  return (
    <article className={`message-row ${message.role}`} aria-label={label}>
      <div className="message-avatar" aria-hidden="true">{assistant ? <Bot size={18} /> : label.slice(0, 1).toUpperCase()}</div>
      <div className="message-content">
        <header className="message-meta">
          <strong>{label}</strong>
          {message.audio_start_ms != null ? (
            <small title={t("录音内时间")}>{new Date(message.audio_start_ms).toISOString().slice(11, 19)}</small>
          ) : Number.isFinite(time.getTime()) && <time dateTime={time.toISOString()}>{clockFormats[locale].format(time)}</time>}
          {message.capture_mode && (
            <small className="message-model" title={message.capture_source || undefined}>
              {message.capture_source || (message.capture_mode === "shared" ? t("共享麦克风") : t("个人设备"))}
            </small>
          )}
          {message.overlap_separated && <small>{t("重叠分离")}</small>}
          {assistant && message.model_name && <span className="message-model" title={message.model_name}>{message.model_name}</span>}
          {message.content && (
            <IconButton title={copyState === "copied" ? t("已复制") : copyState === "error" ? t("复制失败") : t("复制消息")} onClick={copy}>
              {copyState === "copied" ? <Check size={14} /> : <Copy size={14} />}
            </IconButton>
          )}
        </header>
        {message.content ? (
          <div className={`message-text${assistant ? " markdown" : ""}`}>
            {assistant ? (
              <Markdown
                skipHtml
                disallowedElements={["img"]}
                remarkPlugins={markdownPlugins}
                components={{ a: ({ node: _node, ...props }) => <a {...props} target="_blank" rel="noreferrer" /> }}
              >
                {message.content}
              </Markdown>
            ) : message.content}
          </div>
        ) : message.status === "streaming" ? <span className="typing" aria-label={t("正在生成")}><i /><i /><i /></span> : null}
        {message.status === "interrupted" && <small className="message-state">{t("已停止")}</small>}
        {message.status === "error" && <small className="message-state error">{t("回复失败")}</small>}
      </div>
    </article>
  );
});

type RoomSpeaker = {
  id: string; label: string; display_name: string | null; role_name: string | null;
  identity_hint: string | null; sample_count: number;
};

type RoomEvidence = { message_id: string; speaker: string; role: string | null; text: string; capture_source?: string | null };

type MeetingImport = {
  id: string; filename: string; status: "queued" | "processing" | "completed" | "failed";
  duration_ms: number | null; processed_ms: number; segments: number; error: string | null;
};

function MeetingUploads({ roomId, onComplete }: { roomId: string; onComplete: () => void }) {
  const { t } = useI18n();
  const [jobs, setJobs] = useState<MeetingImport[]>([]);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const seen = useRef(new Set<string>());
  const path = `/rooms/${roomId}/imports`;
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    async function poll() {
      try {
        const next = await api<MeetingImport[]>(path);
        if (cancelled) return;
        if (next.some((job) => job.status === "completed" && !seen.current.has(job.id))) {
          next.filter((job) => job.status === "completed").forEach((job) => seen.current.add(job.id));
          onComplete();
        }
        setJobs(next);
      } catch (reason) {
        if (!cancelled) setError(reason instanceof Error ? reason.message : t("读取转写进度失败"));
      }
      if (!cancelled) timer = window.setTimeout(poll, 2400);
    }
    void poll();
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [path, onComplete]);

  async function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const body = new FormData(form);
    const media = body.get("media");
    if (!(media instanceof File) || media.size === 0) return;
    setUploading(true);
    setError("");
    try {
      const job = await api<MeetingImport>(path, { method: "POST", body });
      setJobs((previous) => [job, ...previous.filter((item) => item.id !== job.id)]);
      form.reset();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("上传失败"));
    } finally {
      setUploading(false);
    }
  }

  return (
    <section className="meeting-records form-stack" aria-label={t("导入会议录音")}>
      <h3>{t("导入会议录音或视频")}</h3>
      <form className="form-stack" onSubmit={(event) => void upload(event)}>
        <Field label={t("音频或带音轨的视频")}>
          <input name="media" type="file" accept="audio/*,video/*,.avi,.mkv,.opus" required />
        </Field>
        <button className="secondary-button" type="submit" disabled={uploading}>
          {uploading ? t("正在上传…") : t("上传并转写")}
        </button>
      </form>
      <small>{t("支持常见音频和带音轨的视频，单个文件最长两小时。")}</small>
      {error && <Notice kind="error">{error}</Notice>}
      {jobs.map((job) => (
        <article className="meeting-evidence form-stack" key={job.id}>
          <strong>{job.filename}</strong>
          {job.status === "queued" && <small>{t("等待处理")}</small>}
          {job.status === "processing" && <>
            <small>{job.duration_ms ? t("已转写 {percent}%", { percent: Math.min(100, Math.floor(job.processed_ms / job.duration_ms * 100)) }) : t("正在读取音轨")}</small>
            <progress aria-label={t("转写进度")} max={job.duration_ms || 1} value={job.duration_ms ? job.processed_ms : undefined} />
          </>}
          {job.status === "failed" && <small role="alert">{job.error || t("转写失败")}</small>}
          {job.status === "completed" && <>
            <small>{t("转写完成 · {count} 段", { count: job.segments })}</small>
            <a href={`/api/v1${path}/${job.id}/transcript`}>{t("下载完整转写")}</a>
          </>}
        </article>
      ))}
    </section>
  );
}

function MeetingRecords({
  conversation, editable, onChange,
}: { conversation: Conversation; editable: boolean; onChange: () => void }) {
  const { t } = useI18n();
  const [speakers, setSpeakers] = useState<RoomSpeaker[]>([]);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<RoomEvidence[] | null>(null);
  const [error, setError] = useState("");
  const path = `/rooms/${conversation.id}`;

  useEffect(() => {
    let active = true;
    void api<RoomSpeaker[]>(`${path}/speakers`).then((rows) => {
      if (active) setSpeakers(rows);
    }).catch((reason: Error) => { if (active) setError(reason.message); });
    return () => { active = false; };
  }, [path]);

  async function search(event: FormEvent) {
    event.preventDefault();
    setError("");
    try {
      setResults(await api<RoomEvidence[]>(`${path}/transcript?q=${encodeURIComponent(query.trim())}`));
      setSpeakers(await api<RoomSpeaker[]>(`${path}/speakers`));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("无法读取会议记录"));
    }
  }

  async function saveSpeaker(event: FormEvent<HTMLFormElement>, speaker: RoomSpeaker) {
    event.preventDefault();
    setError("");
    const form = new FormData(event.currentTarget);
    try {
      const saved = await api<RoomSpeaker>(`${path}/speakers/${speaker.id}`, {
        method: "PATCH", body: JSON.stringify({
          display_name: form.get("name"), role_name: form.get("role"),
        }),
      });
      setSpeakers((rows) => rows.map((item) => item.id === saved.id ? saved : item));
      onChange();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("无法保存发言者"));
    }
  }

  return (
    <section className="meeting-records form-stack" aria-label={t("会议记录")}>
      <h3>{t("会议记录")}</h3>
      <form className="form-stack" onSubmit={search}>
        <Field label={t("检索发言")}><input value={query} maxLength={300} onChange={(event) => setQuery(event.target.value)} placeholder={t("人名、角色或关键词")} /></Field>
        <button className="secondary-button" type="submit">{query.trim() ? t("搜索") : t("查看最新记录")}</button>
      </form>
      {error && <Notice kind="error">{error}</Notice>}
      {results?.length === 0 && <p className="muted">{t("暂无匹配的发言")}</p>}
      {results?.map((item) => (
        <article className="meeting-evidence" key={item.message_id}>
          <strong>{speakerLabel(t, item.speaker)}{item.role && ` · ${item.role}`}</strong>
          {item.capture_source && <small>{item.capture_source}</small>}
          <p>{item.text}</p>
        </article>
      ))}
      {speakers.length > 0 && <h3>{t("发言者")}</h3>}
      {speakers.map((speaker) => (
        <form className="form-stack meeting-evidence" key={speaker.id} onSubmit={(event) => void saveSpeaker(event, speaker)}>
          <strong>{speaker.label}{!editable && speaker.display_name ? ` · ${speaker.display_name}` : ""}</strong>
          {speaker.identity_hint && <small>{t("转写中的自我介绍 ·")} {speaker.identity_hint}</small>}
          {editable && <>
            <Field label={t("姓名")}><input name="name" maxLength={120} defaultValue={speaker.display_name || ""} /></Field>
            <Field label={t("角色")}><input name="role" maxLength={120} defaultValue={speaker.role_name || ""} /></Field>
            <button className="secondary-button" type="submit">{t("保存发言者")}</button>
          </>}
          {!editable && speaker.role_name && <small>{speaker.role_name}</small>}
        </form>
      ))}
    </section>
  );
}

function ConversationSettings({
  conversation, provider, voices, citations, onClose, onSave, userId, onSpeakerChanged,
}: {
  conversation: Conversation;
  provider?: Provider;
  voices: VoiceProfile[];
  citations: RealtimeEvent["citations"];
  onClose: () => void;
  onSave: (value: Conversation) => void;
  userId: string;
  onSpeakerChanged: () => void;
}) {
  const { t } = useI18n();
  const [title, setTitle] = useState(conversation.title);
  const [agentName, setAgentName] = useState(conversation.agent_name);
  const [prompt, setPrompt] = useState(conversation.agent_prompt);
  const [language, setLanguage] = useState(conversation.language);
  const [voiceId, setVoiceId] = useState(conversation.voice_profile_id || "");
  const [roomMode, setRoomMode] = useState(conversation.room_mode);
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<{ error?: boolean; text: string } | null>(null);
  const [member, setMember] = useState("");
  const [addingMember, setAddingMember] = useState(false);
  const settings = {
    title: title.trim(), agent_name: agentName.trim(), agent_prompt: prompt,
    language, voice_profile_id: voiceId || null,
    ...(conversation.kind === "room" && conversation.owner_user_id === userId && roomMode
      ? { room_mode: roomMode }
      : {}),
  };
  const changes = Object.fromEntries(Object.entries(settings).filter(
    ([key, value]) => conversation[key as keyof typeof settings] !== value,
  ));
  const titleInput = useRef<HTMLInputElement>(null);

  useEffect(() => titleInput.current?.focus({ preventScroll: true }), []);

  async function save(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setFeedback(null);
    try {
      const saved = await api<Conversation>(`/sessions/${conversation.id}`, {
        method: "PATCH",
        body: JSON.stringify(changes),
      });
      onSave(saved);
      setFeedback({ text: t("会话设置已保存") });
    } catch (reason) {
      setFeedback({ error: true, text: reason instanceof Error ? reason.message : t("保存失败") });
    } finally {
      setSaving(false);
    }
  }

  async function invite(event: FormEvent) {
    event.preventDefault();
    if (!member.trim()) return;
    setAddingMember(true);
    setFeedback(null);
    const body = new FormData();
    body.set("username", member.trim());
    body.set("role", "member");
    try {
      await api(`/rooms/${conversation.id}/members`, { method: "POST", body });
      setFeedback({ text: t("成员已添加") });
      setMember("");
    } catch (reason) {
      setFeedback({ error: true, text: reason instanceof Error ? reason.message : t("无法添加成员") });
    } finally {
      setAddingMember(false);
    }
  }

  return (
    <aside className="context-drawer" id="conversation-settings" aria-labelledby="conversation-settings-title">
      <header>
        <h2 id="conversation-settings-title">{t("会话设置")}</h2>
        <IconButton title={t("关闭会话设置")} onClick={onClose}><X size={18} /></IconButton>
      </header>
      <dl className="session-details">
        <div><dt>{t("对话模型")}</dt><dd>{conversation.model_name || t("账户默认")}</dd></div>
        <div><dt>{t("模型来源")}</dt><dd>{provider?.label || (conversation.external_disclosure ? t("外部服务") : t("本机"))}</dd></div>
        <div><dt>{t("音频留存")}</dt><dd>{conversation.retain_audio ? t("加密留存") : t("不留存")}</dd></div>
        {conversation.kind === "room" && <div><dt>{t("收音")}</dt><dd>{conversation.room_mode === "hybrid" ? t("混合收音 · 各设备自行选择") : conversation.room_mode === "single_mic" ? t("共用麦克风 · 按声纹") : t("各自设备 · 按账号")}</dd></div>}
      </dl>
      {feedback && <div role={feedback.error ? "alert" : "status"}><Notice kind={feedback.error ? "error" : "info"}>{t(feedback.text)}</Notice></div>}
      <form className="form-stack" onSubmit={save}>
        <Field label={t("会话名称")}><input ref={titleInput} value={title} onChange={(event) => setTitle(event.target.value)} maxLength={200} required /></Field>
        <Field label={t("助手名称")}><input value={agentName} onChange={(event) => setAgentName(event.target.value)} maxLength={120} required /></Field>
        {conversation.kind === "room" && conversation.owner_user_id === userId && <Field label={t("收音方式")}>
          <select value={roomMode ?? "hybrid"} onChange={(event) => setRoomMode(event.target.value as typeof roomMode)}>
            <option value="hybrid">{t("混合收音 · 各设备自行选择")}</option>
            <option value="single_mic">{t("共用麦克风 · 按声纹分人")}</option>
            <option value="multi_device">{t("成员各自设备 · 按登录账号")}</option>
          </select>
        </Field>}
        <Field label={t("对话语言")}>
          <ConversationLanguageSelect value={language} onChange={setLanguage} />
        </Field>
        <Field label={t("语音音色")}>
          <select value={voiceId} onChange={(event) => setVoiceId(event.target.value)}>
            <option value="">{t("使用账户默认朗读模型")}</option>
            {voices.map((voice) => <option value={voice.id} key={voice.id}>{voice.name}</option>)}
          </select>
        </Field>
        <Field label={t("角色与风格")}><textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={4} maxLength={8000} /></Field>
        <button className="primary-button" disabled={saving || !settings.title || !settings.agent_name || !Object.keys(changes).length}>
          {saving ? <LoaderCircle className="spin" size={17} /> : <Check size={17} />}{t("保存设置")}
        </button>
      </form>
      {conversation.kind === "room" && (
        <form className="member-form form-stack" onSubmit={invite}>
          <Field label={t("添加房间成员")}><input value={member} onChange={(event) => setMember(event.target.value)} placeholder={t("输入成员账号")} /></Field>
          <button className="secondary-button" disabled={addingMember || !member.trim()}><UserPlus size={16} />{t("添加成员")}</button>
        </form>
      )}
      {conversation.kind === "room" && <>
        <MeetingUploads roomId={conversation.id} onComplete={onSpeakerChanged} />
        <MeetingRecords conversation={conversation} editable={conversation.owner_user_id === userId} onChange={onSpeakerChanged} />
      </>}
      {!!citations?.length && (
        <section className="citation-list">
          <h3>{t("本轮引用")}</h3>
          {citations.map((item) => (
            <div key={`${item.index}-${item.filename}`}>
              <FileText size={16} />
              <span><strong>[{item.index}] {item.filename}</strong><small>{item.library} · {item.locator}</small></span>
            </div>
          ))}
        </section>
      )}
    </aside>
  );
}

export function ChatView({
  user, conversation, providers, voices, muted, onMuteChange, onConversationUpdate,
}: {
  user: User;
  conversation: Conversation;
  providers: Provider[];
  voices: VoiceProfile[];
  muted: boolean;
  onMuteChange: (muted: boolean) => void;
  onConversationUpdate: (conversation: Conversation) => void;
}) {
  const { t } = useI18n();
  const chat = useChatSession(conversation, muted);
  const [input, setInput] = useState("");
  const captureKey = `alingo.room-capture.${user.id}.${conversation.id}`;
  const [capture, setCapture] = useState<RoomCapture>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(captureKey) || "null");
      if (saved?.capture_mode === "personal" || saved?.capture_mode === "shared") {
        return {
          capture_mode: saved.capture_mode,
          capture_source: typeof saved.capture_source === "string" ? saved.capture_source.slice(0, 120) : "",
        };
      }
    } catch {
      // The selection can still be used within this session.
    }
    return { capture_mode: "personal" };
  });
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [following, setFollowing] = useState(true);
  const followOutput = useRef(true);
  const viewport = useRef<HTMLDivElement>(null);
  const transcript = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const settingsToggle = useRef<HTMLButtonElement>(null);
  const provider = providers.find((item) => item.id === conversation.provider_id);
  const connected = chat.connection === "open";
  const replyActive = chat.playing || ["thinking", "queued", "transcribing", "speaking"].includes(chat.agentState);
  const phase = !connected ? chat.connection === "connecting" ? t("连接中") : t("连接已断开")
    : chat.speechActive ? t("正在接收语音")
    : chat.playing ? t("正在播报")
    : chat.agentState === "transcribing" ? t("正在转写")
    : replyActive ? t("正在回复")
    : chat.recording ? t("正在聆听")
    : t("已连接");

  useEffect(() => {
    if (conversation.room_mode !== "hybrid") return;
    try { localStorage.setItem(captureKey, JSON.stringify(capture)); }
    catch { /* Browser storage is optional. */ }
  }, [captureKey, capture, conversation.room_mode]);

  function scrollToLatest() {
    followOutput.current = true;
    setFollowing(true);
    if (viewport.current) viewport.current.scrollTop = viewport.current.scrollHeight;
  }

  function observeScroll() {
    const node = viewport.current;
    if (!node) return;
    const nearBottom = node.scrollHeight - node.scrollTop - node.clientHeight <= 72;
    followOutput.current = nearBottom;
    setFollowing(nearBottom);
  }

  useLayoutEffect(() => {
    if (followOutput.current && viewport.current) {
      viewport.current.scrollTop = viewport.current.scrollHeight;
    }
  }, [chat.messages]);

  useEffect(() => {
    const area = viewport.current;
    const content = transcript.current;
    if (!area || !content) return;
    const observer = new ResizeObserver(() => {
      if (followOutput.current) area.scrollTop = area.scrollHeight;
      else observeScroll();
    });
    observer.observe(area);
    observer.observe(content);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    const field = inputRef.current;
    if (!field) return;
    field.style.height = "auto";
    field.style.height = `${field.scrollHeight}px`;
  }, [input]);

  function send(event: FormEvent) {
    event.preventDefault();
    const value = input.trim();
    if (!value || !connected || !chat.send(value)) return;
    setInput("");
    scrollToLatest();
  }

  function closeSettings() {
    setSettingsOpen(false);
    settingsToggle.current?.focus({ preventScroll: true });
  }

  useEffect(() => {
    if (!settingsOpen) return;
    function onEscape(event: KeyboardEvent) {
      if (event.key === "Escape" && !event.isComposing) closeSettings();
    }
    window.addEventListener("keydown", onEscape);
    return () => window.removeEventListener("keydown", onEscape);
  }, [settingsOpen]);

  return (
    <section className="chat-view">
      <header className="chat-header">
        <div className="chat-title">
          <span className="presence-ring"><AudioLines size={20} /></span>
          <div>
            <h1 title={conversation.title}>{conversation.title}</h1>
            <p>{conversation.kind === "room" ? t("共享房间") : t("私聊")} <span>·</span> {conversation.agent_name}</p>
          </div>
        </div>
        <div className="chat-actions">
          <span className={`privacy-badge${conversation.external_disclosure ? " external" : ""}`} title={conversation.external_disclosure ? t("外部模型") : t("本机模型")}>
            {conversation.external_disclosure ? <Globe2 size={15} /> : <ShieldCheck size={15} />}
            <span>{conversation.external_disclosure ? t("外部模型") : t("本机模型")}</span>
          </span>
          <button
            ref={settingsToggle}
            className="toolbar-button conversation-settings-button"
            type="button"
            aria-label={t("会话设置")}
            aria-expanded={settingsOpen}
            aria-controls="conversation-settings"
            onClick={() => settingsOpen ? closeSettings() : setSettingsOpen(true)}
          >
            <Settings2 size={17} /><span>{t("会话设置")}</span>
          </button>
        </div>
      </header>

      {conversation.external_disclosure && (
        <div className="external-strip"><Globe2 size={15} /><span>{t("文字和检索引用会交由外部模型处理")}{provider ? ` · ${provider.label}` : ""}</span></div>
      )}

      <div className="chat-body">
        <div className="transcript-pane">
          <div className="message-scroll" ref={viewport} onScroll={observeScroll} tabIndex={0} role="region" aria-label={t("对话消息")}>
            <div className="transcript" ref={transcript}>
              {chat.historyError && (
                <div className="history-feedback">
                  <span>{t(chat.historyError)}</span>
                  <button type="button" className="toolbar-button" onClick={chat.refreshHistory}><RefreshCw size={15} />{t("重新加载")}</button>
                </div>
              )}
              {chat.messages.map((message) => <MessageRow key={message.id} message={message} agentName={conversation.agent_name} userName={user.display_name} />)}
              {!chat.messages.length && !chat.historyError && (
                <div className="conversation-empty">
                  {chat.loadingHistory ? <LoaderCircle size={21} className="spin" aria-label={t("加载对话")} /> : (
                    <>
                      <span className="empty-pulse"><AudioLines size={30} /></span>
                      <h2>{t("和 {name} 聊聊", { name: conversation.agent_name })}</h2>
                      <p>{t("输入消息，或开启语音对话。")}</p>
                    </>
                  )}
                </div>
              )}
            </div>
          </div>
          {!following && (
            <button className="jump-latest" type="button" onClick={scrollToLatest}><ArrowDown size={16} />{t("回到最新")}</button>
          )}
        </div>
        {settingsOpen && (
          <>
            <button className="context-scrim" tabIndex={-1} type="button" aria-label={t("关闭会话设置")} onClick={closeSettings} />
            <ConversationSettings conversation={conversation} provider={provider} voices={voices} citations={chat.citations} onClose={closeSettings} onSave={onConversationUpdate} userId={user.id} onSpeakerChanged={chat.refreshHistory} />
          </>
        )}
      </div>

      <footer className="composer-shell">
        <div className="composer-inner">
          {conversation.room_mode === "hybrid" && (
            <div className="room-capture">
              <label>
                <span>{t("本设备收音")}</span>
                <select value={capture.capture_mode} disabled={chat.recording || chat.micBusy} onChange={(event) => setCapture({ ...capture, capture_mode: event.target.value as RoomCapture["capture_mode"] })}>
                  <option value="personal">{t("个人设备 · 按账号")}</option>
                  <option value="shared">{t("共享麦克风 · 按声纹分人")}</option>
                </select>
              </label>
              <label>
                <span>{t("收音地点")}</span>
                <input value={capture.capture_source || ""} maxLength={120} placeholder={t("如 上海会议室")} disabled={chat.recording || chat.micBusy} onChange={(event) => setCapture({ ...capture, capture_source: event.target.value })} />
              </label>
            </div>
          )}
          {(chat.error || chat.partial || chat.note || (chat.fallback && !muted)) && (
            <div className={`composer-notice${chat.error ? " error" : ""}`} role={chat.error ? "alert" : "status"}>
              <AudioLines size={16} />
              <span>{chat.error ? t(chat.error) : chat.partial || t(chat.note || "正在使用系统朗读")}</span>
              {chat.error && <IconButton title={t("关闭提示")} onClick={chat.clearError}><X size={15} /></IconButton>}
            </div>
          )}
          <form className="composer" onSubmit={send}>
            <textarea
              ref={inputRef}
              rows={1}
              aria-label={t("输入消息")}
              placeholder={t("输入消息…")}
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <div className="composer-actions">
              <div className="voice-tools">
                <button className={`toolbar-button voice-toggle${chat.recording ? " recording" : ""}`} type="button" aria-pressed={chat.recording} disabled={!connected || chat.micBusy} onClick={() => void chat.toggleRecording(conversation.room_mode === "hybrid" ? capture : undefined)}>
                  {chat.micBusy ? <LoaderCircle className="spin" size={17} /> : chat.recording ? <MicOff size={17} /> : <Mic size={17} />}
                  <span>{chat.recording ? t("结束语音") : t("开始语音")}</span>
                </button>
                <button className={`toolbar-button playback-toggle${muted ? " muted" : ""}`} type="button" aria-pressed={muted} title={muted ? t("恢复播报") : t("静音播报")} aria-label={muted ? t("恢复播报") : t("静音播报")} onClick={() => onMuteChange(!muted)}>
                  {muted ? <VolumeX size={17} /> : <Volume2 size={17} />}<span>{muted ? t("已静音") : t("播报")}</span>
                </button>
              </div>
              <div className="send-tools">
                <button className="toolbar-button stop-reply" type="button" aria-label={t("停止回复")} title={t("停止回复")} disabled={!replyActive} onClick={chat.stopReply}><CircleStop size={17} /><span>{t("停止回复")}</span></button>
                <button className="send-button" type="submit" disabled={!connected || !input.trim()}><Send size={16} />{t("发送")}</button>
              </div>
            </div>
          </form>
          <div className="composer-status">
            <div className="connection-status" role="status">
              <span className={`status-indicator ${chat.speechActive || chat.recording ? "mic-live" : connected ? "ready" : ""}`} />
              <span>{phase}</span>
              {!connected && chat.connection !== "connecting" && (
                <button className="reconnect-button" type="button" onClick={chat.reconnect}><RefreshCw size={13} />{t("重新连接")}</button>
              )}
            </div>
            <span className="keyboard-hint"><kbd>Enter</kbd> {t("发送")} <span>·</span> <kbd>Shift</kbd> + <kbd>Enter</kbd> {t("换行")}</span>
          </div>
        </div>
      </footer>
    </section>
  );
}
