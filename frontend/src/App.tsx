import {
  Archive,
  AudioLines,
  BookOpen,
  Check,
  Database,
  Download,
  FileText,
  Globe2,
  Headphones,
  KeyRound,
  LibraryBig,
  LoaderCircle,
  LogOut,
  Menu,
  MessageSquare,
  Mic2,
  PanelLeftClose,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  Server,
  Settings,
  Share2,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  UserPlus,
  Users,
  Volume2,
  X,
} from "lucide-react";
import {
  FormEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { localePreference, useI18n, type LocalePreference } from "./i18n";
import { api, ApiError, formatBytes } from "./api";
import { ChatView } from "./ChatView";
import { ConversationLanguageSelect, Field, IconButton, InterfaceLanguageSelect, Notice } from "./ui";
import type {
  Conversation,
  DocumentRecord,
  Library,
  MemoryItem,
  MemoryShare,
  MemoryMode,
  RoomMode,
  ModelCatalog,
  Provider,
  SetupStatus,
  User,
  VoiceProfile,
} from "./types";

type View = "chat" | "rooms" | "knowledge" | "memory" | "settings";

function lightweightModel(models: SetupStatus["ollama_models"], recommended?: string | null) {
  if (recommended && models.some((model) => model.id === recommended)) return recommended;
  return models
    .filter((model) => typeof model.size === "number" && model.size > 0)
    .slice()
    .sort((first, second) => (first.size || 0) - (second.size || 0))[0]?.id || models[0]?.id || "";
}

function SetupView({ status, onReady }: { status: SetupStatus; onReady: (user: User) => void }) {
  const { t, preference } = useI18n();
  const [username, setUsername] = useState("admin");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [model, setModel] = useState(lightweightModel(status.ollama_models, status.recommended_model));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const user = await api<User>("/setup/bootstrap", {
        method: "POST",
        body: JSON.stringify({
          username,
          display_name: displayName,
          password,
          default_model: model || null,
          locale: preference,
        }),
      });
      onReady(user);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("初始化失败"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth-shell">
      <section className="auth-panel setup-panel">
        <div className="brand-lockup large">
          <span className="brand-mark"><AudioLines size={24} /></span>
          <div><strong>Alingo</strong><span>{t("本地实时语音 Agent")}</span></div>
        </div>
        <div className="setup-status-row">
          <span className={status.ollama_available ? "status-dot online" : "status-dot"} />
          <span>Ollama {status.ollama_available ? t("已发现 {count} 个模型", { count: status.ollama_models.length }) : t("未连接")}</span>
        </div>
        <form onSubmit={submit} className="form-stack">
          <InterfaceLanguageSelect disabled={busy} />
          <div className="form-grid two">
            <Field label={t("管理员账号")}><input value={username} onChange={(e) => setUsername(e.target.value)} required /></Field>
            <Field label={t("显示名称")}><input value={displayName} onChange={(e) => setDisplayName(e.target.value)} required autoFocus /></Field>
          </div>
          <Field label={t("密码")} hint={t("至少 10 个字符")}><input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={10} /></Field>
          <Field label={t("默认对话模型")}>
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="">{t("稍后选择")}</option>
              {status.ollama_models.map((item) => (
                <option key={item.id} value={item.id}>{item.id} {item.parameter_size ? `· ${item.parameter_size}` : ""}</option>
              ))}
            </select>
          </Field>
          {error && <Notice kind="error">{t(error)}</Notice>}
          <button className="primary-button" disabled={busy}>
            {busy ? <LoaderCircle className="spin" size={18} /> : <ShieldCheck size={18} />}
            {t("初始化本机实例")}
          </button>
        </form>
      </section>
    </main>
  );
}

function LoginView({ onLogin }: { onLogin: (user: User) => void }) {
  const { t, preference } = useI18n();
  const invited = new URLSearchParams(window.location.search).get("invite") || "";
  const [registering, setRegistering] = useState(Boolean(invited));
  const [username, setUsername] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [inviteToken, setInviteToken] = useState(invited);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const user = await api<User>(registering ? "/auth/register" : "/auth/login", {
        method: "POST",
        body: JSON.stringify(registering
          ? { username, display_name: displayName, password, invite_token: inviteToken, locale: preference }
          : { username, password }),
      });
      onLogin(user);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("登录失败"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth-shell">
      <section className="auth-panel">
        <div className="brand-lockup large">
          <span className="brand-mark"><AudioLines size={24} /></span>
          <div><strong>Alingo</strong><span>{t("本地实时语音 Agent")}</span></div>
        </div>
        <form onSubmit={submit} className="form-stack">
          <InterfaceLanguageSelect disabled={busy} />
          {registering && <Field label={t("显示名称")}><input value={displayName} onChange={(e) => setDisplayName(e.target.value)} autoFocus required /></Field>}
          <Field label={t("账号")}><input value={username} onChange={(e) => setUsername(e.target.value)} autoFocus={!registering} required pattern="[a-zA-Z0-9_.-]+" /></Field>
          <Field label={t("密码")} hint={registering ? t("至少 10 个字符") : undefined}><input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={registering ? 10 : undefined} /></Field>
          {registering && <Field label={t("邀请码")}><input value={inviteToken} onChange={(e) => setInviteToken(e.target.value)} required /></Field>}
          {error && <Notice kind="error">{t(error)}</Notice>}
          <button className="primary-button" disabled={busy}>{busy ? <LoaderCircle className="spin" size={18} /> : registering ? <UserPlus size={18} /> : <KeyRound size={18} />}{registering ? t("接受邀请并注册") : t("登录")}</button>
          <button type="button" className="auth-switch" onClick={() => { setRegistering(!registering); setError(""); }}>{registering ? t("已有账号，返回登录") : t("使用邀请码创建账号")}</button>
        </form>
      </section>
    </main>
  );
}

function MemoryOnboarding({ user, onUpdate }: { user: User; onUpdate: (user: User) => void }) {
  const { t } = useI18n();
  const [choice, setChoice] = useState<MemoryMode>("confirm");
  const [busy, setBusy] = useState(false);
  const modes: Array<[MemoryMode, string, string]> = [
    ["confirm", t("确认后写入"), t("Agent 先生成记忆候选，由你逐条确认。")],
    ["auto", t("自动整理"), t("Agent 自动维护偏好和长期事实，可随时查看、修改或删除。")],
    ["off", t("完全关闭"), t("不提取、不保存，也不向新会话注入长期记忆。")],
  ];

  async function save() {
    setBusy(true);
    const updated = await api<User>("/auth/me", { method: "PATCH", body: JSON.stringify({ memory_mode: choice }) });
    onUpdate(updated);
  }

  return (
    <div className="modal-backdrop">
      <section className="modal memory-onboarding">
        <div className="modal-icon"><Sparkles size={22} /></div>
        <h2>{t("选择长期记忆方式")}</h2>
        <div className="choice-list">
          {modes.map(([value, title, description]) => (
            <button key={value} className={`choice-row${choice === value ? " selected" : ""}`} onClick={() => setChoice(value)}>
              <span className="radio-mark">{choice === value && <Check size={13} />}</span>
              <span><strong>{title}</strong><small>{description}</small></span>
            </button>
          ))}
        </div>
        <button className="primary-button" onClick={save} disabled={busy}>{busy ? <LoaderCircle className="spin" size={18} /> : <Check size={18} />}{t("保存选择")}</button>
      </section>
    </div>
  );
}

function NewSessionModal({
  providers,
  initialKind,
  onClose,
  onCreated,
}: {
  providers: Provider[];
  initialKind: "private" | "room";
  onClose: () => void;
  onCreated: (conversation: Conversation) => void;
}) {
  const { t } = useI18n();
  const [kind, setKind] = useState(initialKind);
  const [title, setTitle] = useState(kind === "room" ? t("新房间") : t("新对话"));
  const [retain, setRetain] = useState<"" | "yes" | "no">("");
  const [providerId, setProviderId] = useState("");
  const [model, setModel] = useState("");
  const [language, setLanguage] = useState("auto");
  const [roomMode, setRoomMode] = useState<RoomMode>("hybrid");
  const [error, setError] = useState("");
  const provider = providers.find((item) => item.id === providerId);

  useEffect(() => {
    setModel(provider?.discovered_models[0]?.id || "");
  }, [provider]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!retain) {
      setError(t("请选择音频留存方式"));
      return;
    }
    try {
      const conversation = await api<Conversation>("/sessions", {
        method: "POST",
        body: JSON.stringify({
          kind,
          title,
          retain_audio: retain === "yes",
          provider_id: providerId || null,
          model_name: model || null,
          language,
          room_mode: kind === "room" ? roomMode : null,
        }),
      });
      onCreated(conversation);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("创建失败"));
    }
  }

  return (
    <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <section className="modal new-session-modal">
        <header><h2>{kind === "room" ? t("创建共享房间") : t("创建私聊")}</h2><IconButton title={t("关闭")} onClick={onClose}><X size={18} /></IconButton></header>
        <form onSubmit={submit} className="form-stack">
          <div className="segmented">
            <button type="button" className={kind === "private" ? "active" : ""} onClick={() => { setKind("private"); setTitle(t("新对话")); }}><MessageSquare size={16} />{t("私聊")}</button>
            <button type="button" className={kind === "room" ? "active" : ""} onClick={() => { setKind("room"); setTitle(t("新房间")); }}><Users size={16} />{t("房间")}</button>
          </div>
          <Field label={t("名称")}><input value={title} onChange={(e) => setTitle(e.target.value)} required autoFocus /></Field>
          {kind === "room" && <Field label={t("收音方式")}><select value={roomMode} onChange={(e) => setRoomMode(e.target.value as RoomMode)}><option value="hybrid">{t("混合收音 · 各设备自行选择")}</option><option value="single_mic">{t("共用麦克风 · 按声纹分人")}</option><option value="multi_device">{t("成员各自设备 · 按登录账号")}</option></select></Field>}
          <div className="form-grid two">
            <Field label={t("模型来源")}><select value={providerId} onChange={(e) => setProviderId(e.target.value)}><option value="">{t("用户默认")}</option>{providers.map((item) => <option key={item.id} value={item.id}>{item.label}{item.is_local ? t(" · 本地") : t(" · 外部")}</option>)}</select></Field>
            <Field label={t("模型")}><select value={model} onChange={(e) => setModel(e.target.value)}><option value="">{t("自动选择")}</option>{provider?.discovered_models.map((item) => <option value={item.id} key={item.id}>{item.name || item.id}</option>)}</select></Field>
          </div>
          <Field label={t("对话语言")}><ConversationLanguageSelect value={language} onChange={setLanguage} /></Field>
          <fieldset className="retention-choice"><legend>{t("保存本会话音频")}</legend><label><input type="radio" name="retain" checked={retain === "no"} onChange={() => setRetain("no")} /><span><strong>{t("不保存")}</strong><small>{t("每轮完成后清理临时音频")}</small></span></label><label><input type="radio" name="retain" checked={retain === "yes"} onChange={() => setRetain("yes")} /><span><strong>{t("加密保存")}</strong><small>{t("随会话保留，删除会话时一并清除")}</small></span></label></fieldset>
          {provider && !provider.is_local && <Notice kind="warning"><Globe2 size={16} />{t("房间文本和命中的知识片段将发送至")} {provider.base_url}</Notice>}
          {error && <Notice kind="error">{t(error)}</Notice>}
          <button className="primary-button"><Plus size={18} />{t("创建")}</button>
        </form>
      </section>
    </div>
  );
}

function MemoryView({ user, onUser, rooms }: { user: User; onUser: (user: User) => void; rooms: Conversation[] }) {
  const { t } = useI18n();
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [shares, setShares] = useState<MemoryShare[]>([]);
  const [shareTargets, setShareTargets] = useState<Record<string, string>>({});
  const [content, setContent] = useState("");
  const load = useCallback(async () => {
    const [memories, grants] = await Promise.all([
      api<MemoryItem[]>("/memories"),
      api<MemoryShare[]>("/memories/shares"),
    ]);
    setItems(memories);
    setShares(grants);
  }, []);
  useEffect(() => { load().catch(() => undefined); }, [load]);

  async function setMode(mode: MemoryMode) {
    onUser(await api<User>("/auth/me", { method: "PATCH", body: JSON.stringify({ memory_mode: mode }) }));
  }
  async function add(event: FormEvent) {
    event.preventDefault();
    await api("/memories", { method: "POST", body: JSON.stringify({ content, category: "fact", status: "active" }) });
    setContent("");
    await load();
  }
  async function update(id: string, status: "active" | "rejected") {
    await api(`/memories/${id}`, { method: "PATCH", body: JSON.stringify({ status }) });
    await load();
  }
  async function remove(id: string) {
    await api(`/memories/${id}`, { method: "DELETE" });
    await load();
  }
  async function share(id: string) {
    const roomId = shareTargets[id];
    if (!roomId) return;
    await api(`/memories/${id}/share/${roomId}`, { method: "POST" });
    setShareTargets((current) => ({ ...current, [id]: "" }));
    await load();
  }
  async function revoke(id: string, roomId: string) {
    await api(`/memories/${id}/share/${roomId}`, { method: "DELETE" });
    await load();
  }

  return (
    <section className="workspace-view">
      <header className="workspace-header"><div><h1>{t("记忆")}</h1><span>{t("可查看、可撤回的用户事实与偏好")}</span></div><div className="segmented compact">{(["confirm", "auto", "off"] as MemoryMode[]).map((mode) => <button key={mode} className={user.memory_mode === mode ? "active" : ""} onClick={() => setMode(mode)}>{mode === "confirm" ? t("确认写入") : mode === "auto" ? t("自动整理") : t("关闭")}</button>)}</div></header>
      {user.memory_mode === "off" ? <Notice><Archive size={16} />{t("记忆已冻结，不会提取或注入会话。")}</Notice> : <form className="toolbar-form" onSubmit={add}><input value={content} onChange={(e) => setContent(e.target.value)} placeholder={t("手动添加一条事实或偏好")} required /><button className="secondary-button"><Plus size={16} />{t("添加")}</button></form>}
      <div className="item-list">
        {items.map((item) => {
          const itemShares = shares.filter((shareItem) => shareItem.memory_id === item.id);
          const availableRooms = rooms.filter((room) => !itemShares.some((shareItem) => shareItem.conversation_id === room.id));
          return <article className="memory-item" key={item.id}><span className={`memory-status ${item.status}`}><Sparkles size={15} /></span><div><div className="item-meta"><strong>{item.category}</strong><span>{item.created_by.startsWith("agent") ? t("Agent 整理") : t("手动添加")}</span>{item.status === "pending" && <span className="pending-label">{t("待确认")}</span>}</div><p>{item.content}</p>{item.status === "active" && rooms.length > 0 && <div className="memory-sharing"><div className="memory-grants">{itemShares.map((shareItem) => <span key={shareItem.conversation_id}><Users size={12} />{shareItem.room_title}<button title={t("撤回授权")} onClick={() => revoke(item.id, shareItem.conversation_id)}><X size={11} /></button></span>)}</div>{availableRooms.length > 0 && <div className="memory-share-form"><select aria-label={t("选择共享房间")} value={shareTargets[item.id] || ""} onChange={(event) => setShareTargets((current) => ({ ...current, [item.id]: event.target.value }))}><option value="">{t("授权给房间")}</option>{availableRooms.map((room) => <option value={room.id} key={room.id}>{room.title}</option>)}</select><IconButton title={t("确认共享")} disabled={!shareTargets[item.id]} onClick={() => share(item.id)}><Share2 size={15} /></IconButton></div>}</div>}</div><div className="item-actions">{item.status === "pending" && <><IconButton title={t("确认")} onClick={() => update(item.id, "active")}><Check size={17} /></IconButton><IconButton title={t("拒绝")} onClick={() => update(item.id, "rejected")}><X size={17} /></IconButton></>}<IconButton title={t("永久删除")} danger onClick={() => remove(item.id)}><Trash2 size={17} /></IconButton></div></article>;
        })}
        {!items.length && <div className="empty-list"><Sparkles size={24} /><span>{t("还没有长期记忆")}</span></div>}
      </div>
    </section>
  );
}

function KnowledgeView({ user, rooms }: { user: User; rooms: Conversation[] }) {
  const { t } = useI18n();
  const [libraries, setLibraries] = useState<Library[]>([]);
  const [selected, setSelected] = useState<Library | null>(null);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [name, setName] = useState("");
  const [scope, setScope] = useState<"user" | "room" | "system">("user");
  const [roomId, setRoomId] = useState(rooms[0]?.id || "");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Array<{ filename: string; locator: string; text: string; score: number }>>([]);
  const [publishing, setPublishing] = useState<DocumentRecord | null>(null);
  const [publishRoom, setPublishRoom] = useState(rooms[0]?.id || "");
  const fileRef = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    const data = await api<Library[]>(`/libraries${roomId ? `?conversation_id=${roomId}` : ""}`);
    setLibraries(data);
    setSelected((current) => current && data.some((item) => item.id === current.id) ? current : data[0] || null);
  }, [roomId]);
  useEffect(() => { load().catch(() => undefined); }, [load]);
  useEffect(() => { if (selected) api<DocumentRecord[]>(`/libraries/${selected.id}/documents`).then(setDocuments).catch(() => setDocuments([])); else setDocuments([]); }, [selected]);

  async function create(event: FormEvent) {
    event.preventDefault();
    await api("/libraries", { method: "POST", body: JSON.stringify({ name, scope, conversation_id: scope === "room" ? roomId : null, description: "" }) });
    setName("");
    await load();
  }
  async function upload(file?: File) {
    if (!file || !selected) return;
    const body = new FormData(); body.set("file", file);
    const record = await api<DocumentRecord>(`/libraries/${selected.id}/documents`, { method: "POST", body });
    setDocuments((items) => [...items, record]);
    window.setTimeout(() => api<DocumentRecord[]>(`/libraries/${selected.id}/documents`).then(setDocuments), 1500);
  }
  async function search(event: FormEvent) {
    event.preventDefault();
    const suffix = roomId ? `&conversation_id=${roomId}` : "";
    setResults(await api(`/knowledge/search?q=${encodeURIComponent(query)}${suffix}`));
  }
  async function publish(event: FormEvent) {
    event.preventDefault();
    if (!publishing || !publishRoom) return;
    await api(`/documents/${publishing.id}/publish/${publishRoom}`, { method: "POST" });
    setPublishing(null);
  }

  return (
    <section className="workspace-view knowledge-view">
      <header className="workspace-header"><div><h1>{t("知识库")}</h1><span>{t("系统、个人与房间资料")}</span></div><form className="search-box" onSubmit={search}><Search size={16} /><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder={t("检索本地资料")} /><button title={t("搜索")}><Send size={15} /></button></form></header>
      <div className="knowledge-layout">
        <aside className="library-rail">
          <form className="library-create" onSubmit={create}><input value={name} onChange={(e) => setName(e.target.value)} placeholder={t("新知识库")} required /><select value={scope} onChange={(e) => setScope(e.target.value as typeof scope)}><option value="user">{t("个人")}</option><option value="room">{t("房间")}</option>{user.role === "admin" && <option value="system">{t("系统")}</option>}</select>{scope === "room" && <select value={roomId} onChange={(e) => setRoomId(e.target.value)} required><option value="">{t("选择房间")}</option>{rooms.map((room) => <option value={room.id} key={room.id}>{room.title}</option>)}</select>}<button className="secondary-button"><Plus size={15} />{t("创建")}</button></form>
          <nav>{libraries.map((library) => <button className={selected?.id === library.id ? "active" : ""} key={library.id} onClick={() => setSelected(library)}><span className={`scope-icon ${library.scope}`}>{library.scope === "system" ? <Database size={16} /> : library.scope === "room" ? <Users size={16} /> : <BookOpen size={16} />}</span><span><strong>{library.name}</strong><small>{library.scope === "system" ? t("系统") : library.scope === "room" ? t("房间") : t("个人")}</small></span></button>)}</nav>
        </aside>
        <div className="document-pane">
          {selected ? <><header><div><h2>{selected.name}</h2><span>{t("{count} 个文档", { count: documents.length })}</span></div><input ref={fileRef} type="file" hidden accept=".pdf,.docx,.md,.txt,.html,.csv,.xlsx,.pptx" onChange={(e) => upload(e.target.files?.[0])} /><button className="secondary-button" onClick={() => fileRef.current?.click()}><Upload size={16} />{t("上传")}</button></header><div className="document-list">{documents.map((document) => <div key={document.id}><span className="file-icon"><FileText size={17} /></span><span><strong>{document.filename}</strong><small>{document.error || (document.status === "ready" ? t("已索引") : document.status === "error" ? t("索引失败") : t("处理中"))}</small></span>{selected.scope !== "room" && rooms.length > 0 ? <IconButton title={t("发布到房间")} onClick={() => setPublishing(document)}><Share2 size={15} /></IconButton> : <span />}<span className={`document-status ${document.status}`} /></div>)}{!documents.length && <div className="upload-empty" onClick={() => fileRef.current?.click()}><Upload size={24} /><span>{t("上传 PDF、文档、表格或演示文稿")}</span></div>}</div></> : <div className="empty-list"><LibraryBig size={26} /><span>{t("创建一个知识库")}</span></div>}
          {results.length > 0 && <section className="search-results"><header><h2>{t("检索结果")}</h2><IconButton title={t("关闭")} onClick={() => setResults([])}><X size={16} /></IconButton></header>{results.map((item, index) => <article key={`${item.filename}-${item.locator}-${index}`}><div><strong>{item.filename}</strong><span>{item.locator} · {(item.score * 100).toFixed(0)}%</span></div><p>{item.text}</p></article>)}</section>}
        </div>
      </div>
      {publishing && <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && setPublishing(null)}><section className="modal publish-modal"><header><h2>{t("发布资料到房间")}</h2><IconButton title={t("关闭")} onClick={() => setPublishing(null)}><X size={17} /></IconButton></header><form className="form-stack" onSubmit={publish}><Notice><ShieldCheck size={16} />{t("房间成员将能检索《{filename}》的独立副本。", { filename: publishing.filename })}</Notice><Field label={t("目标房间")}><select value={publishRoom} onChange={(event) => setPublishRoom(event.target.value)} required><option value="">{t("选择房间")}</option>{rooms.map((room) => <option value={room.id} key={room.id}>{room.title}</option>)}</select></Field><button className="primary-button"><Share2 size={17} />{t("发布")}</button></form></section></div>}
    </section>
  );
}

function SettingsView({
  user,
  onUser,
  providers,
  onProviders,
  voices,
  onVoices,
}: {
  user: User;
  onUser: (user: User) => void;
  providers: Provider[];
  onProviders: () => Promise<void>;
  voices: VoiceProfile[];
  onVoices: () => Promise<void>;
}) {
  const { t, locale } = useI18n();
  const [tab, setTab] = useState<"models" | "voice" | "account">("models");
  const [providerForm, setProviderForm] = useState({ label: "", base_url: "", api_key: "" });
  const [invite, setInvite] = useState("");
  const [challenge, setChallenge] = useState<{ challenge_id: string; phrase: string } | null>(null);
  const [voiceName, setVoiceName] = useState("");
  const [reference, setReference] = useState<File | null>(null);
  const [consent, setConsent] = useState<File | null>(null);
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [catalogBusy, setCatalogBusy] = useState(false);
  const [localeSaving, setLocaleSaving] = useState(false);
  const [localeError, setLocaleError] = useState("");
  const [catalogError, setCatalogError] = useState("");
  const restoreRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api<ModelCatalog>("/models/catalog")
      .then(setCatalog)
      .catch((reason) => setCatalogError(reason instanceof Error ? reason.message : "模型扫描失败"));
  }, []);

  async function saveInterfaceLocale(locale: LocalePreference) {
    setLocaleSaving(true);
    setLocaleError("");
    try {
      onUser(await api<User>("/auth/me", { method: "PATCH", body: JSON.stringify({ locale }) }));
    } catch (error) {
      setLocaleError(error instanceof Error ? error.message : "无法保存界面语言");
    } finally {
      setLocaleSaving(false);
    }
  }

  async function addProvider(event: FormEvent) {
    event.preventDefault();
    await api("/providers", { method: "POST", body: JSON.stringify({ kind: "openai_compatible", ...providerForm }) });
    setProviderForm({ label: "", base_url: "", api_key: "" });
    await onProviders();
  }
  async function chooseModel(providerId: string, model: string) {
    onUser(await api<User>("/auth/me", { method: "PATCH", body: JSON.stringify({ default_provider_id: providerId, default_model: model }) }));
  }
  async function choosePipelineModel(stage: string, selection: string) {
    setCatalogError("");
    try {
      onUser(await api<User>("/auth/me", {
        method: "PATCH",
        body: JSON.stringify({ pipeline_models: { [stage]: selection } }),
      }));
      setCatalog(await api<ModelCatalog>("/models/catalog"));
    } catch (reason) {
      setCatalogError(reason instanceof Error ? reason.message : t("模型设置保存失败"));
    }
  }
  async function scanCatalog() {
    setCatalogBusy(true);
    setCatalogError("");
    try {
      setCatalog(await api<ModelCatalog>("/models/scan", { method: "POST" }));
      await onProviders();
    } catch (reason) {
      setCatalogError(reason instanceof Error ? reason.message : "模型扫描失败");
    } finally {
      setCatalogBusy(false);
    }
  }
  async function createInvite() {
    const payload = await api<{ token: string }>("/auth/invites", { method: "POST", body: JSON.stringify({ expires_hours: 72 }) });
    setInvite(payload.token);
  }
  async function startVoice() {
    setChallenge(await api("/voices/challenge", { method: "POST", headers: { "Accept-Language": locale } }));
  }
  async function saveVoice(event: FormEvent) {
    event.preventDefault();
    if (!challenge || !reference || !consent) return;
    const body = new FormData();
    body.set("challenge_id", challenge.challenge_id); body.set("name", voiceName); body.set("language", "auto"); body.set("reference", reference); body.set("consent", consent);
    await api("/voices", { method: "POST", body });
    setChallenge(null); setVoiceName(""); setReference(null); setConsent(null);
    await onVoices();
  }
  async function downloadBackup() {
    const response = await fetch("/api/v1/admin/backup", { credentials: "include" });
    if (!response.ok) throw new Error(t("备份失败"));
    const url = URL.createObjectURL(await response.blob());
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `alingo-backup-${new Date().toISOString().slice(0, 10)}.tar.gz`;
    anchor.click();
    URL.revokeObjectURL(url);
  }
  async function restoreInstance(file?: File) {
    if (!file || !window.confirm(t("恢复将用备份覆盖当前用户、会话和加密资产。继续吗？"))) return;
    const body = new FormData(); body.set("backup", file);
    const response = await fetch("/api/v1/admin/restore", { method: "POST", body, credentials: "include" });
    if (!response.ok) throw new Error(t("恢复失败"));
    window.location.reload();
  }

  return (
    <section className="workspace-view settings-view">
      <header className="workspace-header"><div><h1>{t("设置")}</h1><span>{t("模型、音色与本机实例")}</span></div></header>
      <div className="settings-layout">
        <nav className="settings-nav"><button className={tab === "models" ? "active" : ""} onClick={() => setTab("models")}><Server size={17} />{t("模型")}</button><button className={tab === "voice" ? "active" : ""} onClick={() => setTab("voice")}><Mic2 size={17} />{t("音色")}</button><button className={tab === "account" ? "active" : ""} onClick={() => setTab("account")}><Settings size={17} />{t("账户")}</button></nav>
        <div className="settings-content">
          {tab === "models" && <section className="settings-section pipeline-section">
            <header><div><h2>{t("推理管线")}</h2><span>{t("按账户保存各阶段选择")}</span></div><IconButton title={t("扫描全部本地模型")} disabled={catalogBusy} onClick={scanCatalog}>{catalogBusy ? <LoaderCircle className="spin" size={16} /> : <RefreshCw size={16} />}</IconButton></header>
            {catalogError && <Notice kind="error">{t(catalogError)}</Notice>}
            {!catalog && !catalogError && <div className="pipeline-loading"><LoaderCircle className="spin" size={18} /></div>}
            {catalog && <div className="pipeline-list">{catalog.stages.map((stage) => {
              const resolved = stage.models.find((model) => model.id === stage.resolved_id);
              const recommended = stage.models.find((model) => model.id === stage.recommended_id);
              return <label className="pipeline-row" key={stage.id}>
                <span><strong>{t(stage.label)}</strong><small>{resolved ? `${t(resolved.name)} · ${resolved.runtime}` : t("无兼容模型")}</small></span>
                <select value={stage.selected_id || ""} disabled={!stage.models.length} onChange={(event) => choosePipelineModel(stage.id, event.target.value)}>
                  <option value="">{recommended ? t("系统推荐 · {model}", { model: t(recommended.name) }) : resolved ? t("自动回退 · {model}", { model: t(resolved.name) }) : t("无可用模型")}</option>
                  {stage.models.map((model) => <option value={model.id} key={model.id}>{t(model.name)}{model.size ? ` · ${formatBytes(model.size)}` : ""}</option>)}
                </select>
              </label>;
            })}</div>}
          </section>}
          {tab === "models" && <><section className="settings-section"><header><div><h2>{t("模型来源")}</h2><span>{t("系统默认 → 用户默认 → 会话覆盖")}</span></div></header><div className="provider-list">{providers.map((provider) => <article key={provider.id}><div className="provider-head"><span className={`provider-icon ${provider.is_local ? "local" : "remote"}`}>{provider.is_local ? <Server size={18} /> : <Globe2 size={18} />}</span><div><strong>{provider.label}</strong><small>{provider.base_url}</small></div><IconButton title={t("重新扫描")} onClick={() => api(`/providers/${provider.id}/scan`, { method: "POST" }).then(onProviders)}><RefreshCw size={16} /></IconButton></div><div className="model-grid">{provider.discovered_models.map((model) => <button className={user.default_provider_id === provider.id && user.default_model === model.id ? "selected" : ""} key={model.id} onClick={() => chooseModel(provider.id, model.id)}><span><strong>{model.name || model.id}</strong><small>{model.parameter_size || ""} {model.quantization || ""}</small></span>{model.size && <small>{formatBytes(model.size)}</small>}{user.default_provider_id === provider.id && user.default_model === model.id && <Check size={15} />}</button>)}</div></article>)}</div></section><section className="settings-section"><h2>{t("添加 OpenAI-compatible 服务")}</h2><form className="form-stack" onSubmit={addProvider}><div className="form-grid two"><Field label={t("名称")}><input value={providerForm.label} onChange={(e) => setProviderForm({ ...providerForm, label: e.target.value })} required /></Field><Field label="Base URL"><input value={providerForm.base_url} onChange={(e) => setProviderForm({ ...providerForm, base_url: e.target.value })} placeholder="https://host.example" required /></Field></div><Field label="API Key"><input type="password" value={providerForm.api_key} onChange={(e) => setProviderForm({ ...providerForm, api_key: e.target.value })} /></Field><Notice kind="warning"><Globe2 size={16} />{t("选择该服务的会话会将文本和命中的知识片段发送至对应地址。")}</Notice><button className="secondary-button"><Plus size={16} />{t("添加并扫描")}</button></form></section></>}
          {tab === "voice" && <><section className="settings-section"><header><div><h2>{t("我的音色")}</h2><span>{t("加密保存在本机")}</span></div><button className="secondary-button" onClick={startVoice}><Plus size={16} />{t("创建音色")}</button></header><div className="voice-list">{voices.map((voice) => <article key={voice.id}><span><Volume2 size={18} /></span><div><strong>{voice.name}</strong><small>{voice.language} · {voice.is_verified ? t("已验证授权") : t("未验证")}</small></div><IconButton title={t("删除音色")} danger onClick={() => api(`/voices/${voice.id}`, { method: "DELETE" }).then(onVoices)}><Trash2 size={16} /></IconButton></article>)}</div></section>{challenge && <section className="settings-section consent-section"><h2>{t("录制授权")}</h2><Notice><ShieldCheck size={16} />{t("请现场朗读：")}{challenge.phrase}</Notice><form className="form-stack" onSubmit={saveVoice}><Field label={t("音色名称")}><input value={voiceName} onChange={(e) => setVoiceName(e.target.value)} required /></Field><Field label={t("声音参考样本")} hint={t("建议 5–15 秒清晰人声")}><input type="file" accept="audio/*" onChange={(e) => setReference(e.target.files?.[0] || null)} required /></Field><Field label={t("现场授权录音")}><input type="file" accept="audio/*" capture="user" onChange={(e) => setConsent(e.target.files?.[0] || null)} required /></Field><button className="primary-button"><ShieldCheck size={17} />{t("验证并创建")}</button></form></section>}</>}
          {tab === "account" && <><section className="settings-section"><h2>{t("账户")}</h2>
              <InterfaceLanguageSelect disabled={localeSaving} onChange={saveInterfaceLocale} />
              {localeError && <div role="alert"><Notice kind="error">{t(localeError)}</Notice></div>}
              <div className="account-row"><span className="account-avatar">{user.display_name.slice(0, 1).toUpperCase()}</span><div><strong>{user.display_name}</strong><small>@{user.username} · {user.role === "admin" ? t("管理员") : t("成员")}</small></div></div></section>{user.role === "admin" && <><section className="settings-section"><header><div><h2>{t("邀请成员")}</h2><span>{t("邀请链接 72 小时有效")}</span></div><button className="secondary-button" onClick={createInvite}><UserPlus size={16} />{t("生成")}</button></header>{invite && <div className="invite-token"><code>{`${window.location.origin}/?invite=${encodeURIComponent(invite)}`}</code><button onClick={() => navigator.clipboard.writeText(`${window.location.origin}/?invite=${encodeURIComponent(invite)}`)}>{t("复制链接")}</button></div>}</section><section className="settings-section"><header><div><h2>{t("实例备份")}</h2><span>{t("同机恢复用户、会话和加密资产；模型不重复打包")}</span></div></header><div className="backup-actions"><button className="secondary-button" onClick={downloadBackup}><Download size={16} />{t("下载备份")}</button><input ref={restoreRef} type="file" hidden accept=".gz,.tgz,application/gzip" onChange={(event) => restoreInstance(event.target.files?.[0])} /><button className="secondary-button" onClick={() => restoreRef.current?.click()}><RotateCcw size={16} />{t("恢复备份")}</button></div></section></>}</>}
        </div>
      </div>
    </section>
  );
}

const navigation = [
  { id: "chat", label: "对话", Icon: MessageSquare },
  { id: "rooms", label: "房间", Icon: Users },
  { id: "knowledge", label: "知识库", Icon: LibraryBig },
  { id: "memory", label: "记忆", Icon: Sparkles },
] as const;

function Shell({ user, onUser, onLogout }: { user: User; onUser: (user: User) => void; onLogout: () => void }) {
  const { t } = useI18n();
  const [view, setView] = useState<View>("chat");
  const [sessions, setSessions] = useState<Conversation[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(true);
  const [sessionError, setSessionError] = useState("");
  const [providers, setProviders] = useState<Provider[]>([]);
  const [voices, setVoices] = useState<VoiceProfile[]>([]);
  const [selectedIds, setSelectedIds] = useState<Record<"private" | "room", string>>({ private: "", room: "" });
  const [newKind, setNewKind] = useState<"private" | "room" | null>(null);
  const [deleting, setDeleting] = useState<Conversation | null>(null);
  const [deletingBusy, setDeletingBusy] = useState(false);
  const [deleteError, setDeleteError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [filter, setFilter] = useState("");
  const [muted, setMuted] = useState(false);
  const menuToggle = useRef<HTMLButtonElement>(null);
  const workbench = useRef<HTMLDivElement>(null);

  const loadSessions = useCallback(async () => {
    setSessionError("");
    setLoadingSessions(true);
    try {
      setSessions(await api<Conversation[]>("/sessions"));
    } catch (reason) {
      setSessionError(reason instanceof Error ? reason.message : t("会话列表加载失败"));
    } finally {
      setLoadingSessions(false);
    }
  }, []);
  const loadProviders = useCallback(async () => setProviders(await api<Provider[]>("/providers")), []);
  const loadVoices = useCallback(async () => setVoices(await api<VoiceProfile[]>("/voices")), []);

  useEffect(() => {
    void loadSessions();
    loadProviders().catch(() => undefined);
    loadVoices().catch(() => undefined);
  }, [loadSessions, loadProviders, loadVoices]);

  useEffect(() => {
    const visualViewport = window.visualViewport;
    const shell = workbench.current;
    if (!visualViewport || !shell) return;
    function syncHeight() {
      if (!visualViewport || !shell) return;
      if (visualViewport.scale === 1) {
        shell.style.setProperty("--workspace-height", `${visualViewport.height}px`);
      } else {
        shell.style.removeProperty("--workspace-height");
      }
    }
    syncHeight();
    visualViewport.addEventListener("resize", syncHeight);
    return () => visualViewport.removeEventListener("resize", syncHeight);
  }, []);

  const chatPage = view === "chat" || view === "rooms";
  const kind = view === "rooms" ? "room" : "private";
  const matchingSessions = sessions.filter((session) => session.kind === kind);
  const selected = matchingSessions.find((session) => session.id === selectedIds[kind]) ?? matchingSessions[0];
  const query = filter.trim().toLocaleLowerCase();
  const visibleSessions = matchingSessions.filter((session) => (
    `${session.title} ${session.agent_name} ${session.model_name || ""}`.toLocaleLowerCase().includes(query)
  ));
  const rooms = sessions.filter((session) => session.kind === "room");

  function navigate(next: View) {
    setView(next);
    setSidebarOpen(false);
    setFilter("");
  }

  function selectSession(session: Conversation) {
    setSelectedIds((current) => ({ ...current, [session.kind]: session.id }));
    setSidebarOpen(false);
  }

  function createSession(session: Conversation) {
    setSessions((current) => [session, ...current]);
    selectSession(session);
    setView(session.kind === "room" ? "rooms" : "chat");
    setNewKind(null);
    setFilter("");
  }

  async function removeSession() {
    if (!deleting) return;
    setDeletingBusy(true);
    setDeleteError("");
    try {
      await api(`/sessions/${deleting.id}`, { method: "DELETE" });
      setSessions((current) => current.filter((session) => session.id !== deleting.id));
      setDeleting(null);
    } catch (reason) {
      setDeleteError(reason instanceof Error ? reason.message : t("删除失败"));
    } finally {
      setDeletingBusy(false);
    }
  }

  function closeSidebar() {
    setSidebarOpen(false);
    menuToggle.current?.focus({ preventScroll: true });
  }

  return (
    <div ref={workbench} className={`app-shell${sidebarCollapsed ? " nav-collapsed" : ""}`} onKeyDown={(event) => {
      if (event.key !== "Escape") return;
      if (deleting && !deletingBusy) setDeleting(null);
      else if (newKind) setNewKind(null);
      else if (sidebarOpen) closeSidebar();
    }}>
      <aside className={`sidebar${sidebarOpen ? " open" : ""}`} id="workspace-sidebar" aria-label={t("工作区导航")}>
        <header className="sidebar-head">
          <div className="brand-lockup">
            <span className="brand-mark"><AudioLines size={21} /></span>
            <div><strong>Alingo</strong><span>{t("语音工作台")}</span></div>
          </div>
          <button className="sidebar-collapse icon-button" type="button" title={t("收起导航")} aria-label={t("收起导航")} onClick={() => {
            setSidebarCollapsed(true);
            requestAnimationFrame(() => menuToggle.current?.focus());
          }}><PanelLeftClose size={17} /></button>
          <button className="sidebar-close icon-button" type="button" aria-label={t("关闭导航")} onClick={closeSidebar}><X size={19} /></button>
        </header>
        <nav className="primary-nav" aria-label={t("主要功能")}>
          {navigation.map(({ id, label, Icon }) => (
            <button type="button" key={id} className={view === id ? "active" : ""} aria-current={view === id ? "page" : undefined} onClick={() => navigate(id)}>
              <Icon size={18} /><span>{t(label)}</span>
            </button>
          ))}
        </nav>
        {chatPage && (
          <section className="session-section" aria-labelledby="session-list-title">
            <header>
              <span id="session-list-title">{kind === "room" ? t("共享房间") : t("最近对话")}</span>
            </header>
            <div className="session-tools">
              <button type="button" className="new-session-button" onClick={() => setNewKind(kind)}>
                <Plus size={17} />{kind === "room" ? t("新建房间") : t("新建对话")}
              </button>
              <label className="session-search">
                <Search size={15} />
                <input type="search" value={filter} onChange={(event) => setFilter(event.target.value)} placeholder={kind === "room" ? t("搜索房间") : t("搜索会话")} aria-label={kind === "room" ? t("搜索房间") : t("搜索会话")} />
              </label>
            </div>
            <div className="session-list">
              {visibleSessions.map((session) => (
                <div className={`session-row${selected?.id === session.id ? " active" : ""}`} key={session.id}>
                  <button className="session-select" type="button" aria-current={selected?.id === session.id ? "true" : undefined} onClick={() => selectSession(session)} title={session.title}>
                    <span className="session-icon">{session.kind === "room" ? <Users size={15} /> : <MessageSquare size={15} />}</span>
                    <span className="session-copy"><strong>{session.title}</strong><small>{session.model_name || session.agent_name}</small></span>
                  </button>
                  {session.owner_user_id === user.id && (
                    <IconButton title={t("删除 {name}", { name: session.title })} danger onClick={() => { setDeleteError(""); setDeleting(session); }}>
                      <Trash2 size={15} />
                    </IconButton>
                  )}
                </div>
              ))}
              {!visibleSessions.length && !loadingSessions && !sessionError && (
                <p className="session-list-empty">{query ? t("没有匹配的会话") : kind === "room" ? t("还没有房间") : t("还没有对话")}</p>
              )}
              {loadingSessions && !sessions.length && <LoaderCircle size={17} className="spin session-loading" aria-label={t("加载会话")} />}
              {sessionError && <button type="button" className="session-load-error" onClick={loadSessions}>{t("重试加载")}</button>}
            </div>
          </section>
        )}
        <footer className="sidebar-footer">
          <button type="button" className={`account-link${view === "settings" ? " active" : ""}`} aria-current={view === "settings" ? "page" : undefined} onClick={() => navigate("settings")}>
            <span className="account-avatar small">{user.display_name.slice(0, 1).toUpperCase()}</span>
            <span><strong>{user.display_name}</strong><small>{t("设置")}</small></span>
            <Settings size={17} />
          </button>
          <IconButton title={t("退出登录")} onClick={onLogout}><LogOut size={17} /></IconButton>
        </footer>
      </aside>
      {sidebarOpen && <button type="button" className="sidebar-scrim" tabIndex={-1} aria-label={t("关闭导航")} onClick={closeSidebar} />}

      <main className="main-surface">
        <button
          ref={menuToggle}
          className="mobile-menu"
          type="button"
          onClick={() => {
            if (window.matchMedia("(max-width: 760px)").matches) setSidebarOpen(true);
            else setSidebarCollapsed(false);
          }}
          aria-label={t("打开导航")}
          aria-controls="workspace-sidebar"
          aria-expanded={sidebarOpen}
          title={t("打开导航")}
        ><Menu size={20} /></button>
        {chatPage && (selected ? (
          <ChatView
            key={selected.id}
            user={user}
            conversation={selected}
            providers={providers}
            voices={voices}
            muted={muted}
            onMuteChange={setMuted}
            onConversationUpdate={(updated) => setSessions((current) => current.map((session) => session.id === updated.id ? updated : session))}
          />
        ) : (
          <section className="empty-chat">
            <span className="empty-pulse"><AudioLines size={33} /></span>
            <h1>{loadingSessions ? t("正在加载会话") : kind === "room" ? t("创建语音房间") : t("开始新的对话")}</h1>
            {sessionError && <Notice kind="error">{sessionError}</Notice>}
            {!loadingSessions && (
              <button type="button" className="primary-button" onClick={() => sessionError ? void loadSessions() : setNewKind(kind)}>
                {sessionError ? <RefreshCw size={17} /> : <Plus size={17} />}{sessionError ? t("重试") : kind === "room" ? t("新建房间") : t("新建对话")}
              </button>
            )}
          </section>
        ))}
        {view === "knowledge" && <KnowledgeView user={user} rooms={rooms} />}
        {view === "memory" && <MemoryView user={user} onUser={onUser} rooms={rooms} />}
        {view === "settings" && <SettingsView user={user} onUser={onUser} providers={providers} onProviders={loadProviders} voices={voices} onVoices={loadVoices} />}
      </main>

      {newKind && <NewSessionModal providers={providers} initialKind={newKind} onClose={() => setNewKind(null)} onCreated={createSession} />}
      {deleting && (
        <div className="modal-backdrop" onMouseDown={(event) => {
          if (event.target === event.currentTarget && !deletingBusy) setDeleting(null);
        }}>
          <section className="modal delete-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-session-title">
            <header>
              <h2 id="delete-session-title">{t("删除会话")}</h2>
              <IconButton title={t("关闭")} onClick={() => setDeleting(null)} disabled={deletingBusy}><X size={18} /></IconButton>
            </header>
            <p>{t("删除「{name}」及其聊天记录和留存音频。此操作无法撤销。", { name: deleting.title })}</p>
            {deleteError && <Notice kind="error">{deleteError}</Notice>}
            <div className="dialog-actions">
              <button type="button" className="secondary-button" disabled={deletingBusy} onClick={() => setDeleting(null)} autoFocus>{t("取消")}</button>
              <button type="button" className="danger-button" disabled={deletingBusy} onClick={removeSession}>{deletingBusy ? t("正在删除") : t("确认删除")}</button>
            </div>
          </section>
        </div>
      )}
      {user.memory_mode === null && <MemoryOnboarding user={user} onUpdate={onUser} />}
    </div>
  );
}

export default function App() {
  const { t, setPreference } = useI18n();
  const [status, setStatus] = useState<SetupStatus | null>(null);
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [startupError, setStartupError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function initialize() {
      setLoading(true);
      setStartupError("");
      try {
        const setup = await api<SetupStatus>("/setup/status", { signal });
        if (setup.initialized) {
          try {
            const existingUser = await api<User>("/auth/me", { signal });
            if (!signal.aborted) setUser(existingUser);
          } catch (reason) {
            if (!(reason instanceof ApiError && reason.status === 401)) throw reason;
          }
        }
        if (!signal.aborted) setStatus(setup);
      } catch (reason) {
        if (!signal.aborted) setStartupError(reason instanceof Error ? reason.message : "无法连接本机服务");
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    }
    void initialize();
    return () => controller.abort();
  }, [attempt]);

  const accountLocale = user?.locale;
  useEffect(() => {
    if (accountLocale) setPreference(localePreference(accountLocale));
  }, [accountLocale, setPreference]);

  async function logout() {
    await api("/auth/logout", { method: "POST" });
    setUser(null);
  }

  if (loading) return <main className="splash"><span className="brand-mark"><AudioLines size={22} /></span><LoaderCircle className="spin" size={20} aria-label={t("加载 Alingo")} /></main>;
  if (!status || startupError) {
    return (
      <main className="auth-shell">
        <section className="auth-panel">
          <h1>{t("无法打开 Alingo")}</h1>
          <div role="alert"><Notice kind="error">{t(startupError || "无法连接本机服务")}</Notice></div>
          <button type="button" className="primary-button" onClick={() => setAttempt((value) => value + 1)}><RefreshCw size={17} />{t("重新连接")}</button>
        </section>
      </main>
    );
  }
  if (!status.initialized) return <SetupView status={status} onReady={(next) => { setUser(next); setStatus({ ...status, initialized: true }); }} />;
  if (!user) return <LoginView onLogin={setUser} />;
  return <Shell user={user} onUser={setUser} onLogout={logout} />;
}
