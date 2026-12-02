export type MemoryMode = "confirm" | "auto" | "off";
export type SessionKind = "private" | "room";

export interface User {
  id: string;
  username: string;
  display_name: string;
  role: "admin" | "member";
  memory_mode: MemoryMode | null;
  locale: string;
  default_provider_id: string | null;
  default_model: string | null;
  pipeline_models: Record<string, string>;
}

export interface ProviderModel {
  id: string;
  name?: string;
  size?: number;
  parameter_size?: string;
  quantization?: string;
  local?: boolean;
}

export interface Provider {
  id: string;
  owner_user_id: string | null;
  kind: "ollama" | "openai_compatible";
  label: string;
  base_url: string;
  is_local: boolean;
  is_enabled: boolean;
  discovered_models: ProviderModel[];
  last_scanned_at: string | null;
}

export type RoomMode = "multi_device" | "single_mic" | "hybrid";
export type RoomCapture = { capture_mode: "personal" | "shared"; capture_source?: string };

export interface Conversation {
  id: string;
  kind: SessionKind;
  owner_user_id: string;
  title: string;
  agent_name: string;
  agent_prompt: string;
  provider_id: string | null;
  model_name: string | null;
  voice_profile_id: string | null;
  language: string;
  retain_audio: boolean;
  room_mode: RoomMode | null;
  external_disclosure: boolean;
  summary: string;
  created_at: string;
  updated_at: string;
}

export interface Message {
  id: string;
  conversation_id: string;
  author_user_id: string | null;
  role: "system" | "user" | "assistant";
  content: string;
  transcript_raw: string | null;
  detected_language: string | null;
  speaker_label?: string | null;
  speaker_id?: string | null;
  audio_start_ms?: number | null;
  capture_mode?: RoomCapture["capture_mode"] | null;
  capture_source?: string | null;
  overlap_separated?: boolean;
  status: "pending" | "streaming" | "completed" | "interrupted" | "error";
  provider_label: string | null;
  model_name: string | null;
  generation_id: string | null;
  latency_ms: number | null;
  created_at: string;
  transient?: boolean;
  recognition_confidence?: number;
}

export interface MemoryItem {
  id: string;
  user_id: string;
  category: string;
  content: string;
  status: "pending" | "active" | "rejected";
  confidence: number;
  created_by: string;
  created_at: string;
}

export interface MemoryShare {
  memory_id: string;
  conversation_id: string;
  room_title: string;
}

export interface Library {
  id: string;
  name: string;
  scope: "system" | "user" | "room";
  owner_user_id: string | null;
  conversation_id: string | null;
  description: string;
  created_at: string;
}

export interface DocumentRecord {
  id: string;
  library_id: string;
  filename: string;
  mime_type: string;
  status: string;
  error: string | null;
  created_at: string;
}

export interface VoiceProfile {
  id: string;
  name: string;
  language: string;
  is_verified: boolean;
  verification_score?: number | null;
  speaker_model?: string | null;
  created_at: string;
}

export interface SetupStatus {
  initialized: boolean;
  ollama_available: boolean;
  ollama_models: ProviderModel[];
  recommended_model: string | null;
}

export interface CatalogModel {
  id: string;
  name: string;
  runtime: string;
  adapter: string;
  model_id: string;
  stages: string[];
  size: number | null;
  recommended_stages: string[];
  provider_id: string | null;
  details: Record<string, unknown>;
}

export interface ModelStage {
  id: string;
  label: string;
  description: string;
  selected_id: string | null;
  resolved_id: string | null;
  recommended_id: string | null;
  models: CatalogModel[];
}

export interface ModelCatalog {
  stages: ModelStage[];
  scanned_at: number;
}

export interface RealtimeEvent {
  type: string;
  conversation_id?: string;
  generation_id?: string;
  state?: string;
  text?: string;
  raw_text?: string;
  delta?: string;
  message_id?: string;
  language?: string;
  model?: string;
  provider?: string;
  position?: number;
  sequence?: number;
  sample_rate?: number;
  byte_length?: number;
  confidence?: number;
  latency_ms?: number;
  turn_action?: "respond" | "wait" | "record" | "ignore";
  turn_confidence?: number;
  continuous?: boolean;
  reason?: string;
  count?: number;
  memory_status?: "active" | "pending";
  message?: string;
  speaker_label?: string;
  speaker_id?: string | null;
  capture_mode?: RoomCapture["capture_mode"] | null;
  capture_source?: string | null;
  overlap_separated?: boolean;
  created_at?: string;
  entry?: Message;
  backend?: string;
  revision?: number;
  alternatives?: Array<{
    text: string;
    raw_text?: string;
    backend: string;
    weight: number;
  }>;
  citations?: Array<{ index: number; filename: string; locator: string; library: string; message_id?: string }>;
}
