import type { RealtimeEvent, RoomCapture } from "./types";

export type ConnectionState = "connecting" | "open" | "closed" | "error";

export class RealtimeAudio {
  private static readonly MAX_AUDIO_BYTES = 64 * 1024 * 1024;

  private socket: WebSocket | null = null;
  private context: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private processor: AudioWorkletNode | null = null;
  private monitorGain: GainNode | null = null;
  private playAt = 0;
  private recording = false;
  private starting = false;
  private playbackMuted = false;
  private sources = new Set<AudioBufferSourceNode>();
  private pendingAudio: {
    chunks: Uint8Array[];
    expectedBytes: number;
    receivedBytes: number;
    sampleRate: number;
    discard: boolean;
  } | null = null;
  private playbackChain: Promise<void> = Promise.resolve();
  private playbackEpoch = 0;
  private onEvent: (event: RealtimeEvent) => void;
  private onState: (state: ConnectionState) => void;
  private onPlayback: (playing: boolean) => void;

  constructor(
    onEvent: (event: RealtimeEvent) => void,
    onState: (state: ConnectionState) => void,
    onPlayback: (playing: boolean) => void = () => undefined,
  ) {
    this.onEvent = onEvent;
    this.onState = onState;
    this.onPlayback = onPlayback;
  }

  connect(conversationId: string): void {
    this.disconnect();
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    this.socket = new WebSocket(`${protocol}//${window.location.host}/api/v1/realtime/${conversationId}`);
    this.socket.binaryType = "arraybuffer";
    this.onState("connecting");
    this.socket.onopen = () => this.onState("open");
    this.socket.onclose = () => {
      this.releaseMicrophone();
      this.recording = false;
      this.stopPlayback();
      this.onState("closed");
    };
    this.socket.onerror = () => this.onState("error");
    this.socket.onmessage = (message) => {
      if (typeof message.data === "string") {
        let event: RealtimeEvent;
        try {
          event = JSON.parse(message.data) as RealtimeEvent;
        } catch {
          this.onState("error");
          return;
        }
        if (event.type === "response.audio.started") this.beginAudio(event);
        if (event.type === "response.audio.completed") this.completeAudio();
        if (event.type === "response.cancelled" || event.type === "input.speech_started") {
          this.stopPlayback();
        }
        this.onEvent(event);
      } else {
        this.acceptAudioChunk(message.data as ArrayBuffer);
      }
    };
  }

  disconnect(): void {
    this.stopRecording(false).catch(() => undefined);
    this.stopPlayback();
    if (this.socket) {
      this.socket.onopen = null;
      this.socket.onclose = null;
      this.socket.onerror = null;
      this.socket.onmessage = null;
      this.socket.close();
    }
    this.socket = null;
  }

  async dispose(): Promise<void> {
    this.disconnect();
    const context = this.context;
    this.context = null;
    if (context && context.state !== "closed") await context.close();
  }

  sendText(text: string): boolean {
    if (!this.sendEvent({ type: "text.send", text })) return false;
    this.stopPlayback(true);
    if (!this.playbackMuted) this.preparePlayback();
    return true;
  }

  cancel(): void {
    this.stopPlayback(true);
    this.sendEvent({ type: "response.cancel" });
  }

  setPlaybackMuted(muted: boolean): void {
    if (this.playbackMuted === muted) return;
    this.playbackMuted = muted;
    if (muted) this.stopPlayback(true);
    else this.preparePlayback();
  }

  private preparePlayback(): void {
    try {
      this.context ??= new AudioContext();
      void this.context.resume().catch(() => undefined);
    } catch {
      // A browser without Web Audio can still send text.
    }
  }

  async startRecording(capture?: RoomCapture): Promise<void> {
    const socket = this.socket;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      throw new Error("实时通道尚未连接");
    }
    if (this.recording || this.starting) return;
    this.starting = true;
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("当前浏览器不支持麦克风录音");
      }
      this.cancel();
      const context = this.context ??= new AudioContext();
      await context.resume();
      await context.audioWorklet.addModule("/pcm-worklet.js");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      if (socket !== this.socket || socket.readyState !== WebSocket.OPEN) {
        stream.getTracks().forEach((track) => track.stop());
        throw new Error("麦克风就绪前实时通道已断开");
      }
      this.stream = stream;
      this.source = context.createMediaStreamSource(this.stream);
      this.processor = new AudioWorkletNode(context, "pcm-processor");
      this.monitorGain = context.createGain();
      this.monitorGain.gain.value = 0;
      this.source
        .connect(this.processor)
        .connect(this.monitorGain)
        .connect(context.destination);
      this.sendEvent({ type: "audio.start", sample_rate: 16000, continuous: true, ...capture });
      this.processor.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
        if (!this.recording || socket.readyState !== WebSocket.OPEN) return;
        try {
          socket.send(event.data);
        } catch {
          this.onState("error");
        }
      };
      this.recording = true;
    } catch (reason) {
      this.releaseMicrophone();
      throw reason;
    } finally {
      this.starting = false;
    }
  }

  async stopRecording(commit = true): Promise<void> {
    if (!this.recording) return;
    this.releaseMicrophone();
    this.recording = false;
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.sendEvent({ type: "audio.stop", commit });
    }
  }

  private sendEvent(event: Record<string, unknown>): boolean {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return false;
    try {
      this.socket.send(JSON.stringify(event));
      return true;
    } catch {
      this.onState("error");
      return false;
    }
  }

  private releaseMicrophone(): void {
    if (this.processor) this.processor.port.onmessage = null;
    this.processor?.disconnect();
    this.source?.disconnect();
    this.monitorGain?.disconnect();
    this.stream?.getTracks().forEach((track) => track.stop());
    this.processor = null;
    this.source = null;
    this.monitorGain = null;
    this.stream = null;
  }

  private beginAudio(event: RealtimeEvent): void {
    const expectedBytes = Number(event.byte_length);
    const sampleRate = Number(event.sample_rate);
    if (
      !Number.isSafeInteger(expectedBytes)
      || expectedBytes <= 0
      || expectedBytes > RealtimeAudio.MAX_AUDIO_BYTES
      || expectedBytes % 2 !== 0
      || !Number.isFinite(sampleRate)
      || sampleRate < 8000
      || sampleRate > 96000
    ) {
      this.pendingAudio = null;
      this.onState("error");
      return;
    }
    this.pendingAudio = {
      chunks: [],
      expectedBytes,
      receivedBytes: 0,
      sampleRate,
      discard: this.playbackMuted,
    };
  }

  private acceptAudioChunk(buffer: ArrayBuffer): void {
    const pending = this.pendingAudio;
    if (!pending || !(buffer instanceof ArrayBuffer)) {
      this.onState("error");
      return;
    }
    const chunk = new Uint8Array(buffer);
    if (pending.receivedBytes + chunk.byteLength > pending.expectedBytes) {
      this.pendingAudio = null;
      this.onState("error");
      return;
    }
    if (!pending.discard) pending.chunks.push(chunk);
    pending.receivedBytes += chunk.byteLength;
    if (pending.receivedBytes !== pending.expectedBytes) return;

    this.pendingAudio = null;
    if (pending.discard) return;
    const pcm = new Uint8Array(pending.expectedBytes);
    let offset = 0;
    for (const part of pending.chunks) {
      pcm.set(part, offset);
      offset += part.byteLength;
    }
    const sampleRate = pending.sampleRate;
    this.enqueuePCM(pcm.buffer, sampleRate);
  }

  private completeAudio(): void {
    if (!this.pendingAudio) return;
    this.pendingAudio = null;
    this.onState("error");
  }

  private enqueuePCM(buffer: ArrayBuffer, sampleRate: number): void {
    const epoch = this.playbackEpoch;
    this.playbackChain = this.playbackChain
      .then(() => this.playPCM(buffer, sampleRate, epoch))
      .catch(() => this.onEvent({ type: "playback.error" }));
  }

  private async playPCM(buffer: ArrayBuffer, sampleRate: number, epoch: number): Promise<void> {
    if (epoch !== this.playbackEpoch) return;
    this.context ??= new AudioContext();
    await this.context.resume();
    if (epoch !== this.playbackEpoch) return;
    const samples = new Int16Array(buffer);
    const audioBuffer = this.context.createBuffer(1, samples.length, sampleRate);
    const channel = audioBuffer.getChannelData(0);
    for (let index = 0; index < samples.length; index += 1) channel[index] = samples[index] / 0x8000;
    const source = this.context.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(this.context.destination);
    this.playAt = Math.max(this.context.currentTime + 0.025, this.playAt);
    source.start(this.playAt);
    this.playAt += audioBuffer.duration;
    if (this.sources.size === 0) this.reportPlayback(true);
    this.sources.add(source);
    source.onended = () => {
      if (this.sources.delete(source) && this.sources.size === 0) {
        this.reportPlayback(false);
      }
    };
  }

  private reportPlayback(playing: boolean): void {
    this.sendEvent({ type: "audio.playback", active: playing });
    this.onPlayback(playing);
  }

  stopPlayback(preserveIncoming = false): void {
    this.playbackEpoch += 1;
    if (preserveIncoming && this.pendingAudio) {
      this.pendingAudio.discard = true;
      this.pendingAudio.chunks = [];
    } else {
      this.pendingAudio = null;
    }
    this.playbackChain = Promise.resolve();
    const wasPlaying = this.sources.size > 0;
    for (const source of this.sources) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // A source that ended between scheduling and cancellation needs no action.
      }
    }
    this.sources.clear();
    if (wasPlaying) this.reportPlayback(false);
    if (this.context) this.playAt = this.context.currentTime;
  }
}
