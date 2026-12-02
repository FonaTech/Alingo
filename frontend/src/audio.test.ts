import { afterEach, describe, expect, it, vi } from "vitest";
import { RealtimeAudio } from "./audio";

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  static readonly OPEN = 1;

  readyState = FakeWebSocket.OPEN;
  sent: string[] = [];
  binaryType = "";
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;

  constructor(public readonly url: string) {
    FakeWebSocket.instances.push(this);
  }

  close(): void {}
  send(message: string): void { this.sent.push(message); }

  receive(data: string | ArrayBuffer): void {
    this.onmessage?.({ data } as MessageEvent);
  }
}

class FakeAudioContext {
  static sourceCount = 0;
  static bufferLengths: number[] = [];

  state: AudioContextState = "running";
  currentTime = 0;
  destination = {} as AudioDestinationNode;

  async resume(): Promise<void> {}
  async close(): Promise<void> { this.state = "closed"; }

  createBuffer(_channels: number, length: number, sampleRate: number): AudioBuffer {
    FakeAudioContext.bufferLengths.push(length);
    return {
      duration: length / sampleRate,
      getChannelData: () => new Float32Array(length),
    } as unknown as AudioBuffer;
  }

  createBufferSource(): AudioBufferSourceNode {
    FakeAudioContext.sourceCount += 1;
    return {
      buffer: null,
      connect: vi.fn(),
      start: vi.fn(),
      stop: vi.fn(),
      onended: null,
    } as unknown as AudioBufferSourceNode;
  }
}

describe("RealtimeAudio output framing", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    FakeWebSocket.instances = [];
    FakeAudioContext.sourceCount = 0;
    FakeAudioContext.bufferLengths = [];
  });

  it("creates one audio node after all PCM fragments arrive", async () => {
    vi.stubGlobal("window", { location: { protocol: "http:", host: "127.0.0.1:8870" } });
    vi.stubGlobal("WebSocket", FakeWebSocket);
    vi.stubGlobal("AudioContext", FakeAudioContext);

    const states: string[] = [];
    const client = new RealtimeAudio(() => undefined, (state) => states.push(state));
    client.connect("conversation-id");
    const socket = FakeWebSocket.instances[0];

    socket.receive(JSON.stringify({
      type: "response.audio.started",
      byte_length: 12,
      sample_rate: 24000,
    }));
    socket.receive(new Uint8Array([1, 0, 2, 0]).buffer);
    socket.receive(new Uint8Array([3, 0, 4, 0]).buffer);
    expect(FakeAudioContext.sourceCount).toBe(0);

    socket.receive(new Uint8Array([5, 0, 6, 0]).buffer);
    await Promise.resolve();
    await Promise.resolve();

    expect(FakeAudioContext.sourceCount).toBe(1);
    expect(FakeAudioContext.bufferLengths).toEqual([6]);
    expect(states).toEqual(["connecting"]);
    expect(socket.sent.map((item) => JSON.parse(item))).toEqual([
      { type: "audio.playback", active: true },
    ]);
    socket.receive(JSON.stringify({ type: "input.speech_started" }));
    expect(JSON.parse(socket.sent.at(-1)!)).toEqual({ type: "audio.playback", active: false });
    await client.dispose();
  });

  it("keeps incoming audio frames aligned when playback is muted mid-packet", async () => {
    vi.stubGlobal("window", { location: { protocol: "http:", host: "127.0.0.1:8870" } });
    vi.stubGlobal("WebSocket", FakeWebSocket);
    vi.stubGlobal("AudioContext", FakeAudioContext);

    const states: string[] = [];
    const playing: boolean[] = [];
    const client = new RealtimeAudio(() => undefined, (state) => states.push(state), (value) => playing.push(value));
    client.connect("conversation-id");
    const socket = FakeWebSocket.instances[0];
    const start = JSON.stringify({ type: "response.audio.started", byte_length: 8, sample_rate: 24000 });
    const completed = JSON.stringify({ type: "response.audio.completed" });

    socket.receive(start);
    socket.receive(new Uint8Array([1, 0, 2, 0]).buffer);
    client.setPlaybackMuted(true);
    client.setPlaybackMuted(false);
    socket.receive(new Uint8Array([3, 0, 4, 0]).buffer);
    socket.receive(completed);
    await Promise.resolve();
    expect(FakeAudioContext.sourceCount).toBe(0);

    socket.receive(start);
    socket.receive(new Uint8Array([1, 0, 2, 0, 3, 0, 4, 0]).buffer);
    socket.receive(completed);
    await Promise.resolve();
    await Promise.resolve();
    expect(FakeAudioContext.sourceCount).toBe(1);
    expect(playing).toEqual([true]);
    expect(states).toEqual(["connecting"]);
    await client.dispose();
  });
});
