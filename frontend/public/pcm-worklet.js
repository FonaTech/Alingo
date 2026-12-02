const OUTPUT_RATE = 16000;
const FRAME_SAMPLES = 320;

class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.remainingWeight = sampleRate;
    this.weightedSum = 0;
    this.frame = new Int16Array(FRAME_SAMPLES);
    this.frameOffset = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;

    for (const sample of channel) {
      let weight = OUTPUT_RATE;
      // Keep the fractional sample phase across render quanta and packets.
      while (weight > 0) {
        const consumed = Math.min(weight, this.remainingWeight);
        this.weightedSum += sample * consumed;
        this.remainingWeight -= consumed;
        weight -= consumed;
        if (this.remainingWeight > 0) continue;

        const value = this.weightedSum / sampleRate;
        this.frame[this.frameOffset++] = Math.max(-1, Math.min(1, value)) * 0x7fff;
        this.remainingWeight = sampleRate;
        this.weightedSum = 0;
        if (this.frameOffset === FRAME_SAMPLES) {
          this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
          this.frame = new Int16Array(FRAME_SAMPLES);
          this.frameOffset = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-processor", PCMProcessor);
