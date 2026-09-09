// AudioWorklet processor: captures mic audio in a dedicated thread,
// resamples to 16kHz, and posts 1-second chunks to the main thread.
// Falls back to ScriptProcessorNode on browsers without AudioWorklet.
class AurisProcessor extends AudioProcessor {
  constructor(options) {
    super();
    this.targetRate = 16000;
    this.buffer = [];     // accumulated resampled samples
    this.chunkSize = 15600; // ~0.975s at 16kHz (YAMNet window)
    this.hopSize = 7800;    // 50% overlap
    this.lastEmitted = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input[0].length === 0) return true;
    const channel = input[0];
    const nativeRate = sampleRate; // AudioWorkletGlobalScope sampleRate
    // resample nativeRate -> 16k (linear interpolation, fine for log-mel features)
    const ratio = this.targetRate / nativeRate;
    const outLen = Math.floor(channel.length * ratio);
    const resampled = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const srcIdx = i / ratio;
      const idx0 = Math.floor(srcIdx);
      const idx1 = Math.min(idx0 + 1, channel.length - 1);
      const frac = srcIdx - idx0;
      resampled[i] = channel[idx0] * (1 - frac) + channel[idx1] * frac;
    }
    // append
    for (let i = 0; i < resampled.length; i++) this.buffer.push(resampled[i]);
    // emit windows when enough samples accumulated
    while (this.buffer.length >= this.chunkSize) {
      const win = new Float32Array(this.chunkSize);
      for (let i = 0; i < this.chunkSize; i++) win[i] = this.buffer[i];
      // keep hopSize overlap for next window
      this.buffer = this.buffer.slice(this.hopSize);
      this.port.postMessage(win, [win.buffer]);
    }
    return true;
  }
}

registerProcessor('auris-processor', AurisProcessor);
