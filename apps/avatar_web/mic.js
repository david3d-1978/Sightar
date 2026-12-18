class CaptureSpeech extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Float32Array(Math.round(sampleRate * 0.02));
    this.ref = new Float32Array(this.block.length);
    this.pos = 0;
  }
  process(inputs) {
    const samples = inputs[0]?.[0];
    if (samples)
      for (let i = 0; i < samples.length; i++) {
        this.ref[this.pos] = inputs[1]?.[0]?.[i] ?? 0;
        this.block[this.pos++] = samples[i];
        if (this.pos === this.block.length) {
          this.port.postMessage([this.block, this.ref]);
          this.pos = 0;
        }
      }
    return true;
  }
}
registerProcessor("capture-speech", CaptureSpeech);
