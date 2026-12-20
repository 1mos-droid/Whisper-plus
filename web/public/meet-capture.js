// AudioWorklet for live meetings: turns the microphone and/or the call's
// audio into 16 kHz, 16-bit samples for the server, and reports loudness
// for the level meters.
//
// Inputs: one per source (input 0 = first channel, input 1 = second).
// Each input is mixed to mono. If the AudioContext doesn't run at 16 kHz
// (Firefox can't), we resample here: the page puts a low-pass filter in
// front of this node, so taking evenly spaced samples doesn't alias.
//
// Posts {pcm: Int16Array (interleaved), levels: [rms per channel]} about
// every 128 ms, and accepts {paused: bool}.

const TARGET = 16000;

class MeetCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.channels = (options.processorOptions && options.processorOptions.channels) || 1;
    this.ratio = sampleRate / TARGET; // input samples per output sample
    this.pos = 0; // fractional read position into the current block
    this.prev = new Float32Array(this.channels); // last sample of the previous block, per channel
    this.out = []; // interleaved int16 values waiting to be posted
    this.sum = new Float64Array(this.channels);
    this.count = 0;
    this.paused = false;
    this.port.onmessage = (e) => {
      if (typeof e.data.paused === "boolean") this.paused = e.data.paused;
    };
  }

  static mono(input, n) {
    // average the channels of one input; silence if the input is gone
    const out = new Float32Array(n);
    if (!input || input.length === 0) return out;
    for (const ch of input) for (let i = 0; i < n; i++) out[i] += ch[i];
    if (input.length > 1) for (let i = 0; i < n; i++) out[i] /= input.length;
    return out;
  }

  process(inputs) {
    const n = (inputs[0] && inputs[0][0] && inputs[0][0].length) || 128;
    const src = [];
    for (let c = 0; c < this.channels; c++) src.push(MeetCapture.mono(inputs[c], n));
    for (let c = 0; c < this.channels; c++) {
      const s = src[c];
      for (let i = 0; i < n; i++) this.sum[c] += s[i] * s[i];
    }
    this.count += n;

    if (!this.paused) {
      // linear interpolation between neighbours, block by block
      let p = this.pos;
      while (p < n) {
        const i = Math.floor(p);
        const f = p - i;
        for (let c = 0; c < this.channels; c++) {
          const a = i === 0 ? this.prev[c] : src[c][i - 1];
          const b = src[c][i];
          let v = a + (b - a) * f;
          v = v < -1 ? -1 : v > 1 ? 1 : v;
          this.out.push(v < 0 ? v * 0x8000 : v * 0x7fff);
        }
        p += this.ratio;
      }
      this.pos = p - n;
    }
    for (let c = 0; c < this.channels; c++) this.prev[c] = src[c][n - 1];

    if (this.count >= sampleRate * 0.128) {
      const levels = [];
      for (let c = 0; c < this.channels; c++) {
        levels.push(Math.sqrt(this.sum[c] / this.count));
        this.sum[c] = 0;
      }
      this.count = 0;
      const pcm = Int16Array.from(this.out);
      this.out = [];
      this.port.postMessage({ pcm, levels }, [pcm.buffer]);
    }
    return true;
  }
}

registerProcessor("meet-capture", MeetCapture);
