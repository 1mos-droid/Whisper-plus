// Browser-side meeting code, run in Node: the audio worklet's resampling and
// the uploader's retry logic. No browser needed.
//
//   node --test tests/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";
import ts from "typescript";

const here = dirname(fileURLToPath(import.meta.url));

/** Loads public/meet-capture.js with a stand-in AudioWorklet environment. */
function loadWorklet(rate) {
  let Cls = null;
  const ctx = {
    sampleRate: rate,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = { posted: [], postMessage(m) { this.posted.push(m); }, onmessage: null };
      }
    },
    registerProcessor: (_name, c) => (Cls = c),
    Float32Array, Float64Array, Int16Array, Math,
  };
  vm.runInNewContext(readFileSync(join(here, "../public/meet-capture.js"), "utf8"), ctx);
  return Cls;
}

function run(rate, channels, seconds, freq = 440) {
  const Cls = loadWorklet(rate);
  const p = new Cls({ processorOptions: { channels } });
  const block = 128;
  const n = Math.round(rate * seconds);
  for (let k = 0; k < n; k += block) {
    const inputs = [];
    for (let c = 0; c < channels; c++) {
      const x = new Float32Array(block);
      // channel 0: a tone; channel 1: silence
      if (c === 0) for (let i = 0; i < block; i++) x[i] = 0.5 * Math.sin((2 * Math.PI * freq * (k + i)) / rate);
      inputs.push([x]);
    }
    p.process(inputs);
  }
  const pcm = p.port.posted.flatMap((m) => Array.from(m.pcm));
  return { pcm, posted: p.port.posted, p };
}

test("48 kHz becomes 16 kHz samples, about 8 messages a second", () => {
  const { pcm, posted } = run(48000, 1, 2);
  // the last ~128 ms waits for the next message
  assert.ok(pcm.length <= 32000 && pcm.length > 32000 - 2100, `got ${pcm.length} samples`);
  assert.ok(posted.length >= 14 && posted.length <= 17, `${posted.length} messages`);
  const peak = Math.max(...pcm.map(Math.abs)) / 32767;
  assert.ok(peak > 0.45 && peak <= 0.51, `peak ${peak}`);
});

test("16 kHz passes through unchanged in length", () => {
  const { pcm, p } = run(16000, 1, 1);
  assert.equal(pcm.length + p.out.length, 16000);
});

test("44.1 kHz keeps the right speed", () => {
  const { pcm, p } = run(44100, 1, 3);
  const fed = Math.ceil((44100 * 3) / 128) * 128; // whole blocks
  const want = (fed * 16000) / 44100;
  assert.ok(Math.abs(pcm.length + p.out.length - want) < 2, `got ${pcm.length + p.out.length}, want ${want}`);
});

test("two sources are interleaved, each in its own channel, with levels", () => {
  const { pcm, posted } = run(48000, 2, 1);
  assert.equal(pcm.length % 2, 0);
  const left = pcm.filter((_, i) => i % 2 === 0);
  const right = pcm.filter((_, i) => i % 2 === 1);
  assert.ok(Math.max(...left.map(Math.abs)) > 10000);
  assert.equal(Math.max(...right.map(Math.abs)), 0);
  const lv = posted[posted.length - 1].levels;
  assert.equal(lv.length, 2);
  assert.ok(lv[0] > 0.3 && lv[1] === 0);
});

test("paused: levels still flow, no samples are sent", () => {
  const Cls = loadWorklet(48000);
  const p = new Cls({ processorOptions: { channels: 1 } });
  p.port.onmessage({ data: { paused: true } });
  for (let k = 0; k < 48000; k += 128) p.process([[new Float32Array(128).fill(0.2)]]);
  assert.ok(p.port.posted.length > 5);
  assert.equal(p.port.posted.reduce((n, m) => n + m.pcm.length, 0), 0);
  assert.ok(p.port.posted[0].levels[0] > 0.19);
});

// ---------------------------------------------------------------- uploader

async function loadUploader() {
  const src = readFileSync(join(here, "../lib/uploader.ts"), "utf8");
  const js = ts.transpileModule(src, { compilerOptions: { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 } }).outputText;
  return (await import("data:text/javascript," + encodeURIComponent(js))).Uploader;
}

/** A fake server: stores bytes by offset like internal/meet.Append. */
function fakeServer({ failFirst = 0, loseReplyOnce = false } = {}) {
  const state = { data: [], calls: 0, fails: failFirst, lose: loseReplyOnce };
  globalThis.fetch = async (url, init) => {
    state.calls++;
    if (state.fails > 0) {
      state.fails--;
      throw new TypeError("network down");
    }
    const offset = Number(new URL(url, "http://x").searchParams.get("offset"));
    const body = Array.from(init.body);
    const size = state.data.length;
    const json = (code, obj) => ({ ok: code < 300, status: code, json: async () => obj });
    if (offset === size) {
      state.data.push(...body);
      if (state.lose) {
        state.lose = false;
        throw new TypeError("reply lost");
      }
      return json(200, { bytes: state.data.length });
    }
    if (offset + body.length <= size) return json(200, { bytes: size });
    return json(409, { error: "offset mismatch", bytes: size });
  };
  return state;
}

const piece = (v, n = 4) => new Uint8Array(n).fill(v);

test("every byte arrives once, in order", async () => {
  const Uploader = await loadUploader();
  const srv = fakeServer();
  const u = new Uploader("m1", 0, 32000);
  for (let i = 1; i <= 20; i++) u.push(piece(i));
  assert.ok(await u.flush(5000));
  assert.equal(srv.data.length, 80);
  assert.deepEqual(srv.data.slice(0, 8), [1, 1, 1, 1, 2, 2, 2, 2]);
});

test("an outage keeps the audio and sends it when the server is back", async () => {
  const Uploader = await loadUploader();
  const srv = fakeServer({ failFirst: 2 });
  const u = new Uploader("m1", 0, 32000);
  let sawFailing = false;
  u.onChange = () => (sawFailing ||= u.failing);
  u.push(piece(7));
  u.push(piece(8));
  assert.ok(await u.flush(10000));
  assert.ok(sawFailing);
  assert.deepEqual(srv.data, [7, 7, 7, 7, 8, 8, 8, 8]);
  assert.equal(u.waitingSeconds, 0);
});

test("a lost reply doesn't store a piece twice", async () => {
  const Uploader = await loadUploader();
  const srv = fakeServer({ loseReplyOnce: true });
  const u = new Uploader("m1", 0, 32000);
  u.push(piece(5));
  assert.ok(await u.flush(10000));
  u.push(piece(6));
  assert.ok(await u.flush(10000));
  assert.deepEqual(srv.data, [5, 5, 5, 5, 6, 6, 6, 6]);
});

test("resuming in a new tab continues after what the server has", async () => {
  const Uploader = await loadUploader();
  const srv = fakeServer();
  srv.data.push(...piece(1, 8));
  const u = new Uploader("m1", 8, 32000); // the meeting's size when this tab started
  u.push(piece(2));
  assert.ok(await u.flush(5000));
  assert.deepEqual(srv.data, [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]);
});
