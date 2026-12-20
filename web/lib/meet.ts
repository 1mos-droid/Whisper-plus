"use client";

// Live meetings in the browser: capturing audio, sending it to the server
// without losing any, and following the transcript as it is written.

import { useEffect, useReducer, useRef, useSyncExternalStore } from "react";
import { ApiError } from "./api";

// ------------------------------------------------------------------ types (mirror internal/meet and internal/llm)

export type MeetingMode = "room" | "call";
export type MeetingStatus = "live" | "finishing" | "done";

export interface MeetingNote {
  id: number;
  kind: "note" | "mark";
  at: number;
  text: string;
}

export interface Meeting {
  id: string;
  title: string;
  title_auto: boolean;
  mode: MeetingMode;
  channels: number;
  channel_labels: string[];
  language: string;
  glossary?: string;
  model: string;
  status: MeetingStatus;
  notes: MeetingNote[];
  paused: boolean;
  created_at: string;
  updated_at: string;
  ended_at?: string;
  job_id?: string;
  summary_state?: "" | "waiting" | "running" | "done" | "failed" | "off";
  summary_detail?: string;
  summary_source?: "live" | "full";
  error?: string;
  seconds: number;
  bytes: number;
  job?: { id: string; status: string; progress: { stage: string; fraction: number; detail: string }; error?: string };
}

export interface LiveWord {
  s: number;
  e: number;
  t: string;
  c?: number;
}

export interface Segment {
  id: number;
  start: number;
  end: number;
  text: string;
  speaker?: string;
  approx?: boolean;
  words?: LiveWord[];
}

export interface PartialLine {
  text?: string;
  start?: number;
}

export interface LiveStatus {
  state: "loading" | "live" | "done" | "error";
  error?: string;
  heard_s: number;
  transcribed_s: number;
  available_s: number;
  behind_s: number;
  at: number;
}

export interface NoteItem {
  text: string;
  at?: number;
}
export interface ActionItem {
  task: string;
  owner?: string;
  due?: string;
  at?: number;
}
export interface Topic {
  title: string;
  summary: string;
  at?: number;
}
export interface Notes {
  title: string;
  overview: string;
  topics: Topic[];
  decisions: NoteItem[];
  actions: ActionItem[];
  key_points: NoteItem[];
  questions: NoteItem[];
  model?: string;
  provider?: string;
  source?: "live" | "full";
  parts?: number;
  words?: number;
  generated_at: string;
}

export interface LiveNotes {
  parts: { from_id: number; to_id: number; summary: Notes; at: string }[];
  error?: string;
}

export interface MeetingDetail extends Meeting {
  segments: Segment[];
  partial: PartialLine;
  live?: LiveStatus;
  live_notes: LiveNotes;
  summary: Notes | null;
  cursor: number;
  /** The full transcript with speaker labels, once the after-meeting run is done. */
  full_segments?: Segment[];
}

export interface NoteSettings {
  provider: "" | "groq" | "ollama" | "openai" | "off";
  url: string;
  model: string;
  key_set: boolean;
  key_from_env: boolean;
  chunk_chars: number;
  live_notes: boolean;
  ready: boolean;
  problem?: string;
}

// ------------------------------------------------------------------ api

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { cache: "no-store", ...init });
  } catch {
    throw new ApiError("Can't reach the whisper+ server. Is it running?", 0);
  }
  const text = await res.text();
  let data: unknown;
  try {
    data = text ? JSON.parse(text) : undefined;
  } catch {
    /* not JSON */
  }
  if (!res.ok) {
    throw new ApiError((data as { error?: string } | undefined)?.error || `Request failed (${res.status})`, res.status);
  }
  return data as T;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const meetApi = {
  list: () => request<{ meetings: Meeting[] }>("/api/meetings"),
  get: (id: string) => request<MeetingDetail>(`/api/meetings/${id}`),
  create: (body: { title?: string; mode: MeetingMode; channels: number; language?: string; glossary?: string; model?: string }) =>
    request<Meeting>("/api/meetings", json("POST", body)),
  rename: (id: string, title: string) => request<Meeting>(`/api/meetings/${id}`, json("PATCH", { title })),
  setPaused: (id: string, paused: boolean) => request<Meeting>(`/api/meetings/${id}`, json("PATCH", { paused })),
  end: (id: string) => request<Meeting>(`/api/meetings/${id}/end`, json("POST")),
  remove: (id: string) => request<{ deleted: string }>(`/api/meetings/${id}`, json("DELETE")),
  addNote: (id: string, kind: "note" | "mark", at: number, text = "") =>
    request<{ note: MeetingNote; notes: MeetingNote[] }>(`/api/meetings/${id}/notes`, json("POST", { kind, at, text })),
  removeNote: (id: string, noteId: number) =>
    request<{ notes: MeetingNote[] }>(`/api/meetings/${id}/notes?id=${noteId}`, json("DELETE")),
  rewrite: (id: string) => request<Meeting>(`/api/meetings/${id}/rewrite`, json("POST")),
  noteSettings: () => request<NoteSettings>("/api/settings/notes"),
  saveNoteSettings: (s: Partial<Record<string, unknown>> & { clear_key?: boolean }) =>
    request<NoteSettings>("/api/settings/notes", json("PUT", s)),
  testNoteSettings: () =>
    request<{ ok: boolean; error?: string; models?: string[]; models_error?: string; seconds?: number }>(
      "/api/settings/notes/test",
      json("POST"),
    ),
};

export const audioUrl = (id: string, download = false) => `/api/meetings/${id}/audio${download ? "?download=1" : ""}`;
export const exportUrl = (id: string, format: "md" | "txt", download = true) =>
  `/api/meetings/${id}/export?format=${format}${download ? "&download=1" : ""}`;

export { Uploader } from "./uploader";
import { Uploader } from "./uploader";

// ------------------------------------------------------------------ capturing

export interface CaptureOptions {
  mode: MeetingMode;
  /** Microphone to use ("" = the default). */
  micId: string;
  /** Online calls: record your microphone too, as a second channel. */
  withMic: boolean;
}

export class CaptureError extends Error {}

/** Asks for the call's audio. Must be called straight from a click. */
export async function pickCallAudio(): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getDisplayMedia) {
    throw new CaptureError("This browser can't share another tab's sound. Use Chrome, Edge or Brave on a computer.");
  }
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: true, // Chrome only offers tab audio along with a picture
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      // hints Chrome understands; other browsers ignore them
      ...({ systemAudio: "include", selfBrowserSurface: "exclude", surfaceSwitching: "include" } as object),
    } as DisplayMediaStreamOptions);
  } catch (e) {
    const name = (e as DOMException).name;
    if (name === "NotAllowedError") throw new CaptureError("Sharing was cancelled, so nothing is being recorded.");
    throw new CaptureError(`The browser couldn't share the call: ${(e as Error).message}`);
  }
  if (stream.getAudioTracks().length === 0) {
    stream.getTracks().forEach((t) => t.stop());
    throw new CaptureError(
      "No sound came with that share. Choose the tab your call is in and turn on “Share tab audio”, then try again.",
    );
  }
  // we only need the sound: stop sending pictures to the page
  stream.getVideoTracks().forEach((t) => (t.enabled = false));
  return stream;
}

export async function openMic(micId: string, mode: MeetingMode): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new CaptureError(
      "The microphone isn't available here. Open the app at http://127.0.0.1:3000 or over https: browsers only allow microphones on secure pages.",
    );
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: micId ? { exact: micId } : undefined,
        channelCount: 1,
        // In a call your speakers play the other side, so cancel that echo.
        // In a room there is no echo to cancel, and cancelling can dull far voices.
        echoCancellation: mode === "call",
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (e) {
    const name = (e as DOMException).name;
    if (name === "NotAllowedError")
      throw new CaptureError("The browser blocked the microphone. Allow it from the address bar, then try again.");
    if (name === "NotFoundError" || name === "OverconstrainedError")
      throw new CaptureError("That microphone isn't connected. Pick another one.");
    throw new CaptureError(`The microphone couldn't start: ${(e as Error).message}`);
  }
}

/** Mixes the sources down to 16 kHz samples, one channel per source. */
export class Capture {
  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private streams: MediaStream[] = [];
  levels: number[] = [];
  channels: number;
  onPCM: (pcm: Int16Array) => void = () => {};
  onLevels: (levels: number[]) => void = () => {};
  /** A source stopped by itself (e.g. "Stop sharing" in Chrome's bar). */
  onSourceEnded: (which: number) => void = () => {};

  constructor(streams: MediaStream[]) {
    this.streams = streams;
    this.channels = streams.length;
  }

  async start() {
    let ctx: AudioContext;
    try {
      ctx = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
    } catch {
      ctx = new AudioContext({ latencyHint: "interactive" });
    }
    try {
      await ctx.audioWorklet.addModule("/meet-capture.js");
    } catch (e) {
      await ctx.close();
      throw new CaptureError(`Audio processing couldn't start: ${(e as Error).message}`);
    }
    const node = new AudioWorkletNode(ctx, "meet-capture", {
      numberOfInputs: this.channels,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { channels: this.channels },
    });
    this.streams.forEach((s, i) => {
      let src: AudioNode;
      try {
        src = ctx.createMediaStreamSource(s);
      } catch {
        // Firefox refuses a stream at another sample rate than the context
        throw new CaptureError("This browser can't resample the audio. Please use Chrome, Edge or Firefox's latest version.");
      }
      if (ctx.sampleRate !== 16000) {
        // keep only what 16 kHz can carry, so resampling doesn't alias
        let prev: AudioNode = src;
        for (let k = 0; k < 2; k++) {
          const lp = ctx.createBiquadFilter();
          lp.type = "lowpass";
          lp.frequency.value = 7200;
          lp.Q.value = 0.707;
          prev.connect(lp);
          prev = lp;
        }
        src = prev;
      }
      src.connect(node, 0, i);
      s.getAudioTracks().forEach((t) => t.addEventListener("ended", () => this.onSourceEnded(i)));
    });
    // the worklet only runs while connected to the output; play nothing
    const mute = ctx.createGain();
    mute.gain.value = 0;
    node.connect(mute).connect(ctx.destination);
    node.port.onmessage = (e: MessageEvent<{ pcm: Int16Array; levels: number[] }>) => {
      this.levels = e.data.levels;
      this.onLevels(e.data.levels);
      if (e.data.pcm.length) this.onPCM(e.data.pcm);
    };
    if (ctx.state === "suspended") await ctx.resume();
    this.ctx = ctx;
    this.node = node;
  }

  setPaused(paused: boolean) {
    this.node?.port.postMessage({ paused });
  }

  async stop() {
    this.streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
    this.node?.disconnect();
    await this.ctx?.close().catch(() => {});
    this.ctx = null;
    this.node = null;
  }
}

// ------------------------------------------------------------------ the session

/** The recording running in this tab. It lives outside React so moving
 *  between pages never stops it. */
export interface Session {
  meetingId: string;
  startedAt: number; // performance.now() when this tab began sending
  offsetSeconds: number; // audio the meeting already had when this tab began
  capture: Capture;
  uploader: Uploader;
  paused: boolean;
  sourceLost: string | null; // why a source stopped, if it did
  levels: number[];
  wakeLock: WakeLockSentinel | null;
}

let session: Session | null = null;
let version = 0;
const listeners = new Set<() => void>();
const emit = () => {
  version++;
  listeners.forEach((f) => f());
};

export function subscribeSession(f: () => void) {
  listeners.add(f);
  return () => listeners.delete(f);
}
export const getSession = () => session;

/** The session, re-rendering the caller whenever it changes (not on every level). */
export function useSession(): Session | null {
  useSyncExternalStore(subscribeSession, () => version, () => 0);
  return session;
}

/** Re-renders the caller about 8 times a second while recording, for the meters. */
export function useLevels(): number[] {
  const [, bump] = useReducer((n: number) => n + 1, 0);
  useEffect(() => {
    const t = setInterval(() => session && bump(), 125);
    return () => clearInterval(t);
  }, []);
  return session?.levels ?? [];
}

async function keepAwake(s: Session) {
  try {
    s.wakeLock = (await navigator.wakeLock?.request("screen")) ?? null;
  } catch {
    s.wakeLock = null;
  }
}

/** Starts recording into an existing meeting from this tab. */
export async function startSession(meeting: Meeting, streams: MediaStream[]): Promise<Session> {
  if (session) throw new CaptureError("This tab is already recording a meeting.");
  const capture = new Capture(streams);
  const channels = Math.max(1, meeting.channels);
  const uploader = new Uploader(meeting.id, meeting.bytes, 16000 * 2 * channels);
  const s: Session = {
    meetingId: meeting.id,
    startedAt: performance.now(),
    offsetSeconds: meeting.seconds,
    capture,
    uploader,
    paused: false,
    sourceLost: null,
    levels: [],
    wakeLock: null,
  };
  capture.onPCM = (pcm) => {
    if (pcm.length % channels !== 0) return; // never happens: the worklet writes whole frames
    uploader.push(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength));
  };
  capture.onLevels = (lv) => {
    s.levels = lv;
  };
  capture.onSourceEnded = (which) => {
    s.sourceLost =
      meeting.mode === "call" && which === streams.length - 1 && channels > 0
        ? "Sharing the call stopped, so the call's sound is no longer recorded."
        : "The microphone stopped.";
    emit();
  };
  uploader.onChange = emit;
  await capture.start();
  session = s;
  void keepAwake(s);
  // a screen lock is dropped when the tab is hidden; take it back on return
  document.addEventListener("visibilitychange", onVisible);
  window.addEventListener("beforeunload", onUnload);
  emit();
  return s;
}

function onVisible() {
  if (session && document.visibilityState === "visible" && !session.wakeLock) void keepAwake(session);
}

function onUnload(e: BeforeUnloadEvent) {
  if (!session) return;
  e.preventDefault();
  e.returnValue = "";
}

export function setSessionPaused(paused: boolean) {
  if (!session) return;
  session.paused = paused;
  session.capture.setPaused(paused);
  emit();
}

/** Stops recording in this tab, after sending every sample recorded. */
export async function stopSession(): Promise<boolean> {
  const s = session;
  if (!s) return true;
  await s.capture.stop();
  const ok = await s.uploader.flush();
  s.uploader.stop();
  await s.wakeLock?.release().catch(() => {});
  session = null;
  document.removeEventListener("visibilitychange", onVisible);
  window.removeEventListener("beforeunload", onUnload);
  emit();
  return ok;
}

/** Seconds into the meeting right now, by this tab's clock. */
export function sessionNow(s: Session): number {
  return s.offsetSeconds + (performance.now() - s.startedAt) / 1000;
}

// ------------------------------------------------------------------ following a meeting

interface StreamState {
  meeting: MeetingDetail | null;
  connected: boolean;
  missing: boolean;
}

type StreamAction =
  | { type: "snapshot"; d: MeetingDetail }
  | { type: "segments"; segments: Segment[]; cursor: number; reset?: boolean }
  | { type: "partial"; p: PartialLine }
  | { type: "live"; s: LiveStatus }
  | { type: "meeting"; m: Meeting }
  | { type: "summary"; s: Notes }
  | { type: "notes"; n: LiveNotes }
  | { type: "connected"; v: boolean }
  | { type: "missing" }
  | { type: "patch"; m: Partial<MeetingDetail> };

function reduce(s: StreamState, a: StreamAction): StreamState {
  const m = s.meeting;
  switch (a.type) {
    case "snapshot":
      return { ...s, meeting: a.d, connected: true };
    case "connected":
      return { ...s, connected: a.v };
    case "missing":
      return { ...s, missing: true };
  }
  if (!m) return s;
  switch (a.type) {
    case "segments": {
      if (a.reset) return { ...s, meeting: { ...m, segments: a.segments, cursor: a.cursor } };
      const have = new Set(m.segments.map((x) => x.id));
      const add = a.segments.filter((x) => !have.has(x.id));
      return { ...s, meeting: { ...m, segments: [...m.segments, ...add], cursor: a.cursor } };
    }
    case "partial":
      return { ...s, meeting: { ...m, partial: a.p } };
    case "live":
      return { ...s, meeting: { ...m, live: a.s } };
    case "meeting":
      return { ...s, meeting: { ...m, ...a.m } };
    case "summary":
      return { ...s, meeting: { ...m, summary: a.s } };
    case "notes":
      return { ...s, meeting: { ...m, live_notes: a.n } };
    case "patch":
      return { ...s, meeting: { ...m, ...a.m } as MeetingDetail };
  }
  return s;
}

/** Follows a meeting over Server-Sent Events: snapshot, then changes. */
export function useMeetingStream(id: string) {
  const [state, dispatch] = useReducer(reduce, { meeting: null, connected: false, missing: false });
  const cursor = useRef(-1);
  useEffect(() => {
    let es: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let stopped = false;
    let retry = 800;
    const connect = () => {
      const url = cursor.current >= 0 ? `/api/meetings/${id}/events?cursor=${cursor.current}` : `/api/meetings/${id}/events`;
      es = new EventSource(url);
      const on = <T,>(name: string, fn: (d: T) => void) =>
        es!.addEventListener(name, (e) => {
          try {
            fn(JSON.parse((e as MessageEvent).data) as T);
          } catch {
            /* a malformed event */
          }
        });
      on<MeetingDetail>("snapshot", (d) => {
        retry = 800;
        cursor.current = d.cursor;
        dispatch({ type: "snapshot", d });
      });
      on<{ segments: Segment[]; cursor: number }>("segments", (d) => {
        cursor.current = d.cursor;
        dispatch({ type: "segments", segments: d.segments, cursor: d.cursor });
      });
      on<{ segments: Segment[]; cursor: number }>("reset", (d) => {
        cursor.current = d.cursor;
        dispatch({ type: "segments", segments: d.segments, cursor: d.cursor, reset: true });
      });
      on<PartialLine>("partial", (p) => dispatch({ type: "partial", p }));
      on<LiveStatus>("live", (s) => dispatch({ type: "live", s }));
      on<Meeting>("meeting", (m) => {
        retry = 800;
        dispatch({ type: "connected", v: true });
        dispatch({ type: "meeting", m });
      });
      on<Notes>("summary", (s) => dispatch({ type: "summary", s }));
      on<LiveNotes>("notes", (n) => dispatch({ type: "notes", n }));
      on("deleted", () => dispatch({ type: "missing" }));
      es.onerror = async () => {
        dispatch({ type: "connected", v: false });
        es?.close();
        if (stopped) return;
        // a 404 never comes back: check once instead of retrying forever
        try {
          const r = await fetch(`/api/meetings/${id}`, { cache: "no-store" });
          if (r.status === 404) {
            dispatch({ type: "missing" });
            return;
          }
        } catch {
          /* offline: retry below */
        }
        timer = setTimeout(connect, retry);
        retry = Math.min(retry * 2, 10000);
      };
    };
    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      es?.close();
    };
  }, [id]);
  return { ...state, patch: (m: Partial<MeetingDetail>) => dispatch({ type: "patch", m }) };
}

export function useMeetingList() {
  const [state, set] = useReducer(
    (_: { meetings: Meeting[] | null; error: string }, v: { meetings: Meeting[] | null; error: string }) => v,
    { meetings: null, error: "" },
  );
  useEffect(() => {
    let stop = false;
    const load = () =>
      meetApi
        .list()
        .then((r) => !stop && set({ meetings: r.meetings, error: "" }))
        .catch((e) => !stop && set({ meetings: [], error: (e as Error).message }));
    load();
    const t = setInterval(load, 5000);
    return () => {
      stop = true;
      clearInterval(t);
    };
  }, []);
  return state;
}

