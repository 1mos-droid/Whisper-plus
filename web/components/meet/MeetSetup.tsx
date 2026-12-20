"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useRouter } from "next/navigation";
import { AlertTriangle, ChevronDown, Mic, MonitorUp, Sparkles, Users, Video } from "lucide-react";
import { useGlossaries } from "@/lib/hooks";
import { useToast } from "@/lib/live";
import {
  CaptureError,
  getSession,
  meetApi,
  openMic,
  pickCallAudio,
  startSession,
  type MeetingMode,
  type NoteSettings,
} from "@/lib/meet";
import { Button, Field, Kbd, Spinner, Switch, inputClass } from "../ui";
import { LevelMeter } from "./LevelMeter";
import { NoteSettingsDialog } from "./NoteSettings";

const PREFS = "wp-meet-prefs";
interface Prefs {
  mode: MeetingMode;
  micId: string;
  withMic: boolean;
  glossary: string;
  model: string;
}
const DEFAULT_PREFS: Prefs = { mode: "room", micId: "", withMic: true, glossary: "", model: "parakeet-onnx" };

// Remembered in this browser. A tiny external store, so the server render
// and the first client render agree (both use the defaults until it's read).
let prefsCache: Prefs | null = null;
const prefsSubs = new Set<() => void>();
function readPrefs(): Prefs {
  if (prefsCache) return prefsCache;
  try {
    prefsCache = { ...DEFAULT_PREFS, ...JSON.parse(localStorage.getItem(PREFS) || "{}") };
  } catch {
    prefsCache = DEFAULT_PREFS;
  }
  return prefsCache!;
}
function writePrefs(p: Partial<Prefs>) {
  prefsCache = { ...readPrefs(), ...p };
  try {
    localStorage.setItem(PREFS, JSON.stringify(prefsCache));
  } catch {
    /* private mode */
  }
  prefsSubs.forEach((f) => f());
}
function subscribePrefs(f: () => void) {
  prefsSubs.add(f);
  return () => {
    prefsSubs.delete(f);
  };
}

/** Lists microphones; names appear once the browser has allowed one. */
function useMics() {
  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [allowed, setAllowed] = useState<boolean | null>(null);
  const refresh = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const all = await navigator.mediaDevices.enumerateDevices();
    const ins = all.filter((d) => d.kind === "audioinput");
    setMics(ins);
    setAllowed(ins.some((d) => d.label));
  }, []);
  useEffect(() => {
    navigator.mediaDevices
      ?.enumerateDevices?.()
      .then((all) => {
        const ins = all.filter((d) => d.kind === "audioinput");
        setMics(ins);
        setAllowed(ins.some((d) => d.label));
      })
      .catch(() => {});
    navigator.mediaDevices?.addEventListener?.("devicechange", refresh);
    return () => navigator.mediaDevices?.removeEventListener?.("devicechange", refresh);
  }, [refresh]);
  return { mics, allowed, refresh };
}

/** A live level from the chosen microphone, before the meeting starts. */
function useMicPreview(micId: string, on: boolean) {
  const [level, setLevel] = useState(0);
  useEffect(() => {
    if (!on) return;
    let stopped = false;
    let stream: MediaStream | null = null;
    let ctx: AudioContext | null = null;
    let raf = 0;
    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: micId ? { deviceId: { exact: micId } } : true });
        if (stopped) return stream.getTracks().forEach((t) => t.stop());
        ctx = new AudioContext();
        const an = ctx.createAnalyser();
        an.fftSize = 1024;
        ctx.createMediaStreamSource(stream).connect(an);
        const buf = new Float32Array(an.fftSize);
        let last = 0;
        const loop = (t: number) => {
          raf = requestAnimationFrame(loop);
          if (t - last < 100) return;
          last = t;
          an.getFloatTimeDomainData(buf);
          let s = 0;
          for (const x of buf) s += x * x;
          setLevel(Math.sqrt(s / buf.length));
        };
        raf = requestAnimationFrame(loop);
      } catch {
        setLevel(0);
      }
    })();
    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
      stream?.getTracks().forEach((t) => t.stop());
      void ctx?.close().catch(() => {});
    };
  }, [micId, on]);
  return level;
}

function ModeCard({
  active,
  onPick,
  icon,
  title,
  text,
}: {
  active: boolean;
  onPick: () => void;
  icon: React.ReactNode;
  title: string;
  text: string;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={active}
      onClick={onPick}
      className={`group relative flex min-h-[132px] flex-col items-start gap-3 rounded-2xl border p-5 text-left transition ${
        active ? "border-ink bg-sheet shadow-card" : "border-line bg-sheet-2/60 hover:border-line-2 hover:bg-sheet"
      }`}
    >
      <span
        className={`inline-flex h-10 w-10 items-center justify-center rounded-xl transition ${
          active ? "bg-ink text-paper" : "bg-sheet text-ink-2 ring-1 ring-line"
        }`}
      >
        {icon}
      </span>
      <span>
        <span className="block text-[16px] font-semibold">{title}</span>
        <span className="mt-0.5 block text-[13.5px] leading-snug text-muted">{text}</span>
      </span>
      <span
        aria-hidden
        className={`absolute top-4 right-4 h-4 w-4 rounded-full border-2 transition ${
          active ? "border-ink bg-ink shadow-[inset_0_0_0_3px_var(--sheet)]" : "border-line-2"
        }`}
      />
    </button>
  );
}

export function MeetSetup() {
  const router = useRouter();
  const toast = useToast();
  const prefs = useSyncExternalStore(subscribePrefs, readPrefs, () => DEFAULT_PREFS);
  const [title, setTitle] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string>("");
  const [more, setMore] = useState(false);
  const [notes, setNotes] = useState<NoteSettings | null>(null);
  const [notesOpen, setNotesOpen] = useState(false);
  const { mics, allowed, refresh } = useMics();
  const { list: glossaries } = useGlossaries();
  const titleRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    meetApi.noteSettings().then(setNotes, () => {});
  }, []);
  const setPrefs = writePrefs;

  const usesMic = prefs.mode === "room" || prefs.withMic;
  const level = useMicPreview(prefs.micId, !!allowed && usesMic && !busy);

  const start = async () => {
    if (busy) return;
    if (getSession()) {
      toast("This tab is already recording a meeting.", "error");
      return;
    }
    setBusy(true);
    setProblem("");
    const streams: MediaStream[] = [];
    try {
      // In a call the share picker must open straight from the click.
      if (prefs.mode === "call") streams.push(await pickCallAudio());
      if (usesMic) streams.unshift(await openMic(prefs.micId, prefs.mode));
      void refresh();
      const m = await meetApi.create({
        title: title.trim() || undefined,
        mode: prefs.mode,
        channels: streams.length,
        glossary: prefs.glossary || undefined,
        model: prefs.model,
        language: prefs.model === "parakeet-onnx" ? "en" : "",
      });
      await startSession(m, streams);
      router.push(`/m/${m.id}`);
    } catch (e) {
      streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
      setProblem(e instanceof CaptureError ? e.message : (e as Error).message);
      setBusy(false);
    }
  };

  const allowMic = async () => {
    try {
      const s = await openMic(prefs.micId, prefs.mode);
      s.getTracks().forEach((t) => t.stop());
      await refresh();
    } catch (e) {
      setProblem((e as Error).message);
    }
  };

  return (
    <div className="space-y-5">
      <div role="radiogroup" aria-label="Where is the meeting?" className="grid gap-3 sm:grid-cols-2">
        <ModeCard
          active={prefs.mode === "room"}
          onPick={() => setPrefs({ mode: "room" })}
          icon={<Users size={19} />}
          title="In the room"
          text="Everyone is here. Your microphone listens while people talk."
        />
        <ModeCard
          active={prefs.mode === "call"}
          onPick={() => setPrefs({ mode: "call" })}
          icon={<Video size={19} />}
          title="Online call"
          text="Google Meet, Zoom, Teams in a browser tab. Records the call and you."
        />
      </div>

      <div className="rounded-2xl border border-line bg-sheet p-5 shadow-card">
        <div className="grid gap-4 sm:grid-cols-[1.4fr_1fr]">
          <Field label="Name" htmlFor="meet-title" hint="Optional. Leave it and the notes will name it.">
            <input
              ref={titleRef}
              id="meet-title"
              className={inputClass}
              value={title}
              maxLength={120}
              onChange={(e) => setTitle(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && start()}
              placeholder="Weekly sync"
              autoComplete="off"
            />
          </Field>
          {usesMic ? (
            <Field
              label="Microphone"
              htmlFor="meet-mic"
              hint={
                allowed === false ? (
                  <button type="button" className="font-medium text-ink underline underline-offset-2" onClick={allowMic}>
                    Allow the microphone to test it
                  </button>
                ) : (
                  <span className="inline-flex items-center gap-2">
                    <LevelMeter level={level} /> {level > 0.01 ? "Hearing you" : "Say something to test it"}
                  </span>
                )
              }
            >
              <select
                id="meet-mic"
                className={inputClass}
                value={prefs.micId}
                onChange={(e) => setPrefs({ micId: e.target.value })}
              >
                <option value="">Default microphone</option>
                {mics
                  .filter((m) => m.deviceId && m.deviceId !== "default")
                  .map((m, i) => (
                    <option key={m.deviceId} value={m.deviceId}>
                      {m.label || `Microphone ${i + 1}`}
                    </option>
                  ))}
              </select>
            </Field>
          ) : (
            <Field label="Microphone" hint="Only the call's sound is recorded.">
              <div className="flex h-10 items-center text-[13.5px] text-muted">Off</div>
            </Field>
          )}
        </div>

        {prefs.mode === "call" && (
          <div className="mt-4 space-y-3">
            <label className="flex items-center justify-between gap-4 rounded-xl border border-line bg-sheet-2 px-4 py-3">
              <span>
                <span className="block text-[14px] font-medium">Record my microphone too</span>
                <span className="block text-[12.5px] text-muted">So your own words are in the notes, marked &ldquo;You&rdquo;.</span>
              </span>
              <Switch checked={prefs.withMic} onChange={(v) => setPrefs({ withMic: v })} label="Record my microphone too" />
            </label>
            <ol className="space-y-1.5 rounded-xl bg-fix-soft/60 px-4 py-3 text-[13px] leading-relaxed text-ink-2">
              <li className="flex gap-2">
                <MonitorUp size={14} className="mt-[3px] shrink-0 text-fix" />
                <span>
                  When you press Start, your browser asks what to share. Pick the <b>tab</b> your call is in and turn on{" "}
                  <b>Share tab audio</b>.
                </span>
              </li>
              <li className="pl-[22px] text-muted">
                Using the Zoom or Teams desktop app? Join from the browser instead, or choose{" "}
                <i>In the room</i> with your speakers&rsquo; &ldquo;Monitor&rdquo; as the microphone.
              </li>
            </ol>
          </div>
        )}

        <button
          type="button"
          onClick={() => setMore((v) => !v)}
          aria-expanded={more}
          className="mt-4 inline-flex items-center gap-1 text-[13px] font-medium text-muted hover:text-ink"
        >
          <ChevronDown size={14} className={`transition ${more ? "rotate-180" : ""}`} /> Names, terms and language
        </button>
        {more && (
          <div className="mt-3 grid animate-fade gap-4 sm:grid-cols-2">
            <Field label="Glossary" htmlFor="meet-gloss" hint="Names and terms to listen for and spell exactly.">
              <select
                id="meet-gloss"
                className={inputClass}
                value={prefs.glossary}
                onChange={(e) => setPrefs({ glossary: e.target.value })}
              >
                <option value="">None</option>
                {(glossaries ?? []).map((g) => (
                  <option key={g.name} value={g.name}>
                    {g.name} ({g.terms.length})
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Language" htmlFor="meet-model">
              <select
                id="meet-model"
                className={inputClass}
                value={prefs.model}
                onChange={(e) => setPrefs({ model: e.target.value })}
              >
                <option value="parakeet-onnx">English</option>
                <option value="parakeet-v3-onnx">25 European languages</option>
              </select>
            </Field>
          </div>
        )}

        {problem && (
          <div role="alert" className="mt-4 flex items-start gap-2 rounded-xl border border-del/25 bg-del/5 px-4 py-3 text-[13.5px]">
            <AlertTriangle size={15} className="mt-0.5 shrink-0 text-del" />
            <span>{problem}</span>
          </div>
        )}

        <div className="mt-5 flex flex-wrap items-center gap-x-4 gap-y-3">
          <Button variant="signal" size="lg" onClick={start} disabled={busy} className="min-w-[210px]">
            {busy ? <Spinner /> : <span className="h-2.5 w-2.5 rounded-full bg-white" aria-hidden />}
            {busy ? "Starting…" : prefs.mode === "call" ? "Choose the call and start" : "Start recording"}
          </Button>
          <span className="hidden items-center gap-1.5 text-[12.5px] text-muted sm:inline-flex">
            <Kbd>Enter</Kbd> in the name box starts too
          </span>
        </div>
        <NotesLine notes={notes} onSetup={() => setNotesOpen(true)} />
      </div>
      <NoteSettingsDialog
        open={notesOpen}
        onClose={() => setNotesOpen(false)}
        onSaved={(s) => {
          setNotes(s);
        }}
      />
    </div>
  );
}

function NotesLine({ notes, onSetup }: { notes: NoteSettings | null; onSetup: () => void }) {
  if (!notes) return null;
  if (notes.ready) {
    return (
      <p className="mt-4 flex flex-wrap items-center gap-1.5 border-t border-line pt-4 text-[12.5px] text-muted">
        <Sparkles size={13} className="text-signal" />
        <span>
          Notes by <span className="font-medium text-ink-2">{notes.model}</span>
          {notes.provider === "groq" ? " on Groq." : notes.provider === "ollama" ? " on this computer." : "."}
        </span>
        <button type="button" onClick={onSetup} className="font-medium text-ink-2 underline-offset-2 hover:underline">
          Change
        </button>
      </p>
    );
  }
  return (
    <p className="mt-4 flex flex-wrap items-center gap-1.5 border-t border-line pt-4 text-[12.5px] text-muted">
      <Mic size={13} /> The transcript works now. For written notes and action items,
      <button type="button" onClick={onSetup} className="font-medium text-ink underline underline-offset-2">
        choose who writes them
      </button>
      <span>(two minutes, free).</span>
    </p>
  );
}
