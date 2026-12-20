"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { AlertTriangle, ArrowLeft, CloudOff, Flag, NotebookPen, Pause, Play, Sparkles, Square, Trash2, X } from "lucide-react";
import { clock } from "@/lib/format";
import { useNow } from "@/lib/hooks";
import { useToast } from "@/lib/live";
import {
  CaptureError,
  getSession,
  meetApi,
  openMic,
  pickCallAudio,
  sessionNow,
  setSessionPaused,
  startSession,
  stopSession,
  useLevels,
  useSession,
  type LiveNotes,
  type MeetingDetail,
  type MeetingNote,
} from "@/lib/meet";
import { Button, Dialog, IconButton, Kbd, Pill, Spinner } from "../ui";
import { LevelMeter } from "./LevelMeter";
import { Transcript } from "./Transcript";
import { TitleEditor } from "./TitleEditor";

/** Everything worth reading so far, from the notes written while the meeting runs. */
function mergeLive(n: LiveNotes) {
  const seen = new Set<string>();
  const uniq = <T,>(xs: T[], key: (x: T) => string) =>
    xs.filter((x) => {
      const k = key(x).toLowerCase();
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
  const parts = n.parts.map((p) => p.summary).filter(Boolean);
  return {
    decisions: uniq(parts.flatMap((p) => p.decisions ?? []), (x) => "d" + x.text),
    actions: uniq(parts.flatMap((p) => p.actions ?? []), (x) => "a" + x.task),
    points: uniq(parts.flatMap((p) => p.key_points ?? []), (x) => "k" + x.text),
    latest: n.parts.length ? n.parts[n.parts.length - 1].at : null,
  };
}

function SoFar({ notes, ready }: { notes: LiveNotes; ready: boolean | null }) {
  const m = useMemo(() => mergeLive(notes), [notes]);
  const empty = !m.decisions.length && !m.actions.length && !m.points.length;
  return (
    <section aria-labelledby="sofar" className="rounded-2xl border border-line bg-sheet p-5 shadow-card">
      <div className="flex items-baseline justify-between gap-2">
        <h2 id="sofar" className="flex items-center gap-1.5 text-[13px] font-semibold tracking-wide text-ink-2 uppercase">
          <Sparkles size={13} className="text-signal" /> So far
        </h2>
        {m.latest && <span className="text-[12px] text-faint">updated {new Date(m.latest).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}</span>}
      </div>
      {empty ? (
        <p className="mt-2 text-[13.5px] leading-relaxed text-muted">
          {ready === false
            ? "Notes are off, so nothing is written here. The transcript is still being taken."
            : "Key points, decisions and tasks appear here every few minutes, once there's enough said."}
        </p>
      ) : (
        <div className="mt-3 space-y-4 text-[14px] leading-snug">
          {m.actions.length > 0 && (
            <div>
              <h3 className="mb-1.5 text-[12px] font-medium text-muted">To do</h3>
              <ul className="space-y-1.5">
                {m.actions.map((a, i) => (
                  <li key={i} className="flex gap-2">
                    <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-signal" aria-hidden />
                    <span>
                      {a.owner && <b className="font-semibold">{a.owner}: </b>}
                      {a.task}
                      {a.due && <span className="text-muted"> · {a.due}</span>}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {m.decisions.length > 0 && (
            <div>
              <h3 className="mb-1.5 text-[12px] font-medium text-muted">Decided</h3>
              <ul className="space-y-1.5">
                {m.decisions.map((d, i) => (
                  <li key={i} className="flex gap-2">
                    <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-ok" aria-hidden />
                    {d.text}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {m.points.length > 0 && (
            <div>
              <h3 className="mb-1.5 text-[12px] font-medium text-muted">Key points</h3>
              <ul className="space-y-1.5">
                {m.points.slice(-7).map((d, i) => (
                  <li key={i} className="flex gap-2">
                    <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-line-2" aria-hidden />
                    {d.text}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
      {notes.error && <p className="mt-3 text-[12px] text-warn">Last try didn&rsquo;t work: {notes.error}</p>}
    </section>
  );
}

function YourNotes({
  meetingId,
  notes,
  now,
  onChange,
}: {
  meetingId: string;
  notes: MeetingNote[];
  now: () => number;
  onChange: (n: MeetingNote[]) => void;
}) {
  const toast = useToast();
  const [text, setText] = useState("");
  const add = async () => {
    const t = text.trim();
    if (!t) return;
    setText("");
    try {
      const r = await meetApi.addNote(meetingId, "note", now(), t);
      onChange(r.notes);
    } catch (e) {
      setText(t);
      toast((e as Error).message, "error");
    }
  };
  return (
    <section aria-labelledby="yours" className="rounded-2xl border border-line bg-sheet p-5 shadow-card">
      <h2 id="yours" className="text-[13px] font-semibold tracking-wide text-ink-2 uppercase">
        Your notes
      </h2>
      <form
        className="mt-3"
        onSubmit={(e) => {
          e.preventDefault();
          void add();
        }}
      >
        <label htmlFor="note-input" className="sr-only">
          Add a note
        </label>
        <input
          id="note-input"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Type a note, press Enter"
          maxLength={2000}
          autoComplete="off"
          className="h-10 w-full rounded-xl border border-line bg-sheet-2 px-3 text-[14px] placeholder:text-faint focus:border-ink focus:bg-sheet focus:outline-none"
        />
      </form>
      {notes.length > 0 && (
        <ul className="mt-3 max-h-56 space-y-1 overflow-y-auto scroll-soft">
          {[...notes].reverse().map((n) => (
            <li key={n.id} className="group flex items-start gap-2 rounded-lg px-1 py-1 text-[13.5px] hover:bg-sheet-2">
              <span className="mt-px font-mono text-[11.5px] text-faint tabular">{clock(n.at)}</span>
              {n.kind === "mark" && <Flag size={12} className="mt-[3px] shrink-0 text-signal" />}
              <span className="flex-1">{n.kind === "mark" ? n.text || "Marked as important" : n.text}</span>
              <button
                type="button"
                aria-label="Remove this note"
                className="opacity-0 transition group-hover:opacity-100 focus:opacity-100"
                onClick={async () => onChange((await meetApi.removeNote(meetingId, n.id)).notes)}
              >
                <X size={13} className="text-muted hover:text-del" />
              </button>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-3 text-[12px] text-muted">Your notes and marks go into the summary.</p>
    </section>
  );
}

/** The meeting while it is being recorded. */
export function LiveView({
  meeting,
  connected,
  patch,
  notesReady,
}: {
  meeting: MeetingDetail;
  connected: boolean;
  patch: (m: Partial<MeetingDetail>) => void;
  notesReady: boolean | null;
}) {
  const toast = useToast();
  const session = useSession();
  const mine = session?.meetingId === meeting.id ? session : null;
  const levels = useLevels();
  const tick = useNow(500);
  const [ending, setEnding] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [problem, setProblem] = useState("");
  const [discard, setDiscard] = useState(false);
  const [panel, setPanel] = useState(false); // phones and tablets: notes over the transcript

  const elapsed = mine ? sessionNow(mine) : meeting.seconds;
  const paused = mine?.paused ?? meeting.paused;
  const now = useCallback(() => (mine ? sessionNow(mine) : meeting.seconds), [mine, meeting.seconds]);
  void tick; // the clock re-renders the timer

  const speakers = useMemo(() => {
    const out = [...meeting.channel_labels];
    for (const s of meeting.segments) if (s.speaker && !out.includes(s.speaker)) out.push(s.speaker);
    return out;
  }, [meeting.channel_labels, meeting.segments]);

  const togglePause = useCallback(async () => {
    if (!mine) return;
    const next = !mine.paused;
    setSessionPaused(next);
    patch({ paused: next });
    try {
      await meetApi.setPaused(meeting.id, next);
    } catch {
      /* the pause works locally either way */
    }
  }, [mine, meeting.id, patch]);

  const mark = useCallback(async () => {
    try {
      const r = await meetApi.addNote(meeting.id, "mark", Math.max(0, now() - 3));
      patch({ notes: r.notes });
      toast("Marked this moment", "ok");
    } catch (e) {
      toast((e as Error).message, "error");
    }
  }, [meeting.id, now, patch, toast]);

  const end = async () => {
    setConfirm(false);
    setEnding(true);
    const ok = await stopSession();
    if (!ok) toast("Some audio couldn't be sent. Everything that arrived is kept.", "error");
    try {
      const m = await meetApi.end(meeting.id);
      patch(m);
    } catch (e) {
      toast((e as Error).message, "error");
      setEnding(false);
    }
  };

  const resume = async () => {
    setResuming(true);
    setProblem("");
    const streams: MediaStream[] = [];
    try {
      if (meeting.mode === "call") streams.push(await pickCallAudio());
      if (meeting.mode === "room" || meeting.channels === 2) streams.unshift(await openMic("", meeting.mode));
      if (streams.length !== meeting.channels) throw new CaptureError("The sources don't match this meeting.");
      const fresh = await meetApi.get(meeting.id);
      await startSession(fresh, streams);
      if (meeting.paused) await meetApi.setPaused(meeting.id, false);
    } catch (e) {
      streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
      setProblem((e as Error).message);
    } finally {
      setResuming(false);
    }
  };

  // keyboard: M marks a moment, P pauses, N writes a note
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [contenteditable=true], dialog") || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "m" || e.key === "M") {
        e.preventDefault();
        void mark();
      } else if ((e.key === "p" || e.key === "P") && mine) {
        e.preventDefault();
        void togglePause();
      } else if (e.key === "n" || e.key === "N") {
        e.preventDefault();
        document.getElementById("note-input")?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mark, togglePause, mine]);

  const live = meeting.live;
  const waiting = mine?.uploader.waitingSeconds ?? 0;
  const banner = (() => {
    if (meeting.error) return { tone: "del", text: meeting.error };
    if (mine?.sourceLost) return { tone: "del", text: mine.sourceLost };
    if (mine?.uploader.failing || (mine && waiting > 3))
      return { tone: "warn", text: `Can't reach the server. ${Math.round(waiting)} s of audio is kept here and will be sent when it's back.` };
    if (!connected) return { tone: "warn", text: "Reconnecting to the transcript…" };
    if (live?.state === "loading" || (!live && meeting.seconds < 10))
      return { tone: "info", text: "Getting the speech model ready. Your audio is safe, and the text will catch up in a moment." };
    if (live && live.behind_s > 6) return { tone: "info", text: `Catching up: ${Math.round(live.behind_s)} s behind.` };
    return null;
  })();

  return (
    <div className="mx-auto flex h-[calc(100dvh-3.5rem)] max-w-[1440px] flex-col px-4 sm:px-6">
      {/* the control bar: everything you need during a meeting, in one place */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line py-3">
        <Link href="/meet" className="inline-flex items-center gap-1 text-[13px] text-muted hover:text-ink" aria-label="All meetings">
          <ArrowLeft size={15} />
        </Link>
        <div className="min-w-0 flex-1">
          <TitleEditor meeting={meeting} onSaved={(t) => patch({ title: t, title_auto: false })} size="sm" />
        </div>
        <div className="flex items-center gap-3">
          {mine ? (
            <span
              className={`inline-flex h-8 items-center gap-2 rounded-full px-3 text-[13px] font-semibold tabular ${
                paused ? "bg-warn/12 text-warn" : "bg-signal-soft text-signal"
              }`}
              role="timer"
              aria-label={`${paused ? "Paused" : "Recording"}, ${clock(elapsed)}`}
            >
              <span className={`h-2 w-2 rounded-full ${paused ? "bg-warn" : "animate-pulse-dot bg-signal"}`} aria-hidden />
              {paused ? "Paused" : "Recording"} {clock(elapsed)}
            </span>
          ) : (
            <Pill tone="warn">Not recording in this tab</Pill>
          )}
          {mine && (
            <span className="hidden items-center gap-3 md:inline-flex">
              {(meeting.channel_labels.length ? meeting.channel_labels : ["Mic"]).map((label, i) => (
                <LevelMeter key={label} level={levels[i] ?? 0} label={label} muted={paused} />
              ))}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <Button onClick={mark} title="Mark this moment (M)" className="hidden sm:inline-flex">
            <Flag size={14} /> Mark <Kbd>M</Kbd>
          </Button>
          <IconButton label="Mark this moment" onClick={mark} className="border border-line bg-sheet sm:hidden">
            <Flag size={15} />
          </IconButton>
          <IconButton
            label={panel ? "Hide notes" : "Show notes"}
            onClick={() => setPanel((v) => !v)}
            aria-expanded={panel}
            className={`border border-line lg:hidden ${panel ? "bg-ink text-paper hover:bg-ink-2 hover:text-paper" : "bg-sheet"}`}
          >
            <NotebookPen size={15} />
          </IconButton>
          {mine && (
            <IconButton label={paused ? "Resume (P)" : "Pause (P)"} onClick={togglePause} className="border border-line bg-sheet">
              {paused ? <Play size={15} /> : <Pause size={15} />}
            </IconButton>
          )}
          <Button variant="primary" onClick={() => setConfirm(true)} disabled={ending}>
            {ending ? <Spinner /> : <Square size={12} fill="currentColor" />} End meeting
          </Button>
        </div>
      </div>

      {banner && (
        <div
          role="status"
          className={`mt-3 flex items-start gap-2 rounded-xl px-4 py-2.5 text-[13.5px] ${
            banner.tone === "del" ? "bg-del/8 text-del" : banner.tone === "warn" ? "bg-warn/12 text-ink" : "bg-sheet-2 text-ink-2"
          }`}
        >
          {banner.tone === "info" ? <Spinner className="mt-0.5 h-3.5 w-3.5 text-muted" /> : banner.tone === "warn" ? <CloudOff size={15} className="mt-0.5 shrink-0 text-warn" /> : <AlertTriangle size={15} className="mt-0.5 shrink-0" />}
          <span>{banner.text}</span>
        </div>
      )}

      {!mine && (
        <div className="mt-4 rounded-2xl border border-line bg-sheet p-5 shadow-card">
          <p className="font-medium">Recording stopped when this page was closed or reloaded.</p>
          <p className="mt-1 text-[13.5px] text-muted">
            Everything recorded until then is kept. Carry on recording here, or end the meeting to get the notes.
          </p>
          {problem && <p className="mt-2 text-[13.5px] text-del">{problem}</p>}
          <div className="mt-4 flex flex-wrap gap-2">
            <Button variant="signal" onClick={resume} disabled={resuming}>
              {resuming ? <Spinner /> : <span className="h-2 w-2 rounded-full bg-white" />} Carry on recording
            </Button>
            <Button onClick={() => setConfirm(true)}>End meeting</Button>
            <Button variant="ghost" onClick={() => setDiscard(true)}>
              <Trash2 size={14} /> Discard
            </Button>
          </div>
        </div>
      )}

      <div className="grid min-h-0 flex-1 gap-6 pt-4 lg:grid-cols-[minmax(0,1fr)_360px]">
        <Transcript
          className="h-full"
          segments={meeting.segments}
          partial={meeting.partial}
          notes={meeting.notes}
          live
          speakers={speakers}
          empty={
            <div className="flex h-full min-h-[240px] flex-col items-center justify-center text-center">
              <p className="font-display text-[34px] leading-tight text-ink-2 italic">Listening…</p>
              <p className="mt-2 max-w-sm text-[14px] text-muted">
                Words appear here as people speak. Grey text is still being heard; it settles when the speaker pauses.
              </p>
            </div>
          }
        />
        <aside
          className={`min-h-0 space-y-4 overflow-y-auto pb-6 scroll-soft lg:block ${
            panel ? "fixed inset-x-0 top-[7.5rem] bottom-0 z-30 block animate-rise bg-paper/95 px-4 pt-2 backdrop-blur lg:static lg:bg-transparent lg:p-0" : "hidden"
          }`}
        >
          <SoFar notes={meeting.live_notes} ready={notesReady} />
          <YourNotes meetingId={meeting.id} notes={meeting.notes} now={now} onChange={(n) => patch({ notes: n })} />
          <p className="px-1 text-[12px] leading-relaxed text-faint">
            <Kbd>M</Kbd> mark a moment · <Kbd>N</Kbd> write a note · <Kbd>P</Kbd> pause
          </p>
        </aside>
      </div>

      <Dialog open={confirm} onClose={() => setConfirm(false)} title="End the meeting?">
        <p className="text-[14.5px] leading-relaxed text-ink-2">
          Recording stops for good, and the notes are written from what was said ({clock(elapsed)}).
        </p>
        <div className="mt-5 flex flex-wrap justify-end gap-2">
          <Button onClick={() => setConfirm(false)}>Keep recording</Button>
          <Button variant="primary" onClick={end} autoFocus>
            End and write the notes
          </Button>
        </div>
      </Dialog>
      <DiscardDialog open={discard} onClose={() => setDiscard(false)} id={meeting.id} />
    </div>
  );
}

export function DiscardDialog({ open, onClose, id }: { open: boolean; onClose: () => void; id: string }) {
  const toast = useToast();
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const ref = useRef(false);
  return (
    <Dialog open={open} onClose={onClose} title="Delete this meeting?">
      <p className="text-[14.5px] leading-relaxed text-ink-2">The recording, transcript and notes are deleted from this computer. This can&rsquo;t be undone.</p>
      <div className="mt-5 flex flex-wrap justify-end gap-2">
        <Button onClick={onClose}>Keep it</Button>
        <Button
          variant="danger"
          disabled={busy}
          onClick={async () => {
            if (ref.current) return;
            ref.current = true;
            setBusy(true);
            try {
              if (getSession()?.meetingId === id) await stopSession();
              await meetApi.remove(id);
              router.push("/meet");
            } catch (e) {
              toast((e as Error).message, "error");
              ref.current = false;
              setBusy(false);
            }
          }}
        >
          <Trash2 size={14} /> Delete
        </Button>
      </div>
    </Dialog>
  );
}
