"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  CheckSquare,
  ChevronDown,
  Copy,
  Download,
  FileAudio,
  FileText,
  Gavel,
  HelpCircle,
  Lightbulb,
  ListTree,
  Pause,
  Play,
  RefreshCw,
  Settings2,
  Sparkles,
  SquarePen,
  Trash2,
  Users,
} from "lucide-react";
import { clock, duration } from "@/lib/format";
import { useToast } from "@/lib/live";
import { audioUrl, exportUrl, meetApi, type MeetingDetail, type NoteSettings, type Notes } from "@/lib/meet";
import { Button, Pill, Spinner } from "../ui";
import { DiscardDialog } from "./LiveView";
import { NoteSettingsDialog } from "./NoteSettings";
import { TitleEditor } from "./TitleEditor";
import { Transcript } from "./Transcript";

function TimeChip({ at, onSeek }: { at?: number; onSeek: (t: number) => void }) {
  if (at === undefined || at === null) return null;
  return (
    <button
      type="button"
      onClick={() => onSeek(at)}
      className="ml-1.5 inline-flex h-5 translate-y-[-1px] items-center rounded-md bg-sheet-2 px-1.5 font-mono text-[11px] text-muted tabular ring-1 ring-line transition hover:bg-ink hover:text-paper hover:ring-ink"
      title={`Hear it at ${clock(at)}`}
    >
      {clock(at)}
    </button>
  );
}

function Section({
  icon,
  title,
  count,
  children,
  limit,
}: {
  icon: React.ReactNode;
  title: string;
  count: number;
  children: React.ReactNode[];
  limit?: number;
}) {
  const [all, setAll] = useState(false);
  if (count === 0) return null;
  const cap = limit ?? 7; // a list longer than about seven gets folded
  const shown = all ? children : children.slice(0, cap);
  return (
    <section className="border-t border-line pt-5">
      <h2 className="mb-3 flex items-center gap-2 text-[13px] font-semibold tracking-wide text-ink-2 uppercase">
        {icon} {title} <span className="font-normal text-faint tabular">{count}</span>
      </h2>
      <ul className="space-y-2.5">{shown}</ul>
      {children.length > cap && (
        <button
          type="button"
          onClick={() => setAll((v) => !v)}
          className="mt-3 inline-flex items-center gap-1 text-[13px] font-medium text-muted hover:text-ink"
        >
          <ChevronDown size={14} className={all ? "rotate-180" : ""} /> {all ? "Show fewer" : `Show all ${children.length}`}
        </button>
      )}
    </section>
  );
}

/** Ticks on action items are kept in this browser. */
function useTicks(id: string) {
  const key = `wp-meet-ticks-${id}`;
  // this view only renders in the browser (after the meeting has loaded)
  const [ticks, setTicks] = useState<Record<string, boolean>>(() => {
    try {
      return JSON.parse(localStorage.getItem(key) || "{}");
    } catch {
      return {};
    }
  });
  const toggle = (k: string) =>
    setTicks((t) => {
      const next = { ...t, [k]: !t[k] };
      try {
        localStorage.setItem(key, JSON.stringify(next));
      } catch {
        /* ignore */
      }
      return next;
    });
  return { ticks, toggle };
}

function NotesBody({ notes, meetingId, onSeek }: { notes: Notes; meetingId: string; onSeek: (t: number) => void }) {
  const { ticks, toggle } = useTicks(meetingId);
  const done = notes.actions.filter((a) => ticks[a.task]).length;
  return (
    <div className="space-y-5">
      {notes.overview && <p className="font-read text-[19px] leading-[1.6] text-ink">{notes.overview}</p>}
      <Section
        icon={<CheckSquare size={14} className="text-signal" />}
        title={done ? `Action items · ${done} done` : "Action items"}
        count={notes.actions.length}
        limit={12}
      >
        {notes.actions.map((a, i) => (
          <li key={i} className="flex items-start gap-3">
            <button
              type="button"
              role="checkbox"
              aria-checked={!!ticks[a.task]}
              aria-label={`Done: ${a.task}`}
              onClick={() => toggle(a.task)}
              className={`mt-[3px] inline-flex h-[18px] w-[18px] shrink-0 items-center justify-center rounded-[6px] border transition ${
                ticks[a.task] ? "border-ok bg-ok text-white" : "border-line-2 bg-sheet hover:border-ink"
              }`}
            >
              {ticks[a.task] && <Check size={12} strokeWidth={3} />}
            </button>
            <div className={`text-[15px] leading-snug ${ticks[a.task] ? "text-muted line-through decoration-faint" : ""}`}>
              {a.task}
              <span className="mt-1 flex flex-wrap items-center gap-1.5">
                {a.owner && <Pill tone="fix">{a.owner}</Pill>}
                {a.due && <Pill>Due {a.due}</Pill>}
                <TimeChip at={a.at} onSeek={onSeek} />
              </span>
            </div>
          </li>
        ))}
      </Section>
      <Section icon={<Gavel size={14} className="text-ok" />} title="Decisions" count={notes.decisions.length}>
        {notes.decisions.map((d, i) => (
          <li key={i} className="flex gap-2.5 text-[15px] leading-snug">
            <span className="mt-[8px] h-1.5 w-1.5 shrink-0 rounded-full bg-ok" aria-hidden />
            <span>
              {d.text}
              <TimeChip at={d.at} onSeek={onSeek} />
            </span>
          </li>
        ))}
      </Section>
      <Section icon={<Lightbulb size={14} className="text-warn" />} title="Key points" count={notes.key_points.length}>
        {notes.key_points.map((d, i) => (
          <li key={i} className="flex gap-2.5 text-[15px] leading-snug">
            <span className="mt-[8px] h-1.5 w-1.5 shrink-0 rounded-full bg-line-2" aria-hidden />
            <span>
              {d.text}
              <TimeChip at={d.at} onSeek={onSeek} />
            </span>
          </li>
        ))}
      </Section>
      <Section icon={<HelpCircle size={14} className="text-fix" />} title="Open questions" count={notes.questions.length}>
        {notes.questions.map((d, i) => (
          <li key={i} className="flex gap-2.5 text-[15px] leading-snug">
            <span className="mt-[8px] h-1.5 w-1.5 shrink-0 rounded-full bg-fix" aria-hidden />
            <span>
              {d.text}
              <TimeChip at={d.at} onSeek={onSeek} />
            </span>
          </li>
        ))}
      </Section>
      <Section icon={<ListTree size={14} className="text-muted" />} title="Topics" count={notes.topics.length} limit={10}>
        {notes.topics.map((t, i) => (
          <li key={i} className="grid grid-cols-[auto_1fr] gap-x-3">
            <button
              type="button"
              onClick={() => t.at !== undefined && onSeek(t.at)}
              className="h-fit pt-px font-mono text-[12px] text-faint tabular hover:text-ink"
            >
              {t.at !== undefined ? clock(t.at) : "–"}
            </button>
            <div className="text-[15px] leading-snug">
              <span className="font-semibold">{t.title}</span>
              {t.summary && <span className="text-ink-2">. {t.summary}</span>}
            </div>
          </li>
        ))}
      </Section>
    </div>
  );
}

function NotesState({
  meeting,
  settings,
  onSetup,
  onRewrite,
}: {
  meeting: MeetingDetail;
  settings: NoteSettings | null;
  onSetup: () => void;
  onRewrite: () => void;
}) {
  const st = meeting.summary_state;
  if (meeting.status !== "done" || st === "waiting" || st === "running") {
    return (
      <div className="rounded-2xl border border-line bg-sheet p-6 shadow-card" role="status">
        <div className="flex items-center gap-3">
          <Spinner className="text-signal" />
          <div>
            <p className="font-medium">Writing the notes</p>
            <p className="text-[13.5px] text-muted">{meeting.summary_detail || "Finishing the transcript"}</p>
          </div>
        </div>
        <div className="mt-5 space-y-2.5" aria-hidden>
          {[92, 78, 85, 40].map((w, i) => (
            <div key={i} className="h-3.5 rounded-full shimmer bg-sheet-2" style={{ width: `${w}%` }} />
          ))}
        </div>
      </div>
    );
  }
  if (st === "off") {
    return (
      <div className="rounded-2xl border border-dashed border-line-2 bg-sheet p-6">
        <p className="flex items-center gap-2 font-medium">
          <Sparkles size={15} className="text-signal" /> Get written notes for this meeting
        </p>
        <p className="mt-1.5 text-[14px] leading-relaxed text-muted">
          The transcript is ready. Choose a model to write the summary, decisions and action items. Groq&rsquo;s free plan
          takes two minutes to set up.
        </p>
        <div className="mt-4 flex flex-wrap gap-2">
          {settings?.ready ? (
            <Button variant="primary" onClick={onRewrite}>
              <Sparkles size={14} /> Write the notes
            </Button>
          ) : (
            <Button variant="primary" onClick={onSetup}>
              <Settings2 size={14} /> Choose who writes them
            </Button>
          )}
        </div>
      </div>
    );
  }
  if (st === "failed") {
    return (
      <div className="rounded-2xl border border-del/25 bg-del/5 p-6">
        <p className="flex items-center gap-2 font-medium text-del">
          <AlertTriangle size={15} /> The notes couldn&rsquo;t be written
        </p>
        <p className="mt-1.5 text-[14px] leading-relaxed text-ink-2">{meeting.summary_detail}</p>
        <div className="mt-4 flex flex-wrap gap-2">
          <Button variant="primary" onClick={onRewrite}>
            <RefreshCw size={14} /> Try again
          </Button>
          <Button onClick={onSetup}>
            <Settings2 size={14} /> Settings
          </Button>
        </div>
      </div>
    );
  }
  return null;
}

/** A small player for the recording: the notes' times jump here. */
function useAudio(src: string) {
  const ref = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [dur, setDur] = useState(0);
  useEffect(() => {
    const a = new Audio();
    a.preload = "metadata";
    a.src = src;
    ref.current = a;
    const on = () => {
      setPlaying(!a.paused);
      setTime(a.currentTime);
      if (isFinite(a.duration)) setDur(a.duration);
    };
    ["play", "pause", "timeupdate", "loadedmetadata", "ended"].forEach((e) => a.addEventListener(e, on));
    return () => {
      a.pause();
      a.src = "";
    };
  }, [src]);
  const seek = useCallback((t: number) => {
    const a = ref.current;
    if (!a) return;
    a.currentTime = Math.max(0, t - 1);
    void a.play();
  }, []);
  const toggle = useCallback(() => {
    const a = ref.current;
    if (!a) return;
    if (a.paused) void a.play();
    else a.pause();
  }, []);
  const jump = useCallback((t: number) => {
    if (ref.current) ref.current.currentTime = t;
  }, []);
  return { playing, time, dur, seek, toggle, jump };
}

/** A finished meeting: its notes, transcript and recording. */
export function NotesView({ meeting, patch }: { meeting: MeetingDetail; patch: (m: Partial<MeetingDetail>) => void }) {
  const toast = useToast();
  const [settings, setSettings] = useState<NoteSettings | null>(null);
  const [setup, setSetup] = useState(false);
  const [discard, setDiscard] = useState(false);
  const [menu, setMenu] = useState(false);
  const [tab, setTab] = useState<"notes" | "transcript">("notes");
  const audio = useAudio(audioUrl(meeting.id));

  useEffect(() => {
    meetApi.noteSettings().then(setSettings, () => {});
  }, []);
  useEffect(() => {
    document.title = `${meeting.title} · whisper+`;
  }, [meeting.title]);

  // the full transcript (speaker labels) replaces the live one once it's ready
  const jobDone = meeting.job?.status === "done";
  useEffect(() => {
    if (!jobDone || meeting.full_segments) return;
    meetApi.get(meeting.id).then((d) => d.full_segments && patch({ full_segments: d.full_segments }), () => {});
  }, [jobDone, meeting.full_segments, meeting.id, patch]);
  const segments = meeting.full_segments?.length ? meeting.full_segments : meeting.segments;

  const speakers = useMemo(() => {
    const out = meeting.full_segments?.length ? [] : [...meeting.channel_labels];
    for (const s of segments) if (s.speaker && !out.includes(s.speaker)) out.push(s.speaker);
    return out;
  }, [meeting.channel_labels, meeting.full_segments, segments]);

  const activeId = useMemo(() => {
    if (!audio.playing && audio.time === 0) return null;
    let id: number | null = null;
    for (const s of segments) {
      if (s.start <= audio.time + 0.05) id = s.id;
      else break;
    }
    return id;
  }, [audio.time, audio.playing, segments]);

  const rewrite = async () => {
    try {
      patch(await meetApi.rewrite(meeting.id));
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };

  const copy = async () => {
    try {
      const r = await fetch(exportUrl(meeting.id, "md", false));
      const text = await r.text();
      await navigator.clipboard.writeText(text);
      toast("Notes copied. Paste them into a doc or an email.", "ok");
    } catch {
      toast("Couldn't copy. Use Download instead.", "error");
    }
  };

  const notes = meeting.summary;
  const job = meeting.job;
  const refining = job && (job.status === "queued" || job.status === "running");
  const when = new Date(meeting.created_at);

  return (
    <div className="mx-auto max-w-[1440px] px-4 pt-6 pb-24 sm:px-6">
      <Link href="/meet" className="inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-ink">
        <ArrowLeft size={14} /> Meetings
      </Link>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
        <div className="min-w-0 animate-rise">
          <TitleEditor meeting={meeting} onSaved={(t) => patch({ title: t, title_auto: false })} />
          <p className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[13.5px] text-muted">
            <span>{when.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" })}, {when.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}</span>
            <span aria-hidden>·</span>
            <span>{duration(meeting.seconds)}</span>
            <span aria-hidden>·</span>
            <span>{meeting.mode === "call" ? "Online call" : "In the room"}</span>
            {speakers.length > 0 && (
              <>
                <span aria-hidden>·</span>
                <span className="inline-flex items-center gap-1">
                  <Users size={13} /> {speakers.join(", ")}
                </span>
              </>
            )}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="primary" onClick={copy} disabled={!notes && meeting.segments.length === 0}>
            <Copy size={14} /> Copy notes
          </Button>
          <div className="relative">
            <Button onClick={() => setMenu((v) => !v)} aria-expanded={menu} aria-haspopup="menu">
              <Download size={14} /> Download <ChevronDown size={13} />
            </Button>
            {menu && (
              <div
                role="menu"
                className="absolute right-0 z-30 mt-2 w-60 animate-rise rounded-2xl border border-line bg-sheet p-1.5 shadow-float"
                onMouseLeave={() => setMenu(false)}
              >
                {[
                  { href: exportUrl(meeting.id, "md"), icon: <SquarePen size={14} />, label: "Notes and transcript", ext: ".md" },
                  { href: exportUrl(meeting.id, "txt"), icon: <FileText size={14} />, label: "Transcript only", ext: ".txt" },
                  { href: audioUrl(meeting.id, true), icon: <FileAudio size={14} />, label: "Recording", ext: ".wav" },
                ].map((x) => (
                  <a
                    key={x.ext}
                    role="menuitem"
                    href={x.href}
                    onClick={() => setMenu(false)}
                    className="flex items-center gap-2.5 rounded-xl px-3 py-2 text-[14px] hover:bg-sheet-2"
                  >
                    {x.icon} <span className="flex-1">{x.label}</span> <span className="font-mono text-[11.5px] text-faint">{x.ext}</span>
                  </a>
                ))}
              </div>
            )}
          </div>
          {job?.status === "done" && (
            <Link
              href={`/t/${job.id}`}
              className="inline-flex h-10 items-center gap-2 rounded-xl border border-line bg-sheet px-4 text-sm font-medium transition hover:border-line-2 hover:bg-sheet-2"
            >
              <SquarePen size={14} /> Correct the transcript
            </Link>
          )}
          <Button variant="ghost" onClick={() => setDiscard(true)} aria-label="Delete meeting" title="Delete meeting">
            <Trash2 size={15} />
          </Button>
        </div>
      </div>

      {/* phones: one column at a time */}
      <div role="tablist" aria-label="View" className="mt-6 inline-flex rounded-xl border border-line bg-sheet-2 p-0.5 lg:hidden">
        {(["notes", "transcript"] as const).map((t) => (
          <button
            key={t}
            role="tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={`h-8 rounded-[10px] px-4 text-[13px] font-medium capitalize ${tab === t ? "bg-sheet shadow-card" : "text-muted"}`}
          >
            {t}
          </button>
        ))}
      </div>

      <div className="mt-6 grid gap-8 lg:mt-8 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] lg:gap-12">
        <div className={`min-w-0 ${tab === "notes" ? "" : "hidden lg:block"}`}>
          {notes && meeting.summary_state !== "running" ? (
            <div className="animate-rise">
              <NotesBody notes={notes} meetingId={meeting.id} onSeek={audio.seek} />
              <p className="mt-8 flex flex-wrap items-center gap-x-2 gap-y-1 border-t border-line pt-4 text-[12.5px] text-muted">
                <Sparkles size={12} className="text-signal" />
                Written by {notes.model}
                {notes.source === "full" ? " from the full transcript" : " from the live transcript"}
                {notes.parts ? `, read in ${notes.parts} parts` : ""}.
                {refining && <span>Adding speaker labels next; the notes will update.</span>}
                <button type="button" onClick={rewrite} className="inline-flex items-center gap-1 font-medium text-ink-2 hover:underline">
                  <RefreshCw size={11} /> Write again
                </button>
              </p>
            </div>
          ) : (
            <NotesState meeting={meeting} settings={settings} onSetup={() => setSetup(true)} onRewrite={rewrite} />
          )}
          {meeting.notes.length > 0 && (
            <section className="mt-8 border-t border-line pt-5">
              <h2 className="mb-3 text-[13px] font-semibold tracking-wide text-ink-2 uppercase">Your notes</h2>
              <ul className="space-y-1.5 text-[14.5px]">
                {meeting.notes.map((n) => (
                  <li key={n.id} className="flex gap-2">
                    <button type="button" onClick={() => audio.seek(n.at)} className="font-mono text-[12px] text-faint tabular hover:text-ink">
                      {clock(n.at)}
                    </button>
                    <span>{n.kind === "mark" ? n.text || "Marked as important" : n.text}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>

        <div className={`min-w-0 lg:sticky lg:top-20 lg:h-[calc(100dvh-7rem)] ${tab === "transcript" ? "" : "hidden lg:flex"} flex flex-col`}>
          <div className="mb-3 flex items-center gap-3 rounded-2xl border border-line bg-sheet px-3 py-2 shadow-card">
            <button
              type="button"
              onClick={audio.toggle}
              aria-label={audio.playing ? "Pause" : "Play the recording"}
              className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-ink text-paper transition hover:bg-ink-2"
            >
              {audio.playing ? <Pause size={15} /> : <Play size={15} className="translate-x-px" />}
            </button>
            <input
              type="range"
              min={0}
              max={audio.dur || meeting.seconds || 1}
              step={0.1}
              value={audio.time}
              onChange={(e) => audio.jump(Number(e.target.value))}
              aria-label="Position in the recording"
              className="h-1 flex-1 cursor-pointer accent-[var(--signal)]"
            />
            <span className="font-mono text-[12px] text-muted tabular">
              {clock(audio.time)} / {clock(audio.dur || meeting.seconds)}
            </span>
          </div>
          {refining && (
            <p className="mb-2 flex items-center gap-2 text-[12.5px] text-muted" role="status">
              <Spinner className="h-3 w-3" /> Adding speaker labels to the full transcript ({Math.round((job!.progress.fraction || 0) * 100)}%)
            </p>
          )}
          <Transcript
            className="min-h-[300px] flex-1"
            segments={segments}
            notes={meeting.notes}
            live={false}
            speakers={speakers}
            activeId={activeId}
            onSeek={audio.seek}
            empty={<p className="py-10 text-center text-muted">Nothing was said that the model could hear.</p>}
          />
        </div>
      </div>

      <NoteSettingsDialog
        open={setup}
        onClose={() => setSetup(false)}
        onSaved={(s) => {
          setSettings(s);
          if (s.ready) {
            setSetup(false);
            void rewrite();
          }
        }}
      />
      <DiscardDialog open={discard} onClose={() => setDiscard(false)} id={meeting.id} />
    </div>
  );
}
