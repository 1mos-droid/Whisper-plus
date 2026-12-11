"use client";

import { useMemo, useState } from "react";
import { AlertTriangle, BookPlus, Gauge, Timer } from "lucide-react";
import { clock, duration as dur, plural } from "@/lib/format";
import type { Correction, Job, ReviewState } from "@/lib/types";

type Tab = "changes" | "speakers" | "insights";

interface Props {
  job: Job;
  state: ReviewState;
  speakerOrder: string[];
  speakerColor: (label: string | null) => string;
  speakerName: (label: string | null) => string;
  activeSeconds: number;
  onPickCorrection: (c: Correction) => void;
  onRevert: (id: number) => void;
  onRename: (label: string, name: string) => void;
  onJump: (t: number) => void;
}

export function Rail(p: Props) {
  const [tab, setTab] = useState<Tab>("changes");
  const tabs: { id: Tab; label: string; count?: number }[] = [
    { id: "changes", label: "Changes", count: p.state.corrections.length },
    { id: "speakers", label: "Speakers", count: p.speakerOrder.length || undefined },
    { id: "insights", label: "Insights" },
  ];
  return (
    <aside className="flex min-h-0 flex-col">
      <div role="tablist" aria-label="Transcript panels" className="flex gap-1 border-b border-line">
        {tabs.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            onClick={() => setTab(t.id)}
            className={`relative -mb-px flex items-center gap-1.5 px-3 py-2.5 text-[13.5px] font-medium transition ${
              tab === t.id ? "text-ink" : "text-muted hover:text-ink"
            }`}
          >
            {t.label}
            {t.count !== undefined && t.count > 0 && (
              <span className="rounded-full bg-sheet-2 px-1.5 text-[11px] text-muted tabular">{t.count}</span>
            )}
            {tab === t.id && <span className="absolute inset-x-2 -bottom-px h-[2px] rounded-full bg-ink" />}
          </button>
        ))}
      </div>
      <div className="min-h-0 flex-1 overflow-auto pt-4 pr-1 scroll-soft">
        {tab === "changes" && <Changes {...p} />}
        {tab === "speakers" && <Speakers {...p} />}
        {tab === "insights" && <Insights {...p} />}
      </div>
    </aside>
  );
}

function Changes({ state, activeSeconds, onPickCorrection, onRevert }: Props) {
  const g = state.gap_summary;
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-2">
        <Stat icon={<Timer size={13} />} label="Review time" value={clock(activeSeconds)} />
        <Stat icon={<Gauge size={13} />} label="Corrections" value={String(state.corrections.length)} />
      </div>
      {g.skipped_stretches > 0 && (
        <div className="rounded-xl border border-del/30 bg-del/5 p-3 text-[13px] leading-snug">
          <div className="mb-1 font-medium text-del">
            {plural(g.skipped_stretches, "stretch", "stretches")} the model never heard
          </div>
          <div className="text-ink-2">
            {g.speech_confirmed} with speech · {g.no_speech} silent · {g.not_yet_reviewed} to check
          </div>
          {g.speech_confirmed > 0 && (
            <div className="mt-1 text-muted">
              {g.total_gap_time_containing_confirmed_speech_s.toFixed(1)} s of gaps held speech you typed in
            </div>
          )}
        </div>
      )}
      {state.corrections.length === 0 ? (
        <div className="space-y-2 text-[13.5px] leading-relaxed text-muted">
          <p>Click any word to hear it. Shift-click to select a phrase, then type what was really said.</p>
          <p>The original stays visible, struck through, and every change can be undone.</p>
        </div>
      ) : (
        <ol className="divide-y divide-line">
          {state.corrections.map((c) => {
            const when =
              c.target.kind === "words"
                ? state.words[c.target.start]?.start
                : c.target.kind === "gap"
                  ? state.skipped[c.target.index]?.start
                  : state.segments[c.target.index]?.start;
            return (
              <li key={c.id} className="group flex items-start gap-2 py-2.5">
                <button onClick={() => onPickCorrection(c)} className="min-w-0 flex-1 text-left">
                  <div className="text-[14px] leading-snug">
                    {c.original && <span className="fix-del">{c.original}</span>}{" "}
                    {c.edited ? (
                      <span className="text-fix">{c.edited}</span>
                    ) : (
                      <span className="text-muted italic">{c.target.kind === "gap" ? "nothing said" : "deleted"}</span>
                    )}
                  </div>
                  <div className="mt-0.5 flex items-center gap-2 text-[11.5px] text-muted">
                    <span className="font-mono tabular">{clock(when)}</span>
                    {c.added_to_glossary && (
                      <span className="inline-flex items-center gap-1 text-fix">
                        <BookPlus size={11} /> glossary
                      </span>
                    )}
                  </div>
                </button>
                <button
                  onClick={() => onRevert(c.id)}
                  className="rounded-md px-1.5 py-0.5 text-[12px] text-muted opacity-0 transition group-hover:opacity-100 hover:bg-sheet-2 hover:text-ink focus:opacity-100"
                >
                  Undo
                </button>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

function Stat({ icon, label, value }: { icon: React.ReactNode; label: string; value: string }) {
  return (
    <div className="rounded-xl border border-line bg-sheet px-3 py-2.5">
      <div className="flex items-center gap-1.5 text-[11.5px] text-muted">
        {icon}
        {label}
      </div>
      <div className="mt-0.5 font-mono text-[18px] tabular">{value}</div>
    </div>
  );
}

function SpeakerRow({
  label,
  color,
  name,
  seconds,
  share,
  first,
  onRename,
  onJump,
}: {
  label: string;
  color: string;
  name: string;
  seconds: number;
  share: number;
  first: number;
  onRename: (name: string) => void;
  onJump: () => void;
}) {
  // keyed by name in the list, so a rename from elsewhere resets the box
  const [value, setValue] = useState(name === label ? "" : name);
  const commit = () => {
    if ((value.trim() || label) !== name) onRename(value.trim());
  };
  return (
    <li className="py-3">
      <div className="flex items-center gap-2.5">
        <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: color }} />
        <input
          value={value}
          placeholder={label}
          onChange={(e) => setValue(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
            if (e.key === "Escape") {
              setValue(name === label ? "" : name);
              (e.target as HTMLInputElement).blur();
            }
          }}
          aria-label={`Name for ${label}`}
          className="h-8 min-w-0 flex-1 rounded-lg border border-transparent bg-transparent px-2 text-[14px] font-medium placeholder:text-ink-2 hover:border-line focus:border-ink focus:bg-sheet focus:outline-none"
        />
        <button onClick={onJump} className="font-mono text-[11.5px] text-muted tabular hover:text-ink" title="Jump to their first words">
          {clock(first)}
        </button>
      </div>
      <div className="mt-2 flex items-center gap-2 pl-[22px]">
        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line">
          <div className="h-full rounded-full" style={{ width: `${share * 100}%`, background: color }} />
        </div>
        <span className="w-24 text-right text-[12px] text-muted tabular">
          {dur(seconds)} · {Math.round(share * 100)}%
        </span>
      </div>
    </li>
  );
}

function Speakers({ state, speakerOrder, speakerColor, speakerName, onRename, onJump }: Props) {
  const stats = useMemo(() => {
    const m = new Map<string, { seconds: number; first: number; words: number }>();
    for (const s of state.segments) {
      if (!s.speaker) continue;
      const v = m.get(s.speaker) ?? { seconds: 0, first: s.start, words: 0 };
      v.seconds += Math.max(s.end - s.start, 0);
      v.words += s.word_indices.length;
      v.first = Math.min(v.first, s.start);
      m.set(s.speaker, v);
    }
    return m;
  }, [state.segments]);
  const total = [...stats.values()].reduce((n, v) => n + v.seconds, 0) || 1;
  if (!speakerOrder.length) {
    return (
      <p className="text-[13.5px] leading-relaxed text-muted">
        Speakers weren&rsquo;t labelled for this recording. Transcribe it again with &ldquo;Label speakers&rdquo; on to see who
        said what.
      </p>
    );
  }
  return (
    <div>
      <p className="mb-1 text-[13px] text-muted">Name a speaker and the name is used everywhere, including exports.</p>
      <ul className="divide-y divide-line">
        {speakerOrder.map((label) => {
          const s = stats.get(label) ?? { seconds: 0, first: 0, words: 0 };
          return (
            <SpeakerRow
              key={`${label}:${speakerName(label)}`}
              label={label}
              color={speakerColor(label)}
              name={speakerName(label)}
              seconds={s.seconds}
              share={s.seconds / total}
              first={s.first}
              onRename={(n) => onRename(label, n)}
              onJump={() => onJump(s.first)}
            />
          );
        })}
      </ul>
      <TurnStrip state={state} speakerColor={speakerColor} onJump={onJump} />
    </div>
  );
}

/** Who spoke when, as one strip. */
function TurnStrip({
  state,
  speakerColor,
  onJump,
}: {
  state: ReviewState;
  speakerColor: (l: string | null) => string;
  onJump: (t: number) => void;
}) {
  const d = state.duration || 1;
  return (
    <div className="mt-4">
      <div className="mb-1.5 text-[11.5px] font-medium tracking-wider text-muted uppercase">Conversation</div>
      <div className="relative h-6 overflow-hidden rounded-md bg-line/60">
        {state.segments.map((s) =>
          s.speaker ? (
            <button
              key={s.index}
              onClick={() => onJump(s.start)}
              className="absolute inset-y-0 transition hover:brightness-110"
              style={{ left: `${(s.start / d) * 100}%`, width: `max(2px, ${((s.end - s.start) / d) * 100}%)`, background: speakerColor(s.speaker) }}
              aria-label={`${s.speaker} at ${clock(s.start)}`}
            />
          ) : null,
        )}
      </div>
      <div className="mt-1 flex justify-between font-mono text-[10.5px] text-faint tabular">
        <span>0:00</span>
        <span>{clock(state.duration)}</span>
      </div>
    </div>
  );
}

const STAGE_LABELS: Record<string, string> = {
  normalise: "Prepare audio",
  vad: "Find speech",
  skip_check: "Skip check",
  asr: "Recognise",
  diarize_wait: "Speakers",
  cleanup: "Cleanup",
};

function Insights({ job, state }: Props) {
  const s = job.summary;
  const words = state.words.length;
  const speech = state.segments.reduce((n, x) => n + Math.max(x.end - x.start, 0), 0);
  const wpm = speech > 10 ? Math.round(words / (speech / 60)) : null;
  const timings = s?.timings ?? {};
  const stageRows = Object.keys(STAGE_LABELS)
    .filter((k) => typeof timings[k] === "number")
    .map((k) => [k, timings[k] as number] as [string, number]);
  const maxT = Math.max(...stageRows.map(([, v]) => v), 0.001);
  const t = state.timing;
  const lowConf = state.words.filter((w) => w.confidence !== null && w.confidence < 0.5).length;
  return (
    <div className="space-y-6 text-[13.5px]">
      <dl className="grid grid-cols-2 gap-2">
        <Stat icon={null} label="Length" value={clock(state.duration)} />
        <Stat icon={null} label="Words" value={words.toLocaleString()} />
        <Stat icon={null} label="Speaking pace" value={wpm ? `${wpm}/min` : "—"} />
        <Stat
          icon={null}
          label="Faster than real time"
          value={typeof timings.rtfx === "number" ? `${timings.rtfx}×` : "—"}
        />
      </dl>

      {stageRows.length > 0 && (
        <section>
          <h3 className="mb-2 text-[11.5px] font-medium tracking-wider text-muted uppercase">Where the time went</h3>
          <ul className="space-y-1.5">
            {stageRows.map(([k, v]) => (
              <li key={k} className="grid grid-cols-[110px_1fr_52px] items-center gap-2">
                <span className="truncate text-ink-2">{STAGE_LABELS[k]}</span>
                <span className="h-1.5 overflow-hidden rounded-full bg-line">
                  <span className="block h-full rounded-full bg-ink" style={{ width: `${(v / maxT) * 100}%` }} />
                </span>
                <span className="text-right font-mono text-[12px] text-muted tabular">{v.toFixed(1)} s</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="space-y-1.5 text-ink-2">
        <h3 className="mb-2 text-[11.5px] font-medium tracking-wider text-muted uppercase">Model</h3>
        <p>
          {state.model}
          {job.settings.glossary && <> with the <b className="font-medium">{job.settings.glossary}</b> glossary</>}
        </p>
        {s?.mean_confidence != null && (
          <p>
            Average word confidence {Math.round(s.mean_confidence * 100)}%
            {lowConf > 0 && <span className="text-muted"> · {plural(lowConf, "doubtful word")} (press C to show them)</span>}
          </p>
        )}
        {s && s.empty_chunks > 0 && (
          <p className="text-muted">
            {plural(s.empty_chunks, "chunk")} sent to the model came back empty. That may be noise, or missed words.
          </p>
        )}
      </section>

      <section className="space-y-1.5 text-ink-2">
        <h3 className="mb-2 text-[11.5px] font-medium tracking-wider text-muted uppercase">This review</h3>
        <p>
          {clock(t.active_seconds)} active, of which {clock(t.listening_seconds)} listening
        </p>
        <p>
          First edit after {t.first_edit_active_seconds === null ? "—" : clock(t.first_edit_active_seconds)} ·{" "}
          {plural(t.sittings, "sitting")}
        </p>
      </section>

      {state.warnings.length > 0 && (
        <section>
          <h3 className="mb-2 text-[11.5px] font-medium tracking-wider text-muted uppercase">Notes from the pipeline</h3>
          <ul className="space-y-2">
            {state.warnings.map((w, i) => (
              <li key={i} className="flex gap-2 text-ink-2">
                <AlertTriangle size={14} className="mt-0.5 shrink-0 text-warn" />
                <span>{w}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
