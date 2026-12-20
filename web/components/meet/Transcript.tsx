"use client";

import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, Flag, StickyNote } from "lucide-react";
import { clock, speakerVar } from "@/lib/format";
import type { MeetingNote, PartialLine, Segment } from "@/lib/meet";

interface Turn {
  key: string;
  speaker?: string;
  start: number;
  segments: Segment[];
}

/** One speaker's sentences that follow on closely read as one paragraph.
 *  Without speaker labels (a room) a pause starts a new paragraph, so the
 *  page still shows who-said-what in rhythm. */
function toTurns(segments: Segment[]): Turn[] {
  const turns: Turn[] = [];
  for (const s of segments) {
    const last = turns[turns.length - 1];
    const prev = last?.segments[last.segments.length - 1];
    const gap = s.speaker ? 8 : 0.9;
    if (last && last.speaker === s.speaker && prev && s.start - prev.end < gap && last.segments.length < 8) {
      last.segments.push(s);
    } else {
      turns.push({ key: `t${s.id}`, speaker: s.speaker, start: s.start, segments: [s] });
    }
  }
  return turns;
}

const TurnView = memo(function TurnView({
  turn,
  color,
  showSpeaker,
  activeId,
  onSeek,
}: {
  turn: Turn;
  color: string;
  showSpeaker: boolean;
  activeId: number | null;
  onSeek?: (t: number) => void;
}) {
  return (
    <div className="group grid grid-cols-[52px_1fr] gap-x-3 py-2.5 sm:grid-cols-[64px_1fr]">
      <button
        type="button"
        onClick={() => onSeek?.(turn.start)}
        disabled={!onSeek}
        className="h-fit pt-[5px] text-left font-mono text-[12px] text-faint tabular transition enabled:hover:text-ink"
        aria-label={onSeek ? `Play from ${clock(turn.start)}` : undefined}
      >
        {clock(turn.start)}
      </button>
      <div>
        {showSpeaker && turn.speaker && (
          <div className="mb-0.5 flex items-center gap-1.5 text-[12.5px] font-semibold" style={{ color }}>
            <span className="h-2 w-2 rounded-full" style={{ background: color }} aria-hidden />
            {turn.speaker}
          </div>
        )}
        <p className="font-read text-[18px] leading-[1.6] text-ink">
          {turn.segments.map((s) => (
            <span
              key={s.id}
              data-seg={s.id}
              onClick={onSeek ? () => onSeek(s.start) : undefined}
              className={`rounded-[4px] transition-colors ${onSeek ? "cursor-pointer hover:bg-sheet-2" : ""} ${
                activeId === s.id ? "bg-karaoke/70" : ""
              }`}
            >
              {s.text}{" "}
            </span>
          ))}
        </p>
      </div>
    </div>
  );
});

/** The transcript, newest at the bottom. While live it follows the newest
 *  words unless you scroll up to read; then a button brings you back. */
export function Transcript({
  segments,
  partial,
  notes,
  live,
  speakers,
  activeId = null,
  onSeek,
  empty,
  className = "",
}: {
  segments: Segment[];
  partial?: PartialLine;
  notes?: MeetingNote[];
  live: boolean;
  speakers: string[];
  activeId?: number | null;
  onSeek?: (t: number) => void;
  empty?: React.ReactNode;
  className?: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [follow, setFollow] = useState(true);
  const turns = useMemo(() => toTurns(segments), [segments]);

  // marks and notes go between the turns, at their moment
  const items = useMemo(() => {
    const out: ({ kind: "turn"; turn: Turn; i: number } | { kind: "note"; note: MeetingNote })[] = [];
    const ns = [...(notes ?? [])].sort((a, b) => a.at - b.at);
    let k = 0;
    turns.forEach((turn, i) => {
      while (k < ns.length && ns[k].at < turn.start) out.push({ kind: "note", note: ns[k++] });
      out.push({ kind: "turn", turn, i });
    });
    while (k < ns.length) out.push({ kind: "note", note: ns[k++] });
    return out;
  }, [turns, notes]);

  useLayoutEffect(() => {
    const el = box.current;
    if (el && live && follow) el.scrollTop = el.scrollHeight;
  }, [items, partial?.text, live, follow]);

  useEffect(() => {
    if (activeId === null || live) return;
    const el = box.current?.querySelector(`[data-seg="${activeId}"]`);
    el?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [activeId, live]);

  const onScroll = () => {
    const el = box.current;
    if (!el) return;
    setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 80);
  };

  const color = (who?: string) => speakerVar(who ? speakers.indexOf(who) % 8 : -1);
  // A partial that the last final sentence already covers is a leftover
  // from a moment ago: don't show the same words twice.
  const last = segments[segments.length - 1];
  const showPartial = !!partial?.text && !(last && (partial.start ?? 0) < last.end - 0.05);
  const hasText = segments.length > 0 || showPartial;

  return (
    <div className={`relative min-h-0 ${className}`}>
      <div ref={box} onScroll={onScroll} className="h-full overflow-y-auto px-1 pb-6 scroll-soft" aria-live="off">
        {!hasText && empty}
        {items.map((it, idx) =>
          it.kind === "note" ? (
            <div key={`n${it.note.id}`} className="grid grid-cols-[52px_1fr] gap-x-3 py-1.5 sm:grid-cols-[64px_1fr]">
              <span className="pt-[3px] font-mono text-[12px] text-faint tabular">{clock(it.note.at)}</span>
              <span className="inline-flex w-fit items-center gap-1.5 rounded-lg bg-signal-soft px-2.5 py-1 text-[13px] text-ink-2">
                {it.note.kind === "mark" ? <Flag size={12} className="text-signal" /> : <StickyNote size={12} className="text-signal" />}
                {it.note.kind === "mark" ? it.note.text || "Marked as important" : it.note.text}
              </span>
            </div>
          ) : (
            <TurnView
              key={it.turn.key}
              turn={it.turn}
              color={color(it.turn.speaker)}
              showSpeaker={
                !!it.turn.speaker && (it.i === 0 || turns[it.i - 1].speaker !== it.turn.speaker || idx === 0)
              }
              activeId={activeId}
              onSeek={onSeek}
            />
          ),
        )}
        {live && showPartial && partial && (
          <div className="grid grid-cols-[52px_1fr] gap-x-3 py-2.5 sm:grid-cols-[64px_1fr]">
            <span className="pt-[5px] font-mono text-[12px] text-faint tabular">{clock(partial.start)}</span>
            <p className="font-read text-[18px] leading-[1.6] text-muted italic">
              {partial.text}
              <span className="ml-1 inline-block h-[1.05em] w-[2px] translate-y-[3px] animate-pulse-dot bg-signal" aria-hidden />
            </p>
          </div>
        )}
      </div>
      {live && !follow && (
        <button
          type="button"
          onClick={() => {
            setFollow(true);
            box.current?.scrollTo({ top: box.current.scrollHeight, behavior: "smooth" });
          }}
          className="absolute bottom-4 left-1/2 inline-flex -translate-x-1/2 animate-rise items-center gap-1.5 rounded-full bg-ink px-4 py-2 text-[13px] font-medium text-paper shadow-float"
        >
          <ArrowDown size={14} /> Back to live
        </button>
      )}
    </div>
  );
}
