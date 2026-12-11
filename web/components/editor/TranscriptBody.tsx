"use client";

import { memo, useMemo } from "react";
import { AudioLines, CircleSlash, Pencil } from "lucide-react";
import { clock } from "@/lib/format";
import type { Correction, ReviewState } from "@/lib/types";

export interface BodyProps {
  state: ReviewState;
  speakerColor: (label: string | null) => string;
  speakerName: (label: string | null) => string;
  registerWord: (i: number, el: HTMLSpanElement | null) => void;
  onWord: (i: number, shift: boolean) => void;
  onSegment: (index: number) => void;
  onGap: (index: number) => void;
  onFix: (id: number) => void;
  onTime: (t: number) => void;
}

type Item = { kind: "seg"; start: number; index: number } | { kind: "gap"; start: number; index: number };

function confClass(c: number | null): string {
  if (c === null) return "";
  if (c < 0.5) return " low";
  if (c < 0.8) return " mid";
  return "";
}

/**
 * The transcript as a page: speaker turns, sentences, words. Rendered once
 * per server state; playback highlight and selection are applied to the
 * word elements directly (see Editor), so playing never re-renders this.
 */
export const TranscriptBody = memo(function TranscriptBody({
  state,
  speakerColor,
  speakerName,
  registerWord,
  onWord,
  onSegment,
  onGap,
  onFix,
  onTime,
}: BodyProps) {
  const { fixByStart, covered, segFix, gapFix } = useMemo(() => {
    const fixByStart = new Map<number, Correction>();
    const covered = new Set<number>();
    const segFix = new Map<number, Correction>();
    const gapFix = new Map<number, Correction>();
    for (const c of state.corrections) {
      if (c.target.kind === "words") {
        fixByStart.set(c.target.start, c);
        for (let i = c.target.start; i <= c.target.end; i++) covered.add(i);
      } else if (c.target.kind === "segment") segFix.set(c.target.index, c);
      else gapFix.set(c.target.index, c);
    }
    return { fixByStart, covered, segFix, gapFix };
  }, [state.corrections]);

  const items = useMemo<Item[]>(() => {
    const out: Item[] = state.segments.map((s) => ({ kind: "seg" as const, start: s.start, index: s.index }));
    state.skipped.forEach((g, i) => out.push({ kind: "gap", start: g.start, index: i }));
    return out.sort((a, b) => a.start - b.start || (a.kind === "gap" ? 1 : -1));
  }, [state.segments, state.skipped]);

  if (!state.segments.length && !state.skipped.length) {
    return (
      <div className="py-16 text-center">
        <CircleSlash className="mx-auto mb-3 text-faint" size={28} />
        <p className="font-display text-3xl">
          {state.status === "no_speech" ? "No speech was found" : "The model returned no text"}
        </p>
        <p className="mx-auto mt-2 max-w-md text-sm text-muted">
          {state.status === "no_speech"
            ? "The speech detector heard only silence, music or noise, so the model was never asked to invent words for it. Try a lower speech threshold if you know someone spoke."
            : "Audio was sent to the model, but every chunk came back empty. Try another model, or a lower speech threshold."}
        </p>
      </div>
    );
  }

  let lastSpeaker: string | null | undefined = undefined;
  return (
    <div className="space-y-1">
      {items.map((it) => {
        if (it.kind === "gap") {
          const g = state.skipped[it.index];
          const fix = gapFix.get(it.index);
          return (
            <div key={`g${it.index}`} className="grid grid-cols-[64px_minmax(0,1fr)] gap-x-5 py-2 sm:grid-cols-[76px_minmax(0,1fr)]">
              <button onClick={() => onTime(g.start)} className="pt-1 text-right font-mono text-[12px] text-faint tabular hover:text-ink">
                {clock(g.start)}
              </button>
              {fix ? (
                <button
                  data-fix={fix.id}
                  onClick={() => onFix(fix.id)}
                  className="w-fit rounded-xl border border-line px-3 py-2 text-left font-read text-[18px] leading-relaxed"
                >
                  {fix.edited ? (
                    <span className="fix-ins">{fix.edited}</span>
                  ) : (
                    <span className="font-sans text-[13.5px] text-muted">Checked: nothing said in this {g.seconds.toFixed(1)} s</span>
                  )}
                </button>
              ) : (
                <button
                  data-gap={it.index}
                  onClick={() => onGap(it.index)}
                  className="flex w-fit items-center gap-2 rounded-xl border border-dashed border-del/60 bg-del/5 px-3 py-2 text-left text-[13.5px] text-del transition hover:bg-del/10"
                >
                  <AudioLines size={15} />
                  Not transcribed: {g.seconds.toFixed(1)} s that may contain speech. Listen and check.
                </button>
              )}
            </div>
          );
        }
        const seg = state.segments[it.index];
        const turn = seg.speaker !== lastSpeaker;
        lastSpeaker = seg.speaker;
        const color = speakerColor(seg.speaker);
        let body: React.ReactNode;
        if (!seg.word_indices.length) {
          const fix = segFix.get(seg.index);
          body = fix ? (
            <span data-fix={fix.id} onClick={() => onFix(fix.id)} className="cursor-pointer">
              <span className="fix-del">{fix.original}</span> <span className="fix-ins">{fix.edited || "(deleted)"}</span>
            </span>
          ) : (
            <span
              data-seg={seg.index}
              onClick={() => onSegment(seg.index)}
              title="No word timings for this stretch: click to hear it and correct it as a whole"
              className="w approx"
            >
              {seg.text}
            </span>
          );
        } else {
          const parts: React.ReactNode[] = [];
          let prevText = "";
          for (const i of seg.word_indices) {
            const fix = fixByStart.get(i);
            if (fix) {
              parts.push(
                <span key={`f${fix.id}`}>
                  {parts.length ? " " : ""}
                  <span data-fix={fix.id} onClick={() => onFix(fix.id)} className="cursor-pointer rounded-sm">
                    <span className="fix-del">{fix.original}</span>
                    {fix.edited && <span className="fix-ins ml-1">{fix.edited}</span>}
                  </span>
                </span>,
              );
              prevText = "x";
              continue;
            }
            if (covered.has(i)) continue;
            const w = state.words[i];
            const t = w.text.trim();
            const tight = !prevText || /^[,.?!;:%)']/.test(t) || /[(']$/.test(prevText);
            prevText = t;
            parts.push(
              <span key={i}>
                {tight ? "" : " "}
                <span
                  ref={(el) => registerWord(i, el)}
                  data-i={i}
                  className={`w${w.approx ? " approx" : ""}${confClass(w.confidence)}`}
                  onClick={(e) => onWord(i, e.shiftKey)}
                >
                  {t}
                </span>
              </span>,
            );
          }
          body = parts;
        }
        return (
          <div key={`s${seg.index}`} className={turn ? "pt-5 first:pt-0" : ""}>
            {turn && seg.speaker && (
              <div className="mb-1.5 ml-[84px] flex items-center gap-2 sm:ml-[96px]">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: color }} />
                <span className="text-[13px] font-semibold tracking-tight" style={{ color }}>
                  {speakerName(seg.speaker)}
                </span>
              </div>
            )}
            <div className="group grid grid-cols-[64px_minmax(0,1fr)] gap-x-5 sm:grid-cols-[76px_minmax(0,1fr)]">
              <button
                onClick={() => onTime(seg.start)}
                className="h-fit pt-[7px] text-right font-mono text-[12px] text-faint tabular transition hover:text-ink"
                aria-label={`Play from ${clock(seg.start)}`}
              >
                {clock(seg.start)}
              </button>
              <p
                className="relative max-w-[68ch] border-l-2 py-0.5 pl-4 font-read text-[19px] leading-[1.75] text-ink"
                style={{ borderColor: seg.speaker ? `color-mix(in oklab, ${color} 45%, transparent)` : "transparent" }}
              >
                {body}
                {seg.approx && seg.word_indices.length === 0 && (
                  <Pencil size={12} className="ml-2 inline text-faint opacity-0 transition group-hover:opacity-100" />
                )}
              </p>
            </div>
          </div>
        );
      })}
    </div>
  );
});
