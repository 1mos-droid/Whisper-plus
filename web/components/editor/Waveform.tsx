"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { clock } from "@/lib/format";
import type { Correction, Gap, Peaks, StateSegment, StateWord } from "@/lib/types";
import type { Player } from "./usePlayer";

interface Props {
  peaks: Peaks | null;
  duration: number;
  segments: StateSegment[];
  words: StateWord[];
  gaps: Gap[];
  corrections: Correction[];
  speakerColor: (label: string | null) => string;
  player: Player;
}

const BAR = 3;
const GAP = 2;

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
}

/** Canvas can't read var(--x): resolve it to the colour it stands for. */
function resolve(color: string): string {
  const m = /^var\((--[\w-]+)\)$/.exec(color.trim());
  return m ? cssVar(m[1]) : color;
}

/**
 * The whole recording at a glance: loudness bars coloured by speaker,
 * stretches the model never heard hatched in red, corrections as ticks,
 * and a playhead. Click or drag to move through the recording.
 */
export function Waveform({ peaks, duration, segments, words, gaps, corrections, speakerColor, player }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const base = useRef<HTMLCanvasElement>(null);
  const played = useRef<HTMLCanvasElement>(null);
  const clip = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<{ x: number; t: number } | null>(null);
  const [theme, setTheme] = useState(0);
  const dragging = useRef(false);
  const H = 72;

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    const mo = new MutationObserver(() => setTheme((n) => n + 1));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => {
      ro.disconnect();
      mo.disconnect();
    };
  }, []);

  // speaker at a time, by binary search over segment starts
  const speakerAt = useMemo(() => {
    const segs = [...segments].sort((a, b) => a.start - b.start);
    return (t: number): string | null | undefined => {
      let lo = 0;
      let hi = segs.length - 1;
      let best = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (segs[mid].start <= t) {
          best = mid;
          lo = mid + 1;
        } else hi = mid - 1;
      }
      if (best < 0 || t > segs[best].end + 0.6) return undefined; // not speech
      return segs[best].speaker;
    };
  }, [segments]);

  useEffect(() => {
    if (!width || !base.current || !played.current) return;
    const dpr = window.devicePixelRatio || 1;
    const n = Math.max(1, Math.floor(width / (BAR + GAP)));
    const values: number[] = new Array(n).fill(0);
    if (peaks && peaks.peaks.length) {
      const p = peaks.peaks;
      for (let i = 0; i < n; i++) {
        const a = Math.floor((i / n) * p.length);
        const b = Math.max(a + 1, Math.floor(((i + 1) / n) * p.length));
        let m = 0;
        for (let k = a; k < b && k < p.length; k++) m = Math.max(m, p[k]);
        values[i] = m;
      }
    } else if (duration > 0) {
      // no envelope: draw where words are, so the map still means something
      for (const w of words) {
        const i = Math.min(n - 1, Math.floor((w.start / duration) * n));
        values[i] = 0.55;
      }
    }
    const faint = cssVar("--line-2");
    const ink = cssVar("--ink");
    const muted = cssVar("--faint");
    const colors = new Map<string, string>();
    for (const sg of segments) if (sg.speaker && !colors.has(sg.speaker)) colors.set(sg.speaker, resolve(speakerColor(sg.speaker)));
    for (const [canvas, full] of [
      [base.current, false],
      [played.current, true],
    ] as const) {
      canvas.width = width * dpr;
      canvas.height = H * dpr;
      canvas.style.width = `${width}px`;
      canvas.style.height = `${H}px`;
      const ctx = canvas.getContext("2d")!;
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, H);
      for (let i = 0; i < n; i++) {
        const t = ((i + 0.5) / n) * duration;
        const spk = speakerAt(t);
        const h = Math.max(2, Math.pow(values[i], 0.8) * (H - 8));
        let color = faint;
        let alpha = 1;
        if (spk === undefined) {
          color = full ? muted : faint;
          alpha = full ? 0.6 : 1;
        } else if (spk) {
          color = colors.get(spk) ?? ink;
          alpha = full ? 1 : 0.3;
        } else if (full) color = ink;
        ctx.fillStyle = color;
        ctx.globalAlpha = alpha;
        const x = i * (BAR + GAP);
        ctx.beginPath();
        ctx.roundRect(x, (H - h) / 2, BAR, h, 1.5);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
  }, [width, peaks, duration, words, segments, speakerAt, speakerColor, theme]);

  useEffect(
    () =>
      player.onFrame((t) => {
        const f = duration ? Math.min(t / duration, 1) : 0;
        if (clip.current) clip.current.style.width = `${f * 100}%`;
        if (head.current) head.current.style.transform = `translateX(${f * width}px)`;
      }),
    [player, duration, width],
  );

  const timeAt = (clientX: number) => {
    const r = wrap.current!.getBoundingClientRect();
    return Math.min(Math.max((clientX - r.left) / r.width, 0), 1) * duration;
  };

  return (
    <div className="relative select-none">
      <div
        ref={wrap}
        role="slider"
        tabIndex={0}
        aria-label="Position in recording"
        aria-valuemin={0}
        aria-valuemax={Math.round(duration)}
        aria-valuenow={Math.round(player.time)}
        aria-valuetext={`${clock(player.time)} of ${clock(duration)}`}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") player.seek(player.now() - 5);
          else if (e.key === "ArrowRight") player.seek(player.now() + 5);
          else return;
          e.preventDefault();
          e.stopPropagation();
        }}
        onPointerDown={(e) => {
          dragging.current = true;
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
          player.seek(timeAt(e.clientX));
        }}
        onPointerMove={(e) => {
          const r = wrap.current!.getBoundingClientRect();
          setHover({ x: e.clientX - r.left, t: timeAt(e.clientX) });
          if (dragging.current) player.seek(timeAt(e.clientX));
        }}
        onPointerUp={() => (dragging.current = false)}
        onPointerLeave={() => setHover(null)}
        className="relative cursor-pointer rounded-xl"
        style={{ height: H }}
      >
        <canvas ref={base} className="absolute inset-0" />
        <div ref={clip} className="absolute inset-y-0 left-0 overflow-hidden" style={{ width: 0 }}>
          <canvas ref={played} className="absolute inset-y-0 left-0" />
        </div>
        {duration > 0 &&
          gaps.map((g, i) => (
            <div
              key={i}
              title={`Not transcribed: ${g.seconds.toFixed(1)} s that may contain speech`}
              className="absolute inset-y-1 rounded-md border border-del/50"
              style={{
                left: `${(g.start / duration) * 100}%`,
                width: `max(4px, ${((g.end - g.start) / duration) * 100}%)`,
                background:
                  "repeating-linear-gradient(135deg, color-mix(in oklab, var(--del) 22%, transparent) 0 3px, transparent 3px 7px)",
              }}
            />
          ))}
        {duration > 0 &&
          corrections.map((c) => {
            const t =
              c.target.kind === "words"
                ? words[c.target.start]?.start
                : c.target.kind === "gap"
                  ? gaps[c.target.index]?.start
                  : segments[c.target.index]?.start;
            if (t === undefined) return null;
            return (
              <div
                key={c.id}
                className="pointer-events-none absolute -bottom-1 h-2 w-[3px] -translate-x-1/2 rounded-full bg-fix"
                style={{ left: `${(t / duration) * 100}%` }}
              />
            );
          })}
        <div ref={head} className="pointer-events-none absolute inset-y-0 left-0 w-0">
          <div className="absolute -inset-y-1 -left-px w-[2px] rounded-full bg-signal" />
          <div className="absolute -top-1.5 -left-[4px] h-2.5 w-2.5 rounded-full bg-signal" />
        </div>
        {hover && (
          <div
            className="pointer-events-none absolute -top-7 -translate-x-1/2 rounded-md bg-ink px-1.5 py-0.5 font-mono text-[11px] text-paper tabular"
            style={{ left: hover.x }}
          >
            {clock(hover.t)}
          </div>
        )}
      </div>
    </div>
  );
}
