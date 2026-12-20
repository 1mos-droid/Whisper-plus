"use client";

/** A row of small bars that rise with the voice: proof the app hears you. */
export function LevelMeter({ level, label, muted = false }: { level: number; label?: string; muted?: boolean }) {
  // speech RMS sits around 0.02-0.2; a log scale makes quiet voices visible
  const db = level > 0 ? 20 * Math.log10(level) : -100;
  const v = Math.max(0, Math.min(1, (db + 55) / 45));
  const bars = 5;
  return (
    <span className="inline-flex items-center gap-1.5" title={label ? `${label} level` : "Input level"}>
      {label && <span className="text-[12px] font-medium text-muted">{label}</span>}
      <span className="flex h-4 items-end gap-[2px]" aria-hidden>
        {Array.from({ length: bars }, (_, i) => {
          const on = !muted && v > i / bars;
          return (
            <span
              key={i}
              className={`w-[3px] rounded-full transition-[height,background-color] duration-100 ${on ? "bg-signal" : "bg-line-2"}`}
              style={{ height: `${30 + i * 17.5}%` }}
            />
          );
        })}
      </span>
      <span className="sr-only">{muted ? "paused" : v > 0.15 ? "hearing sound" : "quiet"}</span>
    </span>
  );
}
