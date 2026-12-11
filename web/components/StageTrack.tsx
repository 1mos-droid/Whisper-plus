"use client";

import { Check, X } from "lucide-react";
import { stageIndex, stagesFor } from "@/lib/stages";
import type { Job } from "@/lib/types";

/** The pipeline as a row of stations; the current one shimmers. */
export function StageTrack({ job, compact = false }: { job: Job; compact?: boolean }) {
  const stages = stagesFor(job);
  const at = stageIndex(job);
  const failed = job.status === "failed";
  const cancelled = job.status === "cancelled";
  return (
    <ol className={`grid gap-1 ${compact ? "" : "gap-1.5"}`} style={{ gridTemplateColumns: `repeat(${stages.length}, minmax(0, 1fr))` }}>
      {stages.map((s, i) => {
        const done = i < at || job.status === "done";
        const current = i === at && job.status === "running";
        const broke = i === at && (failed || cancelled);
        // within recognition, fill the bar by chunk progress
        let fill = done ? 1 : 0;
        if (current && s.key === "asr") {
          fill = Math.min(Math.max((job.progress.fraction - 0.14) / (0.86 - 0.14), 0.04), 1);
        } else if (current) fill = 0.5;
        return (
          <li key={s.key} className="min-w-0" title={s.hint}>
            <div className={`relative h-1.5 overflow-hidden rounded-full ${broke ? "bg-del/25" : "bg-line"}`}>
              <div
                className={`absolute inset-y-0 left-0 rounded-full transition-[width] duration-500 ${
                  broke ? "bg-del" : done ? "bg-ink" : "bg-signal"
                }`}
                style={{ width: `${(broke ? 1 : fill) * 100}%` }}
              />
              {current && <div className="shimmer absolute inset-0" />}
            </div>
            {!compact && (
              <div
                className={`mt-2 flex items-center gap-1 truncate text-[11.5px] font-medium ${
                  current ? "text-signal" : broke ? "text-del" : done ? "text-ink-2" : "text-faint"
                }`}
              >
                {done && <Check size={11} strokeWidth={3} className="shrink-0" />}
                {broke && <X size={11} strokeWidth={3} className="shrink-0" />}
                <span className="truncate">{s.label}</span>
              </div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
