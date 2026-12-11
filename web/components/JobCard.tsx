"use client";

import Link from "next/link";
import { AlertTriangle, Clock3, FileAudio2, RotateCcw, Trash2, Users, X } from "lucide-react";
import { api } from "@/lib/api";
import { clock, duration, plural, relative, speakerVar } from "@/lib/format";
import { useNow } from "@/lib/hooks";
import { useLive, useToast } from "@/lib/live";
import { statusWord } from "@/lib/stages";
import type { Job } from "@/lib/types";
import { StageTrack } from "./StageTrack";
import { Pill } from "./ui";

export function StatusPill({ job }: { job: Job }) {
  const word = statusWord(job);
  switch (job.status) {
    case "running":
      return (
        <Pill tone="signal">
          <span className="h-1.5 w-1.5 animate-pulse-dot rounded-full bg-signal" /> Transcribing
        </Pill>
      );
    case "queued":
      return <Pill tone="warn">{word}</Pill>;
    case "failed":
      return <Pill tone="del">Failed</Pill>;
    case "cancelled":
      return <Pill>Cancelled</Pill>;
    default:
      return job.summary?.status && job.summary.status !== "ok" ? <Pill tone="warn">{word}</Pill> : <Pill tone="ok">Ready</Pill>;
  }
}

function Elapsed({ since }: { since?: string }) {
  const now = useNow(1000);
  if (!since) return null;
  return <span className="font-mono tabular">{clock((now - new Date(since).getTime()) / 1000)}</span>;
}

export function useJobActions(job: Job) {
  const toast = useToast();
  const { upsert, drop } = useLive();
  return {
    cancel: async () => {
      try {
        upsert(await api.cancel(job.id));
      } catch (e) {
        toast((e as Error).message, "error");
      }
    },
    retry: async () => {
      try {
        upsert(await api.retry(job.id));
        toast("Queued again", "ok");
      } catch (e) {
        toast((e as Error).message, "error");
      }
    },
    remove: async () => {
      if (!confirm(`Delete “${job.title}” and its transcript? This can't be undone.`)) return false;
      try {
        await api.remove(job.id);
        drop(job.id);
        toast("Deleted");
        return true;
      } catch (e) {
        toast((e as Error).message, "error");
        return false;
      }
    },
  };
}

/** A recording in the queue or the library. */
export function JobCard({ job, index = 0 }: { job: Job; index?: number }) {
  const act = useJobActions(job);
  const speakers = job.summary?.speakers ?? [];
  const active = job.status === "running" || job.status === "queued";
  return (
    <article
      className="group relative animate-rise rounded-2xl border border-line bg-sheet p-4 shadow-card transition hover:-translate-y-0.5 hover:border-line-2 sm:p-5"
      style={{ animationDelay: `${Math.min(index, 8) * 40}ms` }}
    >
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <Link href={`/t/${job.id}`} className="block after:absolute after:inset-0 after:rounded-2xl">
            <h3 className="truncate text-[15px] font-semibold tracking-tight">{job.title}</h3>
          </Link>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] text-muted">
            {job.summary ? (
              <span className="inline-flex items-center gap-1">
                <Clock3 size={12} /> {duration(job.summary.duration)}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1">
                <FileAudio2 size={12} /> {job.file_name}
              </span>
            )}
            {speakers.length > 0 && (
              <span className="inline-flex items-center gap-1.5">
                <span className="flex -space-x-1">
                  {speakers.slice(0, 5).map((s, i) => (
                    <span key={s.label} className="h-2.5 w-2.5 rounded-full ring-2 ring-sheet" style={{ background: speakerVar(i) }} />
                  ))}
                </span>
                {plural(speakers.length, "speaker")}
              </span>
            )}
            {job.summary && job.summary.words > 0 && <span>{plural(job.summary.words, "word")}</span>}
            <span>{relative(job.created_at)}</span>
          </div>
        </div>
        <StatusPill job={job} />
      </div>

      {active && (
        <div className="mt-4">
          <StageTrack job={job} compact={job.status === "queued"} />
          <div className="mt-2.5 flex items-center justify-between gap-3 text-[12.5px]">
            <span className="truncate text-ink-2">{statusWord(job)}</span>
            <span className="flex shrink-0 items-center gap-3 text-muted">
              {job.status === "running" && <Elapsed since={job.started_at} />}
              <button
                onClick={act.cancel}
                className="relative z-10 inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 hover:bg-sheet-2 hover:text-ink"
              >
                <X size={12} /> Cancel
              </button>
            </span>
          </div>
        </div>
      )}

      {job.status === "done" && job.summary?.preview && (
        <p className="mt-3 line-clamp-2 font-read text-[15px] leading-relaxed text-ink-2">{job.summary.preview}</p>
      )}

      {job.status === "failed" && (
        <div className="mt-3 flex items-start gap-2 rounded-xl bg-del/8 p-3 text-[13px] text-del">
          <AlertTriangle size={15} className="mt-0.5 shrink-0" />
          <span className="line-clamp-3">{job.error || "Something went wrong."}</span>
        </div>
      )}

      {(job.status === "failed" || job.status === "cancelled" || job.status === "done") && (
        <div className="relative z-10 mt-3 flex justify-end gap-1 opacity-100 transition sm:opacity-0 sm:group-focus-within:opacity-100 sm:group-hover:opacity-100">
          {job.status !== "done" && (
            <button onClick={act.retry} className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[12.5px] text-muted hover:bg-sheet-2 hover:text-ink">
              <RotateCcw size={12} /> Try again
            </button>
          )}
          <button onClick={act.remove} className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[12.5px] text-muted hover:bg-del/8 hover:text-del">
            <Trash2 size={12} /> Delete
          </button>
        </div>
      )}
      {speakers.length === 0 && job.settings.diarize && job.status === "done" && job.summary?.status === "partial" && (
        <p className="mt-2 inline-flex items-center gap-1 text-[12px] text-warn">
          <Users size={12} /> Speakers couldn&rsquo;t be labelled
        </p>
      )}
    </article>
  );
}
