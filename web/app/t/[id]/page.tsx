"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { ArrowLeft, RefreshCw, Square, Trash2 } from "lucide-react";
import { Editor, RedoDialog } from "@/components/editor/Editor";
import { StageTrack } from "@/components/StageTrack";
import { Button, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { bytes, clock, relative } from "@/lib/format";
import { useNow, useSystem } from "@/lib/hooks";
import { useJob, useLive, useToast } from "@/lib/live";
import { statusWord } from "@/lib/stages";
import type { Job } from "@/lib/types";

export default function TranscriptPage() {
  const { id } = useParams<{ id: string }>();
  const live = useJob(id);
  const { loaded, upsert } = useLive();
  const [missing, setMissing] = useState(false);

  // the live store has every job, but a deep link can arrive before the snapshot
  useEffect(() => {
    if (live || !loaded) return;
    api
      .job(id)
      .then(upsert)
      .catch(() => setMissing(true));
  }, [id, live, loaded, upsert]);

  useEffect(() => {
    if (live) document.title = `${live.title} · whisper+`;
  }, [live]);

  if (missing) {
    return (
      <div className="mx-auto max-w-xl px-6 py-28 text-center">
        <p className="font-display text-4xl">Nothing here</p>
        <p className="mt-2 text-muted">This transcript was deleted, or the link is wrong.</p>
        <Link href="/" className="mt-6 inline-block underline underline-offset-4">
          Back to the studio
        </Link>
      </div>
    );
  }
  if (!live) {
    return (
      <div className="flex justify-center py-32">
        <Spinner />
      </div>
    );
  }
  if (live.status === "done") return <Editor key={`${live.id}-${live.finished_at}`} job={live} />;
  return <ProgressView job={live} />;
}

function ProgressView({ job }: { job: Job }) {
  const router = useRouter();
  const toast = useToast();
  const now = useNow(1000);
  const { info } = useSystem();
  const [redo, setRedo] = useState(false);
  const logRef = useRef<HTMLPreElement>(null);
  const model = info?.models.find((m) => m.id === job.settings.model);
  const running = job.status === "running";
  const elapsed = job.started_at ? (now - Date.parse(job.started_at)) / 1000 : 0;

  // a rough finish time from progress so far, once there is enough to go on
  const f = job.progress?.fraction ?? 0;
  const eta = running && f > 0.2 && elapsed > 5 ? (elapsed / f) * (1 - f) : null;

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [job.log?.length]);

  const act = async (fn: () => Promise<unknown>, done?: string) => {
    try {
      await fn();
      if (done) toast(done, "ok");
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };

  return (
    <div className="mx-auto max-w-[860px] px-4 pt-6 pb-24 sm:px-6">
      <Link href="/" className="inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-ink">
        <ArrowLeft size={14} /> Studio
      </Link>
      <h1 className="mt-3 font-display text-[44px] leading-tight tracking-tight sm:text-[56px]">{job.title}</h1>
      <p className="mt-1 text-[13.5px] text-muted">
        {job.file_name} · {bytes(job.size)} · {model?.name ?? job.settings.model} · added {relative(job.created_at)}
      </p>

      <section className="mt-10 rounded-3xl border border-line bg-sheet p-6 shadow-card sm:p-8">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <div>
            <div
              className={`text-[12px] font-medium tracking-wider uppercase ${
                job.status === "failed" ? "text-del" : job.status === "cancelled" ? "text-muted" : "text-signal"
              }`}
            >
              {job.status === "queued" ? "Waiting" : job.status === "running" ? "Transcribing" : job.status}
            </div>
            <div className="mt-1 font-display text-[30px] leading-tight">{statusWord(job)}</div>
          </div>
          {running && (
            <div className="text-right font-mono text-[13px] text-muted tabular">
              <div>{clock(elapsed)} elapsed</div>
              {eta !== null && <div>about {clock(eta)} to go</div>}
            </div>
          )}
        </div>
        <div className="mt-6">
          <StageTrack job={job} />
        </div>

        {job.status === "queued" && (
          <p className="mt-6 text-[14px] text-ink-2">
            {job.queue_position > 1
              ? `${job.queue_position - 1} recording${job.queue_position === 2 ? " is" : "s are"} ahead of this one. Recordings are transcribed one at a time so each gets the whole machine.`
              : "This is next. It will start as soon as the engine is free."}
          </p>
        )}
        {job.status === "failed" && job.error && (
          <div className="mt-6 rounded-xl border border-del/30 bg-del/5 px-4 py-3 text-[14px] text-ink">{job.error}</div>
        )}
        {job.status === "cancelled" && <p className="mt-6 text-[14px] text-ink-2">Stopped before it finished. Nothing was kept.</p>}

        <div className="mt-6 flex flex-wrap gap-2">
          {(job.status === "queued" || running) && (
            <Button onClick={() => act(() => api.cancel(job.id), "Stopping")}>
              <Square size={13} fill="currentColor" /> Stop
            </Button>
          )}
          {(job.status === "failed" || job.status === "cancelled") && (
            <>
              <Button variant="primary" onClick={() => act(() => api.retry(job.id), "Queued again")}>
                <RefreshCw size={14} /> Try again
              </Button>
              <Button onClick={() => setRedo(true)}>Change settings and try again</Button>
            </>
          )}
          {!running && (
            <Button
              variant="danger"
              onClick={() =>
                act(async () => {
                  await api.remove(job.id);
                  router.push("/");
                })
              }
            >
              <Trash2 size={14} /> Delete
            </Button>
          )}
        </div>
      </section>

      {job.log && job.log.length > 0 && (
        <section className="mt-8">
          <h2 className="mb-2 text-[11.5px] font-medium tracking-wider text-muted uppercase">Pipeline log</h2>
          <pre
            ref={logRef}
            className="max-h-[320px] overflow-auto rounded-2xl border border-line bg-paper px-4 py-3 font-mono text-[12.5px] leading-relaxed whitespace-pre-wrap text-ink-2 scroll-soft"
          >
            {job.log.join("\n")}
          </pre>
        </section>
      )}
      {redo && <RedoDialog open job={job} onClose={() => setRedo(false)} />}
    </div>
  );
}
