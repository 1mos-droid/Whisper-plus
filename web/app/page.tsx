"use client";

import Link from "next/link";
import { ArrowRight, AudioLines, ShieldCheck, Sparkles } from "lucide-react";
import { DropZone } from "@/components/DropZone";
import { JobCard } from "@/components/JobCard";
import { Recipe } from "@/components/Recipe";
import { useRecipe } from "@/lib/hooks";
import { useLive } from "@/lib/live";
import { duration } from "@/lib/format";

export default function Studio() {
  const [settings, update] = useRecipe();
  const { list, loaded } = useLive();
  const active = list.filter((j) => j.status === "running" || j.status === "queued").sort((a, b) => {
    if (a.status !== b.status) return a.status === "running" ? -1 : 1;
    return a.queue_position - b.queue_position;
  });
  const recent = list.filter((j) => j.status !== "running" && j.status !== "queued").slice(0, 6);
  const total = list.reduce((n, j) => n + (j.summary?.duration ?? 0), 0);
  const done = list.filter((j) => j.status === "done").length;

  return (
    <div className="mx-auto max-w-[1440px] px-4 pt-10 pb-24 sm:px-6 lg:pt-14">
      <section className="grid items-end gap-6 lg:grid-cols-[1.25fr_1fr] lg:gap-14">
        <div className="animate-rise">
          <p className="mb-3 text-[12.5px] font-semibold tracking-[0.14em] text-signal uppercase">Studio</p>
          <h1 className="font-display text-[52px] leading-[0.95] tracking-tight sm:text-[72px] lg:text-[84px]">
            Every word, <br />
            <span className="italic text-ink-2">accounted for.</span>
          </h1>
        </div>
        <div className="animate-rise space-y-4 [animation-delay:80ms] lg:pb-3">
          <p className="max-w-md text-[15.5px] leading-relaxed text-ink-2">
            Transcripts with speakers, your own vocabulary and timings to the word. Silence is never invented into
            text, and anything the model didn&rsquo;t hear is shown to you, not hidden.
          </p>
          <ul className="flex flex-wrap gap-x-5 gap-y-2 text-[13px] text-muted">
            <li className="inline-flex items-center gap-1.5">
              <ShieldCheck size={14} className="text-ok" /> Runs on this computer
            </li>
            <li className="inline-flex items-center gap-1.5">
              <AudioLines size={14} /> {done ? `${duration(total)} transcribed` : "No GPU needed"}
            </li>
            <li className="inline-flex items-center gap-1.5">
              <Sparkles size={14} /> Free and open source
            </li>
          </ul>
        </div>
      </section>

      <section className="mt-10 grid gap-6 lg:mt-14 lg:grid-cols-[1.25fr_1fr] lg:gap-14">
        <div className="animate-rise space-y-4 [animation-delay:120ms]">
          <DropZone settings={settings} />
          <Recipe settings={settings} update={update} />
        </div>

        <div className="space-y-10">
          <div>
            <div className="mb-3 flex items-baseline justify-between">
              <h2 className="font-display text-[28px]">In progress</h2>
              {active.length > 0 && <span className="text-[13px] text-muted tabular">{active.length}</span>}
            </div>
            {active.length ? (
              <div className="space-y-3">
                {active.map((j, i) => (
                  <JobCard key={j.id} job={j} index={i} />
                ))}
              </div>
            ) : (
              <div className="rounded-2xl border border-dashed border-line-2 px-5 py-8 text-center text-[14px] text-muted">
                {loaded ? "Nothing is transcribing. Drop a recording to start." : "Connecting…"}
              </div>
            )}
          </div>

          <div>
            <div className="mb-3 flex items-baseline justify-between">
              <h2 className="font-display text-[28px]">Recent</h2>
              {list.length > recent.length + active.length && (
                <Link href="/library" className="inline-flex items-center gap-1 text-[13px] font-medium text-ink-2 hover:text-ink">
                  All {list.length} <ArrowRight size={13} />
                </Link>
              )}
            </div>
            {recent.length ? (
              <div className="space-y-3">
                {recent.map((j, i) => (
                  <JobCard key={j.id} job={j} index={i} />
                ))}
              </div>
            ) : (
              <p className="text-[14px] text-muted">{loaded ? "Finished transcripts will appear here." : ""}</p>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
