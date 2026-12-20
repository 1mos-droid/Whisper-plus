"use client";

import Link from "next/link";
import { CircleDot, Clock3, ShieldCheck, Sparkles } from "lucide-react";
import { MeetSetup } from "@/components/meet/MeetSetup";
import { Pill } from "@/components/ui";
import { duration, relative } from "@/lib/format";
import { useMeetingList, useSession, type Meeting } from "@/lib/meet";

function MeetingRow({ m, index }: { m: Meeting; index: number }) {
  const state =
    m.status === "live" ? (
      <Pill tone="signal">
        <span className="h-1.5 w-1.5 animate-pulse-dot rounded-full bg-signal" /> Live
      </Pill>
    ) : m.status === "finishing" || m.summary_state === "running" || m.summary_state === "waiting" ? (
      <Pill tone="warn">Writing notes</Pill>
    ) : m.summary_state === "done" ? (
      <Pill tone="ok">Notes ready</Pill>
    ) : (
      <Pill>Transcript</Pill>
    );
  return (
    <Link
      href={`/m/${m.id}`}
      style={{ animationDelay: `${Math.min(index, 8) * 30}ms` }}
      className="group flex animate-rise items-center gap-4 rounded-2xl border border-line bg-sheet px-4 py-3.5 transition hover:border-line-2 hover:shadow-card"
    >
      <div className="min-w-0 flex-1">
        <div className="truncate font-medium group-hover:underline group-hover:underline-offset-4">{m.title}</div>
        <div className="mt-0.5 flex items-center gap-2 text-[12.5px] text-muted">
          <span>{relative(m.created_at)}</span>
          <span aria-hidden>·</span>
          <span className="inline-flex items-center gap-1">
            <Clock3 size={11} /> {duration(m.seconds)}
          </span>
          <span aria-hidden>·</span>
          <span>{m.mode === "call" ? "Call" : "Room"}</span>
        </div>
      </div>
      {state}
    </Link>
  );
}

export default function MeetPage() {
  const { meetings, error } = useMeetingList();
  const session = useSession();
  const live = meetings?.filter((m) => m.status === "live") ?? [];
  return (
    <div className="mx-auto max-w-[1440px] px-4 pt-10 pb-24 sm:px-6 lg:pt-14">
      <section className="grid items-end gap-6 lg:grid-cols-[1.25fr_1fr] lg:gap-14">
        <div className="animate-rise">
          <p className="mb-3 text-[12.5px] font-semibold tracking-[0.14em] text-signal uppercase">Meetings</p>
          <h1 className="font-display text-[52px] leading-[0.95] tracking-tight sm:text-[72px] lg:text-[84px]">
            You talk. <br />
            <span className="italic text-ink-2">The notes take themselves.</span>
          </h1>
        </div>
        <div className="animate-rise space-y-4 [animation-delay:80ms] lg:pb-3">
          <p className="max-w-md text-[15.5px] leading-relaxed text-ink-2">
            Every word appears as it&rsquo;s spoken. When you end the meeting you get a summary, the decisions and who
            does what, each linked to the moment it was said.
          </p>
          <ul className="flex flex-wrap gap-x-5 gap-y-2 text-[13px] text-muted">
            <li className="inline-flex items-center gap-1.5">
              <ShieldCheck size={14} className="text-ok" /> Recording stays on this computer
            </li>
            <li className="inline-flex items-center gap-1.5">
              <CircleDot size={14} /> Live text in about a second
            </li>
            <li className="inline-flex items-center gap-1.5">
              <Sparkles size={14} /> Free models
            </li>
          </ul>
        </div>
      </section>

      <section className="mt-10 grid gap-6 lg:mt-14 lg:grid-cols-[1.25fr_1fr] lg:gap-14">
        <div className="animate-rise [animation-delay:120ms]">
          {session ? (
            <div className="rounded-2xl border border-signal/30 bg-signal-soft/50 p-6">
              <p className="font-medium">A meeting is recording in this tab.</p>
              <Link
                href={`/m/${session.meetingId}`}
                className="mt-3 inline-flex h-10 items-center gap-2 rounded-xl bg-signal px-4 text-sm font-medium text-white"
              >
                <span className="h-2 w-2 animate-pulse-dot rounded-full bg-white" /> Back to the meeting
              </Link>
            </div>
          ) : (
            <MeetSetup />
          )}
        </div>
        <div>
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="font-display text-[28px]">Recent</h2>
            {meetings && meetings.length > 0 && <span className="text-[13px] text-muted tabular">{meetings.length}</span>}
          </div>
          {error && <p className="text-[14px] text-del">{error}</p>}
          {meetings === null ? (
            <div className="space-y-3" aria-hidden>
              {[0, 1, 2].map((i) => (
                <div key={i} className="h-[66px] rounded-2xl bg-sheet-2 shimmer" />
              ))}
            </div>
          ) : meetings.length ? (
            <div className="space-y-3">
              {[...live, ...meetings.filter((m) => m.status !== "live")].map((m, i) => (
                <MeetingRow key={m.id} m={m} index={i} />
              ))}
            </div>
          ) : (
            <div className="rounded-2xl border border-dashed border-line-2 px-5 py-8 text-center text-[14px] text-muted">
              Your meetings will appear here, with their notes.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
