"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { Search } from "lucide-react";
import { JobCard } from "@/components/JobCard";
import { SpokenResults } from "@/components/SpokenResults";
import { Segmented } from "@/components/ui";
import { duration, plural } from "@/lib/format";
import { useLive } from "@/lib/live";
import type { Job } from "@/lib/types";

type Filter = "all" | "done" | "active" | "problems";
type Sort = "new" | "old" | "long" | "title";

const filters: Record<Filter, (j: Job) => boolean> = {
  all: () => true,
  done: (j) => j.status === "done",
  active: (j) => j.status === "running" || j.status === "queued",
  problems: (j) => j.status === "failed" || j.status === "cancelled" || (j.summary?.warnings.length ?? 0) > 0,
};

export default function Library() {
  const { list, loaded } = useLive();
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [sort, setSort] = useState<Sort>("new");

  const shown = useMemo(() => {
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    const out = list.filter((j) => {
      if (!filters[filter](j)) return false;
      if (!terms.length) return true;
      const hay = `${j.title} ${j.file_name} ${j.summary?.preview ?? ""} ${j.settings.model}`.toLowerCase();
      return terms.every((t) => hay.includes(t));
    });
    const by: Record<Sort, (a: Job, b: Job) => number> = {
      new: (a, b) => b.created_at.localeCompare(a.created_at),
      old: (a, b) => a.created_at.localeCompare(b.created_at),
      long: (a, b) => (b.summary?.duration ?? 0) - (a.summary?.duration ?? 0),
      title: (a, b) => a.title.localeCompare(b.title),
    };
    return out.sort(by[sort]);
  }, [list, q, filter, sort]);

  const total = list.reduce((n, j) => n + (j.summary?.duration ?? 0), 0);
  const words = list.reduce((n, j) => n + (j.summary?.words ?? 0), 0);
  const count = (f: Filter) => list.filter(filters[f]).length;

  return (
    <div className="mx-auto max-w-[1440px] px-4 pt-10 pb-24 sm:px-6 lg:pt-14">
      <header className="flex flex-wrap items-end justify-between gap-6">
        <div className="animate-rise">
          <p className="mb-3 text-[12.5px] font-semibold tracking-[0.14em] text-signal uppercase">Library</p>
          <h1 className="font-display text-[52px] leading-[0.95] tracking-tight sm:text-[68px]">Everything you&rsquo;ve transcribed</h1>
        </div>
        {list.length > 0 && (
          <dl className="flex gap-8 text-right">
            <div>
              <dt className="text-[12px] text-muted">Recordings</dt>
              <dd className="font-mono text-[22px] tabular">{list.length}</dd>
            </div>
            <div>
              <dt className="text-[12px] text-muted">Audio</dt>
              <dd className="font-mono text-[22px] tabular">{duration(total)}</dd>
            </div>
            <div>
              <dt className="text-[12px] text-muted">Words</dt>
              <dd className="font-mono text-[22px] tabular">{words.toLocaleString()}</dd>
            </div>
          </dl>
        )}
      </header>

      <div className="sticky top-[57px] z-10 -mx-4 mt-10 flex flex-wrap items-center gap-3 border-b border-line bg-paper/90 px-4 py-3 backdrop-blur-md sm:-mx-6 sm:px-6">
        <div className="relative min-w-[220px] flex-[1_1_320px]">
          <Search size={15} className="absolute top-1/2 left-3.5 -translate-y-1/2 text-muted" />
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Search titles, and everything that was said"
            aria-label="Search the library"
            className="h-10 w-full rounded-xl border border-line bg-sheet pr-3 pl-10 text-sm focus:border-ink focus:outline-none"
          />
        </div>
        <Segmented
          label="Show"
          value={filter}
          onChange={setFilter}
          options={[
            { value: "all", label: "All" },
            { value: "done", label: `Ready ${count("done") || ""}` },
            { value: "active", label: `In progress ${count("active") || ""}` },
            { value: "problems", label: `Needs a look ${count("problems") || ""}` },
          ]}
        />
        <label className="flex items-center gap-2 text-[13px] text-muted">
          Sort
          <select
            value={sort}
            onChange={(e) => setSort(e.target.value as Sort)}
            className="h-9 rounded-lg border border-line bg-sheet px-2 text-[13px] text-ink"
          >
            <option value="new">Newest first</option>
            <option value="old">Oldest first</option>
            <option value="long">Longest first</option>
            <option value="title">By title</option>
          </select>
        </label>
      </div>

      <SpokenResults query={q} />

      {q.trim() && shown.length > 0 && (
        <h2 className="mt-10 text-[12.5px] font-semibold tracking-[0.14em] text-muted uppercase">Matching recordings</h2>
      )}
      {shown.length ? (
        <div className="mt-6 grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {shown.map((j, i) => (
            <JobCard key={j.id} job={j} index={i} />
          ))}
        </div>
      ) : (
        <div className="mt-16 text-center">
          <p className="font-display text-3xl">
            {!loaded ? "Loading…" : list.length ? (q.trim() ? "No titles match" : "Nothing matches") : "The library is empty"}
          </p>
          <p className="mt-2 text-muted">
            {list.length ? (
              `${plural(list.length, "recording")} in total. Try another search or filter.`
            ) : (
              <>
                Drop a recording in the{" "}
                <Link href="/" className="underline underline-offset-4">
                  studio
                </Link>{" "}
                to start.
              </>
            )}
          </p>
        </div>
      )}
    </div>
  );
}
