"use client";

import { Fragment, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { MessageSquareQuote, PencilLine } from "lucide-react";
import { api } from "@/lib/api";
import { clock, plural } from "@/lib/format";
import type { SearchHit, SearchResult } from "@/lib/types";
import { Spinner } from "./ui";

/**
 * "Where was this said?": searches the words inside every finished
 * transcript, and your corrections, and links each hit to that moment of
 * the recording (/t/<id>?t=<seconds>). Shown under the library search box.
 */
export function SpokenResults({ query }: { query: string }) {
  const q = query.trim();
  const [result, setResult] = useState<SearchResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!q) return;
    // wait for a pause in typing, and drop answers to older queries
    const ctl = new AbortController();
    const t = setTimeout(() => {
      setBusy(true);
      api
        .search(q, ctl.signal)
        .then((r) => {
          setResult(r);
          setError(null);
        })
        .catch((e) => !ctl.signal.aborted && setError((e as Error).message))
        .finally(() => !ctl.signal.aborted && setBusy(false));
    }, 250);
    return () => {
      clearTimeout(t);
      ctl.abort();
    };
  }, [q]);

  // one block per recording, hits in time order (the server sends them so)
  const groups = useMemo(() => {
    const out: { id: string; title: string; hits: SearchHit[] }[] = [];
    for (const h of result?.hits ?? []) {
      const last = out[out.length - 1];
      if (last?.id === h.job_id) last.hits.push(h);
      else out.push({ id: h.job_id, title: h.title, hits: [h] });
    }
    return out;
  }, [result]);

  if (!q) return null;
  const stale = result?.query !== q;

  return (
    <section aria-label="Said in your recordings" className="mt-8" aria-busy={busy}>
      <div className="flex items-center gap-2.5">
        <MessageSquareQuote size={16} className="text-signal" />
        <h2 className="text-[12.5px] font-semibold tracking-[0.14em] text-muted uppercase">Said in your recordings</h2>
        {(busy || stale) && !error && <Spinner />}
        {result && !stale && (
          <span className="text-[12.5px] text-faint">
            {result.hits.length
              ? `${plural(result.hits.length, "moment")} in ${plural(groups.length, "recording")}`
              : `not found in ${plural(result.searched, "transcript")}`}
          </span>
        )}
      </div>
      {error && <p className="mt-3 text-[13.5px] text-del">{error}</p>}
      {groups.length > 0 && (
        <div className={`mt-4 grid gap-3 lg:grid-cols-2 ${stale ? "opacity-60" : ""}`}>
          {groups.map((g) => (
            <article key={g.id} className="rounded-2xl border border-line bg-sheet p-4 shadow-card">
              <Link href={`/t/${g.id}`} className="font-display text-[20px] leading-tight hover:underline">
                {g.title}
              </Link>
              <ol className="mt-2 space-y-0.5">
                {g.hits.slice(0, 8).map((h, i) => (
                  <li key={i}>
                    <Link
                      href={`/t/${h.job_id}?t=${h.start.toFixed(2)}&q=${encodeURIComponent(q)}`}
                      className="group flex gap-3 rounded-lg px-2 py-1.5 -mx-2 hover:bg-sheet-2"
                    >
                      <span className="w-12 shrink-0 pt-0.5 font-mono text-[12.5px] text-muted tabular group-hover:text-ink">
                        {clock(h.start)}
                      </span>
                      <span className="min-w-0 text-[14.5px] leading-snug text-ink-2">
                        {h.fix ? (
                          <span className="mr-1.5 inline-flex items-center gap-1 text-[12px] text-fix">
                            <PencilLine size={12} /> Your fix
                          </span>
                        ) : (
                          h.speaker && <span className="mr-1.5 text-[12.5px] font-medium text-muted">{h.speaker}</span>
                        )}
                        <Highlighted text={h.text} marks={h.marks} />
                        {h.fix && h.original && <span className="ml-1.5 text-[12.5px] text-faint">(was “{h.original}”)</span>}
                      </span>
                    </Link>
                  </li>
                ))}
              </ol>
              {g.hits.length > 8 && (
                <p className="mt-1.5 text-[12.5px] text-muted">
                  {plural(g.hits.length - 8, "more moment")} in this recording. Open it and press Ctrl F to see them all.
                </p>
              )}
            </article>
          ))}
        </div>
      )}
      {result?.truncated && !stale && (
        <p className="mt-3 text-[13px] text-muted">Showing the first {result.hits.length}. Add a word to narrow it down.</p>
      )}
    </section>
  );
}

/** Text with the matched stretches marked. Offsets count characters, not bytes. */
function Highlighted({ text, marks }: { text: string; marks: [number, number][] }) {
  const chars = Array.from(text);
  const parts: React.ReactNode[] = [];
  let at = 0;
  marks.forEach(([a, b], i) => {
    if (a > at) parts.push(<Fragment key={`t${i}`}>{chars.slice(at, a).join("")}</Fragment>);
    parts.push(
      <mark key={`m${i}`} className="rounded-[3px] bg-karaoke px-0.5 text-ink">
        {chars.slice(a, b).join("")}
      </mark>,
    );
    at = b;
  });
  if (at < chars.length) parts.push(<Fragment key="end">{chars.slice(at).join("")}</Fragment>);
  return <>{parts}</>;
}
