import type { ReviewState } from "./types";

/**
 * "Check next": the review as a to-do list.
 *
 * Two things in a transcript most deserve a listen:
 *  - doubtful words: the model gave them a low confidence score
 *    (DOUBTFUL, the same line the Doubtful words view draws), and
 *  - skipped stretches: audio the speech detector left out that may still
 *    hold speech.
 * An item drops off the list once you correct it, mark a gap "Nothing
 * said here", or say the words are right ("Looks right"). Words you
 * confirm are remembered in this browser only: they change nothing in the
 * transcript or the review log, so exports and the review-time numbers
 * stay exactly what you actually changed.
 */

export const DOUBTFUL = 0.5;

export type CheckItem =
  | { kind: "words"; start: number; end: number; at: number }
  | { kind: "gap"; index: number; at: number };

export function buildChecklist(state: ReviewState, confirmed: ReadonlySet<number>): CheckItem[] {
  const fixed = new Set<number>();
  const decidedGaps = new Set<number>();
  for (const c of state.corrections) {
    if (c.target.kind === "words") for (let i = c.target.start; i <= c.target.end; i++) fixed.add(i);
    else if (c.target.kind === "gap") decidedGaps.add(c.target.index);
  }
  const items: CheckItem[] = [];
  const w = state.words;
  for (let i = 0; i < w.length; i++) {
    const doubt = (k: number) =>
      k < w.length && w[k].confidence !== null && w[k].confidence! < DOUBTFUL && !fixed.has(k) && !confirmed.has(k);
    if (!doubt(i)) continue;
    // neighbouring doubtful words are one item: usually one misheard name
    let j = i;
    while (doubt(j + 1)) j++;
    items.push({ kind: "words", start: i, end: j, at: w[i].start });
    i = j;
  }
  state.skipped.forEach((g, index) => {
    if (!decidedGaps.has(index)) items.push({ kind: "gap", index, at: g.start });
  });
  return items.sort((a, b) => a.at - b.at);
}

/** The first item after `after` seconds, wrapping round to the start. */
export function nextItem(items: CheckItem[], after: number): CheckItem | null {
  return items.find((it) => it.at > after + 0.01) ?? items[0] ?? null;
}

/** Words marked right, kept per transcript version in localStorage. */
export function confirmedKey(jobId: string, finishedAt?: string): string {
  return `wp-confirmed:${jobId}:${finishedAt ?? ""}`;
}

export function loadConfirmed(key: string): Set<number> {
  try {
    const raw = typeof localStorage === "undefined" ? null : localStorage.getItem(key);
    const arr = raw ? (JSON.parse(raw) as unknown) : [];
    return new Set(Array.isArray(arr) ? arr.filter((n): n is number => Number.isInteger(n)) : []);
  } catch {
    return new Set();
  }
}

export function saveConfirmed(key: string, set: ReadonlySet<number>): void {
  try {
    localStorage.setItem(key, JSON.stringify([...set]));
  } catch {
    /* private mode or full: it just won't be remembered */
  }
}
