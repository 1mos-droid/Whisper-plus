"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowLeft,
  ChevronDown,
  Crosshair,
  Download,
  FileCheck2,
  ListChecks,
  Pause,
  Play,
  RefreshCw,
  Search,
  ShieldQuestion,
  Trash2,
  X,
} from "lucide-react";
import { api, fileUrl, type Activity } from "@/lib/api";
import { clock, duration as dur, relative, speakerSlot, speakerVar } from "@/lib/format";
import { useGlossaries, useSystem } from "@/lib/hooks";
import { buildChecklist, confirmedKey, loadConfirmed, nextItem, saveConfirmed, type CheckItem } from "@/lib/check";
import { useToast } from "@/lib/live";
import type { Correction, Job, Peaks, ReviewState, Settings, Target } from "@/lib/types";
import { Recipe } from "../Recipe";
import { Button, Dialog, IconButton, Kbd, Spinner } from "../ui";
import { EditSheet, type Selection } from "./EditSheet";
import { Rail } from "./Rail";
import { TranscriptBody } from "./TranscriptBody";
import { RATES, usePlayer } from "./usePlayer";
import { Waveform } from "./Waveform";

const TICK = 5; // seconds per activity tick
const IDLE = 60; // seconds without input before review time stops counting

function isTyping(e: KeyboardEvent): boolean {
  const t = e.target as HTMLElement | null;
  if (!t) return false;
  return t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName);
}

/** First index whose start is > t, minus one: the word playing at t. */
function wordAt(starts: number[], t: number): number {
  let lo = 0,
    hi = starts.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (starts[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

export function Editor({ job }: { job: Job }) {
  const router = useRouter();
  const toast = useToast();
  const { list: glossaryList } = useGlossaries();
  const [state, setState] = useState<ReviewState | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [peaks, setPeaks] = useState<Peaks | null>(null);
  const [sel, setSel] = useState<Selection | null>(null);
  const [extending, setExtending] = useState(false);
  const [busy, setBusy] = useState(false);
  const [follow, setFollow] = useState(true);
  const [conf, setConf] = useState(false);
  // a link from search (?t=<seconds>&q=<words>) opens at that moment with find on
  const [opening] = useState(() => {
    const p = new URLSearchParams(typeof window === "undefined" ? "" : window.location.search);
    const t = Number(p.get("t"));
    return { t: p.get("t") !== null && Number.isFinite(t) && t >= 0 ? t : null, q: p.get("q")?.trim() ?? "" };
  });
  const openedAt = opening.t;
  const [findOpen, setFindOpen] = useState(opening.q !== "");
  const [query, setQuery] = useState(opening.q);
  const [hit, setHit] = useState(0);
  const [activeLocal, setActiveLocal] = useState(0);
  const [exporting, setExporting] = useState(false);
  const [exported, setExported] = useState<string[] | null>(null);
  const [redo, setRedo] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  // "Check next": walking through doubtful words and skipped stretches
  const [walking, setWalking] = useState(false);
  const ckey = confirmedKey(job.id, job.finished_at);
  const [confirmed, setConfirmed] = useState<Set<number>>(() => loadConfirmed(ckey));

  const player = usePlayer(job.has_audio ? `/api/jobs/${job.id}/audio` : null);
  const wordEls = useRef<(HTMLSpanElement | null)[]>([]);
  const body = useRef<HTMLDivElement>(null);
  const anchor = useRef<number | null>(null);

  // ------------------------------------------------------------ load
  useEffect(() => {
    let alive = true;
    api
      .review(job.id, true)
      .then((r) => alive && setState(r.state))
      .catch((e) => alive && setLoadError((e as Error).message));
    if (job.has_peaks)
      fetch(`/api/jobs/${job.id}/peaks`)
        .then((r) => (r.ok ? r.json() : null))
        .then((p) => alive && setPeaks(p))
        .catch(() => {});
    return () => {
      alive = false;
    };
  }, [job.id, job.has_peaks, job.finished_at]);

  // ------------------------------------------------------------ review time
  const pending = useRef<Activity>({ active: 0, listening: 0 });
  const lastInput = useRef(0);
  useEffect(() => {
    lastInput.current = Date.now();
    const mark = () => (lastInput.current = Date.now());
    const evs = ["pointerdown", "keydown", "wheel", "touchstart"] as const;
    evs.forEach((e) => window.addEventListener(e, mark, { passive: true }));
    const iv = setInterval(() => {
      const idle = (Date.now() - lastInput.current) / 1000 > IDLE;
      if (document.visibilityState === "visible" && (!idle || player.audio.current?.paused === false)) {
        pending.current.active += TICK;
        setActiveLocal((n) => n + TICK);
      }
      pending.current.listening += player.takeListening();
    }, TICK * 1000);
    return () => {
      evs.forEach((e) => window.removeEventListener(e, mark));
      clearInterval(iv);
    };
  }, [player]);

  const takeActivity = useCallback((): Activity => {
    const a = pending.current;
    pending.current = { active: 0, listening: 0 };
    return { active: a.active, listening: Math.min(a.listening, a.active || a.listening) };
  }, []);

  // flush periodically, and when the page goes away
  useEffect(() => {
    const flush = (beacon: boolean) => {
      const a = pending.current;
      if (a.active <= 0 && a.listening <= 0) return;
      const body = takeActivity();
      if (beacon && navigator.sendBeacon) {
        navigator.sendBeacon(`/api/jobs/${job.id}/review/activity`, JSON.stringify(body));
      } else {
        api.activity(job.id, body).catch(() => {
          pending.current.active += body.active;
          pending.current.listening += body.listening;
        });
      }
    };
    const iv = setInterval(() => flush(false), 30_000);
    const onHide = () => document.visibilityState === "hidden" && flush(true);
    const onLeave = () => flush(true);
    document.addEventListener("visibilitychange", onHide);
    window.addEventListener("pagehide", onLeave);
    return () => {
      clearInterval(iv);
      document.removeEventListener("visibilitychange", onHide);
      window.removeEventListener("pagehide", onLeave);
      flush(true);
    };
  }, [job.id, takeActivity]);

  const applyState = useCallback((s: ReviewState) => {
    setState(s);
    setActiveLocal(0);
  }, []);

  // ------------------------------------------------------------ speakers
  const speakerOrder = useMemo(() => {
    const seen: string[] = [];
    for (const s of state?.segments ?? []) if (s.speaker && !seen.includes(s.speaker)) seen.push(s.speaker);
    return seen;
  }, [state?.segments]);
  const speakerColor = useCallback((l: string | null) => speakerVar(speakerSlot(l, speakerOrder)), [speakerOrder]);
  const names = state?.speaker_names;
  const speakerName = useCallback((l: string | null) => (l ? names?.[l] || l : ""), [names]);

  // ------------------------------------------------------------ word elements
  const registerWord = useCallback((i: number, el: HTMLSpanElement | null) => {
    wordEls.current[i] = el;
  }, []);
  const starts = useMemo(() => (state?.words ?? []).map((w) => w.start), [state?.words]);

  // karaoke: the word under the playhead, without re-rendering
  const nowIdx = useRef(-1);
  const followRef = useRef(follow);
  useEffect(() => {
    followRef.current = follow;
  }, [follow]);
  useEffect(() => {
    // the transcript re-rendered: clear the old highlight, it may sit on a kept element
    wordEls.current.forEach((el) => el?.classList.remove("now"));
    nowIdx.current = -1;
    return player.onFrame((t) => {
      const i = player.audio.current && !player.audio.current.paused ? wordAt(starts, t) : nowIdx.current;
      if (i === nowIdx.current) return;
      wordEls.current[nowIdx.current]?.classList.remove("now");
      nowIdx.current = i;
      const el = wordEls.current[i];
      if (!el) return;
      el.classList.add("now");
      if (followRef.current) {
        const r = el.getBoundingClientRect();
        if (r.top < 140 || r.bottom > window.innerHeight - 200) {
          el.scrollIntoView({ block: "center", behavior: "smooth" });
        }
      }
    });
  }, [player, starts, state]);

  // selection highlight
  useEffect(() => {
    const els = wordEls.current;
    els.forEach((el) => el?.classList.remove("sel"));
    if (sel?.kind === "words" && sel.start !== undefined && sel.end !== undefined && !sel.fixId) {
      for (let i = sel.start; i <= sel.end; i++) els[i]?.classList.add("sel");
    }
  }, [sel, state]);

  // words you said are right stop looking doubtful
  useEffect(() => {
    const els = wordEls.current;
    els.forEach((el) => el?.classList.remove("ok"));
    confirmed.forEach((i) => els[i]?.classList.add("ok"));
  }, [confirmed, state]);

  // ------------------------------------------------------------ selecting
  const playSel = useCallback(
    (s: Selection) => {
      if (!state) return;
      if (s.kind === "words" && s.start !== undefined && s.end !== undefined) {
        player.playRange(state.words[s.start].start, state.words[s.end].end);
      } else if (s.kind === "segment" && s.index !== undefined) {
        const g = state.segments[s.index];
        player.playRange(g.start, g.end, 0.5);
      } else if (s.kind === "gap" && s.index !== undefined) {
        const g = state.skipped[s.index];
        player.playRange(g.start, g.end, 0.75);
      }
    },
    [state, player],
  );

  const onWord = useCallback(
    (i: number, shift: boolean) => {
      if ((shift || extending) && anchor.current !== null) {
        const a = anchor.current;
        const next: Selection = { kind: "words", start: Math.min(a, i), end: Math.max(a, i) };
        // never let a phrase swallow an existing correction
        const fixes = state?.corrections.filter((c) => c.target.kind === "words") ?? [];
        const clash = fixes.some(
          (c) => c.target.kind === "words" && c.target.start <= next.end! && c.target.end >= next.start!,
        );
        if (clash) {
          toast("That phrase overlaps a correction. Undo it first, or select around it.");
          return;
        }
        setSel(next);
        setExtending(false);
        playSel(next);
        return;
      }
      anchor.current = i;
      const s: Selection = { kind: "words", start: i, end: i };
      setSel(s);
      playSel(s);
    },
    [extending, playSel, state, toast],
  );
  const onSegment = useCallback(
    (index: number) => {
      const s: Selection = { kind: "segment", index };
      setSel(s);
      playSel(s);
    },
    [playSel],
  );
  const onGap = useCallback(
    (index: number) => {
      const s: Selection = { kind: "gap", index };
      setSel(s);
      playSel(s);
    },
    [playSel],
  );
  const pickFix = useCallback(
    (c: Correction) => {
      const t = c.target;
      const s: Selection =
        t.kind === "words" ? { kind: "words", start: t.start, end: t.end, fixId: c.id } : { kind: t.kind, index: t.index, fixId: c.id };
      setSel(s);
      playSel(s);
    },
    [playSel],
  );
  const onFix = useCallback(
    (id: number) => {
      const c = state?.corrections.find((x) => x.id === id);
      if (c) pickFix(c);
    },
    [state, pickFix],
  );
  const onTime = useCallback((t: number) => player.seek(t, true), [player]);
  const close = useCallback(() => {
    setSel(null);
    setExtending(false);
    setWalking(false);
  }, []);

  // ------------------------------------------------------------ check next
  const checklist = useMemo(() => (state ? buildChecklist(state, confirmed) : []), [state, confirmed]);

  /** When a selection starts, so "next" means after it. */
  const selTime = (s: Selection): number => {
    if (!state) return 0;
    if (s.kind === "words") return state.words[s.start!]?.start ?? 0;
    if (s.kind === "segment") return state.segments[s.index!]?.start ?? 0;
    return state.skipped[s.index!]?.start ?? 0;
  };

  /** Open the first item to check after `after` seconds, and play it. */
  const goCheck = (items: CheckItem[], after: number) => {
    const it = nextItem(items, after);
    if (!it || !state) {
      close();
      toast(state?.words.length ? "Everything flagged has been checked" : "Nothing to check", "ok");
      return;
    }
    const s: Selection = it.kind === "words" ? { kind: "words", start: it.start, end: it.end } : { kind: "gap", index: it.index };
    if (it.kind === "words") anchor.current = it.start;
    setExtending(false);
    setSel(s);
    setWalking(true);
    setConf(true);
    playSel(s);
    const el =
      it.kind === "words"
        ? wordEls.current[it.start]
        : (body.current?.querySelector(`[data-gap="${it.index}"]`) as HTMLElement | null);
    el?.scrollIntoView({ block: "center", behavior: "smooth" });
  };
  const checkNext = () => goCheck(checklist, sel ? selTime(sel) : player.now() - 0.05);

  /** "Looks right": the words stay as they are and leave the list. */
  const confirmSel = () => {
    if (!sel || sel.kind !== "words" || !state) return;
    const at = selTime(sel);
    const next = new Set(confirmed);
    for (let i = sel.start!; i <= sel.end!; i++) next.add(i);
    setConfirmed(next);
    saveConfirmed(ckey, next);
    const marked = [...next].filter((i) => !confirmed.has(i));
    toast("Marked as right", "ok", {
      label: "Undo",
      run: () =>
        setConfirmed((cur) => {
          const back = new Set(cur);
          marked.forEach((i) => back.delete(i));
          saveConfirmed(ckey, back);
          return back;
        }),
    });
    if (walking) goCheck(buildChecklist(state, next), at);
    else close();
  };

  // ------------------------------------------------------------ saving
  const target = (s: Selection): Target =>
    s.kind === "words" ? { kind: "words", start: s.start!, end: s.end! } : { kind: s.kind, index: s.index! };

  const glossaryName = state?.glossary ?? null;
  const save = async (text: string, gloss: boolean, nothing = false) => {
    if (!sel || !state) return;
    // saving the words exactly as the model wrote them changes nothing:
    // treat it as "Looks right" instead of logging an empty correction
    const same = (a: string) => a.split(/\s+/).filter(Boolean).join(" ");
    if (!nothing && !gloss && !sel.fixId && sel.kind === "words") {
      const heardNow = state.words.slice(sel.start!, sel.end! + 1).map((w) => w.text.trim()).join(" ").replace(/ ([,.?!;:%])/g, "$1");
      if (same(text) === same(heardNow)) return confirmSel();
    }
    const wasWalking = walking;
    const at = selTime(sel);
    setBusy(true);
    try {
      const r = await api.correct(job.id, target(sel), nothing ? "" : text.trim(), gloss && !nothing, takeActivity());
      applyState(r.state);
      if (wasWalking) goCheck(buildChecklist(r.state, confirmed), at);
      else close();
      const undo = { label: "Undo", run: () => revert(r.correction.id) };
      if (r.replaced) toast("Replaced the earlier correction", "ok", undo);
      else if (r.correction.added_to_glossary) toast(`Saved, and added to ${glossaryName}`, "ok", undo);
      else toast("Saved", "ok", undo);
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(false);
    }
  };
  const revert = async (id: number) => {
    try {
      const r = await api.revert(job.id, id, takeActivity());
      applyState(r.state);
      setSel((s) => (s?.fixId === id ? null : s));
      if (r.reverted) toast("Correction undone");
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };
  const renameSpeaker = async (label: string, name: string) => {
    try {
      const r = await api.renameSpeaker(job.id, label, name, takeActivity());
      applyState(r.state);
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };
  const pickGlossary = async (name: string) => {
    try {
      await api.setReviewGlossary(job.id, name);
      const r = await api.review(job.id);
      setState(r.state);
      toast(`New terms will go to ${name}`, "ok");
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };

  const exportCorrected = async () => {
    setExporting(true);
    try {
      const r = await api.exportReview(job.id, takeActivity());
      const made = new Set(r.written.map((p) => p.split(".").pop()!));
      setExported(["txt", "srt", "vtt", "json"].filter((f) => made.has(f)));
      setState((s) => (s ? { ...s, timing: r.timing } : s));
      setActiveLocal(0);
      toast("Corrected files are ready", "ok");
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setExporting(false);
    }
  };

  // ------------------------------------------------------------ find
  const matches = useMemo(() => {
    const q = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (!state || !q.length) return [] as [number, number][];
    const norm = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}']+/gu, "");
    const nq = q.map(norm);
    const out: [number, number][] = [];
    const words = state.words.map((w) => norm(w.text));
    for (let i = 0; i + nq.length <= words.length; i++) {
      const ok =
        nq.length === 1
          ? words[i].includes(nq[0])
          : nq.every((t, k) => (k === nq.length - 1 ? words[i + k].startsWith(t) : words[i + k] === t));
      if (ok) out.push([i, i + nq.length - 1]);
    }
    return out;
  }, [query, state]);

  useEffect(() => {
    const els = wordEls.current;
    els.forEach((el) => el?.classList.remove("found", "current"));
    if (!findOpen) return;
    matches.forEach(([a, b], m) => {
      for (let i = a; i <= b; i++) {
        els[i]?.classList.add("found");
        if (m === hit) els[i]?.classList.add("current");
      }
    });
  }, [matches, hit, findOpen, state]);

  const goHit = (dir: number) => {
    if (!matches.length || !state) return;
    const n = (hit + dir + matches.length) % matches.length;
    setHit(n);
    const [a] = matches[n];
    wordEls.current[a]?.scrollIntoView({ block: "center", behavior: "smooth" });
    player.seek(state.words[a].start);
  };

  // ------------------------------------------------------------ opened from a search
  // /t/<id>?t=<seconds>&q=<words>: start at that moment, with the words found.
  const opened = useRef(false);
  useEffect(() => {
    if (!state || opened.current || openedAt === null) return;
    opened.current = true;
    player.seek(Math.min(openedAt, state.duration));
    const i = Math.max(wordAt(starts, openedAt + 0.05), 0);
    setTimeout(() => wordEls.current[i]?.scrollIntoView({ block: "center" }), 80);
  }, [state, starts, player, openedAt]);
  // point "1 of N" at the match the search result was about (once)
  const [hitPlaced, setHitPlaced] = useState(false);
  if (!hitPlaced && openedAt !== null && state && matches.length) {
    setHitPlaced(true);
    const n = matches.findIndex(([a]) => state.words[a].start >= openedAt - 0.05);
    if (n > 0) setHit(n);
  }

  // ------------------------------------------------------------ keyboard
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  // the handler sees this render's state; the listener itself is added once
  useEffect(() => {
  keyRef.current = (e: KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") {
      e.preventDefault();
      setFindOpen(true);
      setTimeout(() => document.getElementById("find")?.focus(), 0);
      return;
    }
    if (isTyping(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector("dialog[open]")) return;
    const segs = state?.segments ?? [];
    switch (e.key) {
      case " ":
        e.preventDefault();
        player.toggle();
        break;
      case "ArrowLeft":
      case "ArrowRight": {
        e.preventDefault();
        const fwd = e.key === "ArrowRight";
        const t = player.now();
        if (e.shiftKey && segs.length) {
          const sorted = segs.map((s) => s.start);
          const next = fwd ? sorted.find((s) => s > t + 0.05) : [...sorted].reverse().find((s) => s < t - 0.6);
          player.seek(next ?? (fwd ? t : 0), !player.audio.current?.paused);
        } else player.seek(t + (fwd ? 5 : -5));
        break;
      }
      case "[":
      case "]": {
        const i = RATES.indexOf(player.rate);
        const n = RATES[Math.max(0, Math.min(RATES.length - 1, i + (e.key === "]" ? 1 : -1)))];
        player.setRate(n);
        toast(`Speed ${n}×`);
        break;
      }
      case "f":
      case "F":
        setFollow((f) => !f);
        break;
      case "c":
      case "C":
        setConf((c) => !c);
        break;
      case "n":
      case "N":
        e.preventDefault();
        checkNext();
        break;
      case "e":
      case "E": {
        if (!state) break;
        const i = Math.max(wordAt(starts, player.now()), 0);
        if (state.words[i]) {
          e.preventDefault();
          player.pause();
          anchor.current = i;
          setSel({ kind: "words", start: i, end: i });
          wordEls.current[i]?.scrollIntoView({ block: "center", behavior: "smooth" });
        }
        break;
      }
      case "Escape":
        if (findOpen) setFindOpen(false);
        else close();
        break;
    }
  };
  });
  useEffect(() => {
    const h = (e: KeyboardEvent) => keyRef.current(e);
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);

  // ------------------------------------------------------------ title
  const [title, setTitle] = useState(job.title);
  const [serverTitle, setServerTitle] = useState(job.title);
  if (serverTitle !== job.title) {
    // renamed elsewhere (another tab): show the new name
    setServerTitle(job.title);
    setTitle(job.title);
  }
  const saveTitle = async () => {
    const t = title.trim();
    if (!t || t === job.title) return setTitle(job.title);
    try {
      await api.rename(job.id, t);
    } catch (e) {
      setTitle(job.title);
      toast((e as Error).message, "error");
    }
  };

  // ------------------------------------------------------------ render
  if (loadError) {
    return (
      <div className="mx-auto max-w-xl py-24 text-center">
        <p className="font-display text-3xl">This transcript can&rsquo;t be opened</p>
        <p className="mt-2 text-muted">{loadError}</p>
        <Link href="/" className="mt-6 inline-block underline underline-offset-4">
          Back to the studio
        </Link>
      </div>
    );
  }
  if (!state) {
    return (
      <div className="mx-auto max-w-[1100px] px-4 py-10 sm:px-6">
        <div className="shimmer h-10 w-2/3 rounded-xl" />
        <div className="shimmer mt-6 h-24 rounded-2xl" />
        <div className="mt-8 space-y-3">
          {[...Array(6)].map((_, i) => (
            <div key={i} className="shimmer h-6 rounded-lg" style={{ width: `${60 + ((i * 37) % 35)}%` }} />
          ))}
        </div>
      </div>
    );
  }

  const heard = (() => {
    if (!sel) return "";
    const fix = sel.fixId ? state.corrections.find((c) => c.id === sel.fixId) : undefined;
    if (fix) return fix.original;
    if (sel.kind === "words") return state.words.slice(sel.start!, sel.end! + 1).map((w) => w.text.trim()).join(" ").replace(/ ([,.?!;:%])/g, "$1");
    if (sel.kind === "segment") return state.segments[sel.index!].text;
    return "";
  })();
  const initial = (() => {
    if (!sel) return "";
    const fix = sel.fixId ? state.corrections.find((c) => c.id === sel.fixId) : undefined;
    if (fix) return fix.edited;
    return heard;
  })();
  const activeSeconds = state.timing.active_seconds + activeLocal;
  const formats = (job.outputs ?? []).map((o) => o.split(".").pop()!).filter((x) => ["txt", "srt", "vtt", "json"].includes(x));
  const doubtful = state.words.filter((w) => w.confidence !== null && w.confidence < 0.5).length;

  return (
    <div className="pb-48">
      {/* header */}
      <header className="mx-auto max-w-[1280px] px-4 pt-6 sm:px-6">
        <div className="flex flex-wrap items-center gap-3">
          <Link href="/" className="inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-ink">
            <ArrowLeft size={14} /> Studio
          </Link>
          <span className="text-faint">/</span>
          <span className="truncate text-[13px] text-muted">{job.file_name}</span>
        </div>
        <div className="mt-3 flex flex-wrap items-end gap-x-6 gap-y-3">
          <div className="min-w-0 flex-[1_1_420px]">
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              onBlur={saveTitle}
              onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
              aria-label="Title"
              className="w-full truncate rounded-lg bg-transparent font-display text-[40px] leading-tight tracking-tight hover:bg-sheet-2/60 focus:bg-sheet focus:outline-none sm:text-[48px]"
            />
            <p className="mt-1 text-[13.5px] text-muted">
              {dur(state.duration)} · {state.words.length.toLocaleString()} words
              {speakerOrder.length > 0 && ` · ${speakerOrder.length} ${speakerOrder.length === 1 ? "speaker" : "speakers"}`} ·{" "}
              {state.model} · transcribed {relative(job.finished_at)}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <ExportMenu job={job} formats={formats} exported={exported} exporting={exporting} onExport={exportCorrected} edits={state.corrections.length} />
            <IconButton label="Transcribe again" onClick={() => setRedo(true)}>
              <RefreshCw size={16} />
            </IconButton>
            <IconButton label="Delete" onClick={() => setConfirmDelete(true)} className="hover:text-del">
              <Trash2 size={16} />
            </IconButton>
          </div>
        </div>
      </header>

      {/* player */}
      <div className="sticky top-[57px] z-20 mt-5 border-y border-line bg-paper/90 backdrop-blur-md">
        <div className="mx-auto max-w-[1280px] px-4 py-3 sm:px-6">
          {job.has_audio ? (
            <div className="flex items-center gap-3 sm:gap-4">
              <button
                onClick={player.toggle}
                aria-label={player.playing ? "Pause" : "Play"}
                className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full bg-ink text-paper shadow-float transition hover:scale-[1.04] active:scale-95"
              >
                {player.playing ? <Pause size={19} fill="currentColor" /> : <Play size={19} fill="currentColor" className="ml-0.5" />}
              </button>
              <div className="min-w-0 flex-1">
                <Waveform
                  peaks={peaks}
                  duration={state.duration}
                  segments={state.segments}
                  words={state.words}
                  gaps={state.skipped}
                  corrections={state.corrections}
                  speakerColor={speakerColor}
                  player={player}
                />
              </div>
              <div className="hidden w-[92px] shrink-0 text-right font-mono text-[13px] tabular sm:block">
                <div>{clock(player.time)}</div>
                <div className="text-faint">{clock(state.duration)}</div>
              </div>
            </div>
          ) : (
            <p className="py-2 text-[13.5px] text-muted">The audio for this transcript isn&rsquo;t available, so playback is off.</p>
          )}
          <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[12.5px]">
            <div className="flex items-center rounded-lg border border-line bg-sheet p-0.5" role="group" aria-label="Playback speed">
              {RATES.map((r) => (
                <button
                  key={r}
                  onClick={() => player.setRate(r)}
                  aria-pressed={player.rate === r}
                  className={`rounded-md px-2 py-1 tabular transition ${player.rate === r ? "bg-ink text-paper" : "text-muted hover:text-ink"}`}
                >
                  {r}×
                </button>
              ))}
            </div>
            <Toggle on={follow} onClick={() => setFollow((f) => !f)} icon={<Crosshair size={13} />} label="Follow" k="F" />
            <Toggle
              on={conf}
              onClick={() => setConf((c) => !c)}
              icon={<ShieldQuestion size={13} />}
              label={doubtful ? `Doubtful words (${doubtful})` : "Doubtful words"}
              k="C"
            />
            <Toggle
              on={walking}
              onClick={checkNext}
              icon={<ListChecks size={13} />}
              label={checklist.length ? `Check next (${checklist.length} left)` : "All checked"}
              k="N"
            />
            <Toggle on={findOpen} onClick={() => setFindOpen((f) => !f)} icon={<Search size={13} />} label="Find" k="Ctrl F" />
            {player.error && <span className="ml-2 text-del">{player.error}</span>}
            <span className="ml-auto hidden text-faint md:inline">
              Click a word to hear it · <Kbd>Shift</Kbd>-click for a phrase · <Kbd>?</Kbd> for all keys
            </span>
          </div>
          {findOpen && (
            <div className="mt-2.5 flex animate-rise items-center gap-2">
              <div className="relative max-w-md flex-1">
                <Search size={14} className="absolute top-1/2 left-3 -translate-y-1/2 text-muted" />
                <input
                  id="find"
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setHit(0);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      goHit(e.shiftKey ? -1 : 1);
                    }
                    if (e.key === "Escape") setFindOpen(false);
                  }}
                  placeholder="Find words in the transcript"
                  className="h-9 w-full rounded-lg border border-line bg-sheet pr-3 pl-8 text-sm focus:border-ink focus:outline-none"
                />
              </div>
              <span className="w-20 text-[12.5px] text-muted tabular">
                {query.trim() ? (matches.length ? `${hit + 1} of ${matches.length}` : "No matches") : ""}
              </span>
              <Button size="sm" variant="ghost" onClick={() => goHit(-1)} disabled={!matches.length}>
                Previous
              </Button>
              <Button size="sm" variant="ghost" onClick={() => goHit(1)} disabled={!matches.length}>
                Next
              </Button>
              <IconButton label="Close find" onClick={() => setFindOpen(false)}>
                <X size={15} />
              </IconButton>
            </div>
          )}
        </div>
      </div>

      {/* desk */}
      <div className="mx-auto grid max-w-[1280px] gap-10 px-4 pt-8 sm:px-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div ref={body} className={conf ? "conf" : ""}>
          {state.status === "partial" && state.warnings.length > 0 && (
            <div className="mb-6 rounded-xl border border-warn/40 bg-warn/5 px-4 py-3 text-[13.5px] text-ink-2">
              {state.warnings[0]}
              {state.warnings.length > 1 && <span className="text-muted"> (+{state.warnings.length - 1} more in Insights)</span>}
            </div>
          )}
          <TranscriptBody
            state={state}
            speakerColor={speakerColor}
            speakerName={speakerName}
            registerWord={registerWord}
            onWord={onWord}
            onSegment={onSegment}
            onGap={onGap}
            onFix={onFix}
            onTime={onTime}
          />
        </div>
        <div className="lg:sticky lg:top-[200px] lg:h-[calc(100vh-220px)]">
          <Rail
            job={job}
            state={state}
            speakerOrder={speakerOrder}
            speakerColor={speakerColor}
            speakerName={speakerName}
            activeSeconds={activeSeconds}
            onPickCorrection={pickFix}
            onRevert={revert}
            onRename={renameSpeaker}
            onJump={(t) => player.seek(t, true)}
          />
        </div>
      </div>

      {sel && (
        <EditSheet
          key={`${sel.kind}:${sel.start}:${sel.end}:${sel.index}:${sel.fixId}:${initial}`}
          selection={sel}
          heard={heard}
          initial={initial}
          seconds={sel.kind === "gap" ? state.skipped[sel.index!]?.seconds : undefined}
          glossary={glossaryName}
          glossaries={(glossaryList ?? []).map((g) => g.name)}
          extending={extending}
          onExtend={() => setExtending((x) => !x)}
          onSave={(t, g) => save(t, g)}
          onNothing={() => save("", false, true)}
          onReplay={() => playSel(sel)}
          onRevert={sel.fixId ? () => revert(sel.fixId!) : null}
          onPickGlossary={pickGlossary}
          onConfirm={sel.kind === "words" && !sel.fixId ? confirmSel : null}
          walk={walking ? { left: checklist.length, onSkip: () => goCheck(checklist, selTime(sel)) } : null}
          onClose={close}
          busy={busy}
        />
      )}

      {redo && <RedoDialog open job={job} onClose={() => setRedo(false)} />}
      <Dialog open={confirmDelete} onClose={() => setConfirmDelete(false)} title="Delete this transcript?">
        <p className="text-[14px] text-ink-2">
          The recording, the transcript, and {state.corrections.length ? `your ${state.corrections.length} corrections` : "any corrections"} will be
          removed from this computer. This can&rsquo;t be undone.
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <Button onClick={() => setConfirmDelete(false)}>Keep it</Button>
          <Button
            variant="danger"
            onClick={async () => {
              try {
                await api.remove(job.id);
                router.push("/");
              } catch (e) {
                toast((e as Error).message, "error");
              }
            }}
          >
            <Trash2 size={14} /> Delete
          </Button>
        </div>
      </Dialog>
    </div>
  );
}

function Toggle({ on, onClick, icon, label, k }: { on: boolean; onClick: () => void; icon: React.ReactNode; label: string; k: string }) {
  return (
    <button
      onClick={onClick}
      aria-pressed={on}
      title={`${label} (${k})`}
      className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 transition ${
        on ? "border-ink bg-ink text-paper" : "border-line bg-sheet text-ink-2 hover:border-line-2"
      }`}
    >
      {icon}
      {label}
    </button>
  );
}

function ExportMenu({
  job,
  formats,
  exported,
  exporting,
  onExport,
  edits,
}: {
  job: Job;
  formats: string[];
  exported: string[] | null;
  exporting: boolean;
  onExport: () => void;
  edits: number;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    window.addEventListener("mousedown", h);
    return () => window.removeEventListener("mousedown", h);
  }, [open]);
  const label: Record<string, string> = {
    txt: "Plain text",
    srt: "Subtitles (SRT)",
    vtt: "Web subtitles (VTT)",
    json: "Data (JSON)",
  };
  return (
    <div ref={ref} className="relative">
      <Button variant="primary" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <Download size={15} /> Export <ChevronDown size={14} />
      </Button>
      {open && (
        <div className="absolute right-0 z-40 mt-2 w-[300px] animate-rise rounded-2xl border border-line bg-sheet p-2 shadow-float">
          <div className="px-2.5 pt-1.5 pb-1 text-[11.5px] font-medium tracking-wider text-muted uppercase">With your corrections</div>
          {exported ? (
            exported.map((f) => (
              <a key={f} href={fileUrl(job.id, `reviewed.${f}`)} className="flex items-center justify-between rounded-lg px-2.5 py-2 text-[14px] hover:bg-sheet-2">
                {label[f] ?? f}
                <FileCheck2 size={14} className="text-fix" />
              </a>
            ))
          ) : (
            <button
              onClick={onExport}
              disabled={exporting}
              className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-[14px] hover:bg-sheet-2 disabled:opacity-50"
            >
              {exporting ? <Spinner /> : <FileCheck2 size={15} />}
              <span className="flex-1">
                Prepare corrected files
                <span className="block text-[12px] text-muted">
                  {edits ? `Applies ${edits} correction${edits === 1 ? "" : "s"} and speaker names` : "Includes speaker names"}
                </span>
              </span>
            </button>
          )}
          <div className="mt-1 border-t border-line px-2.5 pt-2.5 pb-1 text-[11.5px] font-medium tracking-wider text-muted uppercase">
            As the model wrote it
          </div>
          {formats.map((f) => (
            <a key={f} href={fileUrl(job.id, f)} className="flex items-center justify-between rounded-lg px-2.5 py-2 text-[14px] hover:bg-sheet-2">
              {label[f] ?? f}
              <span className="font-mono text-[11.5px] text-faint">.{f}</span>
            </a>
          ))}
          <a href={fileUrl(job.id, "source")} className="flex items-center justify-between rounded-lg px-2.5 py-2 text-[14px] hover:bg-sheet-2">
            Original recording
            <span className="font-mono text-[11.5px] text-faint">{job.file_name.split(".").pop()}</span>
          </a>
        </div>
      )}
    </div>
  );
}

export function RedoDialog({ open, job, onClose }: { open: boolean; job: Job; onClose: () => void }) {
  const toast = useToast();
  const { info } = useSystem();
  // mounted only while open, so each opening starts from the job's settings
  const [settings, setSettings] = useState<Settings>(job.settings);
  return (
    <Dialog open={open} onClose={onClose} title="Transcribe again" wide>
      <p className="mb-4 text-[14px] text-ink-2">
        Run the recording through the pipeline again with different settings. The current transcript
        {job.status === "done" ? " and any corrections made to it" : ""} will be replaced.
      </p>
      {info ? <Recipe settings={settings} update={(p) => setSettings((s) => ({ ...s, ...p }))} /> : <Spinner />}
      <div className="mt-6 flex justify-end gap-2">
        <Button onClick={onClose}>Cancel</Button>
        <Button
          variant="primary"
          onClick={async () => {
            try {
              await api.retry(job.id, settings);
              onClose();
              toast("Queued for transcription", "ok");
            } catch (e) {
              toast((e as Error).message, "error");
            }
          }}
        >
          <RefreshCw size={14} /> Transcribe again
        </Button>
      </div>
    </Dialog>
  );
}
