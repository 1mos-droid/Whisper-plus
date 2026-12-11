"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useReducer, useRef, useState } from "react";
import type { EngineStatus, Job } from "./types";

// One EventSource per tab feeds every page: job list, progress, engine state.

interface LiveState {
  jobs: Record<string, Job>;
  queue: string[];
  engine: EngineStatus | null;
  connected: boolean;
  loaded: boolean;
  libraryTick: number; // bumps when glossaries change
}

type Action =
  | { type: "snapshot"; jobs: Job[]; queue: string[]; engine: EngineStatus }
  | { type: "job"; job: Job }
  | { type: "delete"; id: string }
  | { type: "queue"; queue: string[] }
  | { type: "engine"; engine: EngineStatus }
  | { type: "library" }
  | { type: "connected"; value: boolean };

function withPositions(jobs: Record<string, Job>, queue: string[]): Record<string, Job> {
  const out: Record<string, Job> = {};
  for (const [id, j] of Object.entries(jobs)) {
    const pos = j.status === "queued" ? queue.indexOf(id) + 1 : 0;
    out[id] = pos === j.queue_position ? j : { ...j, queue_position: pos };
  }
  return out;
}

function reducer(s: LiveState, a: Action): LiveState {
  switch (a.type) {
    case "snapshot": {
      const jobs: Record<string, Job> = {};
      for (const j of a.jobs) jobs[j.id] = j;
      return { ...s, jobs: withPositions(jobs, a.queue), queue: a.queue, engine: a.engine, loaded: true, connected: true };
    }
    case "job":
      return { ...s, jobs: withPositions({ ...s.jobs, [a.job.id]: a.job }, s.queue) };
    case "delete": {
      const jobs = { ...s.jobs };
      delete jobs[a.id];
      return { ...s, jobs };
    }
    case "queue":
      return { ...s, queue: a.queue, jobs: withPositions(s.jobs, a.queue) };
    case "engine":
      return { ...s, engine: a.engine };
    case "library":
      return { ...s, libraryTick: s.libraryTick + 1 };
    case "connected":
      return { ...s, connected: a.value };
  }
}

interface LiveValue extends LiveState {
  /** Jobs newest first. */
  list: Job[];
  upsert: (j: Job) => void;
  drop: (id: string) => void;
}

const LiveContext = createContext<LiveValue | null>(null);

export function LiveProvider({ children }: { children: React.ReactNode }) {
  const [state, dispatch] = useReducer(reducer, {
    jobs: {},
    queue: [],
    engine: null,
    connected: false,
    loaded: false,
    libraryTick: 0,
  });
  const retry = useRef(1000);

  useEffect(() => {
    let es: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let stopped = false;
    const connect = () => {
      es = new EventSource("/api/events");
      const on = (name: string, fn: (d: never) => void) =>
        es!.addEventListener(name, (e) => {
          try {
            fn(JSON.parse((e as MessageEvent).data) as never);
          } catch {
            /* ignore a malformed event */
          }
        });
      on("snapshot", (d: { jobs: Job[]; queue: string[]; engine: EngineStatus }) => {
        retry.current = 1000;
        dispatch({ type: "snapshot", jobs: d.jobs, queue: d.queue, engine: d.engine });
      });
      on("job", (d: Job) => dispatch({ type: "job", job: d }));
      on("delete", (d: { id: string }) => dispatch({ type: "delete", id: d.id }));
      on("queue", (d: { queue: string[] }) => dispatch({ type: "queue", queue: d.queue }));
      on("engine", (d: EngineStatus) => dispatch({ type: "engine", engine: d }));
      on("library", () => dispatch({ type: "library" }));
      es.onerror = () => {
        dispatch({ type: "connected", value: false });
        es?.close();
        if (!stopped) {
          timer = setTimeout(connect, retry.current);
          retry.current = Math.min(retry.current * 2, 15000);
        }
      };
    };
    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      es?.close();
    };
  }, []);

  const upsert = useCallback((j: Job) => dispatch({ type: "job", job: j }), []);
  const drop = useCallback((id: string) => dispatch({ type: "delete", id }), []);
  const list = useMemo(
    () => Object.values(state.jobs).sort((a, b) => b.created_at.localeCompare(a.created_at)),
    [state.jobs],
  );
  const value = useMemo(() => ({ ...state, list, upsert, drop }), [state, list, upsert, drop]);
  return <LiveContext.Provider value={value}>{children}</LiveContext.Provider>;
}

export function useLive(): LiveValue {
  const v = useContext(LiveContext);
  if (!v) throw new Error("useLive outside LiveProvider");
  return v;
}

export function useJob(id: string | undefined): Job | undefined {
  const { jobs } = useLive();
  return id ? jobs[id] : undefined;
}

// ------------------------------------------------------------------ toasts

interface Toast {
  id: number;
  text: string;
  tone: "info" | "error" | "ok";
  action?: { label: string; run: () => void };
}

const ToastContext = createContext<(text: string, tone?: Toast["tone"], action?: Toast["action"]) => void>(() => {});

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const next = useRef(1);
  const push = useCallback((text: string, tone: Toast["tone"] = "info", action?: Toast["action"]) => {
    const id = next.current++;
    setToasts((t) => [...t.slice(-3), { id, text, tone, action }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), tone === "error" ? 7000 : 4000);
  }, []);
  return (
    <ToastContext.Provider value={push}>
      {children}
      <div
        className="pointer-events-none fixed inset-x-0 bottom-5 z-[100] flex flex-col items-center gap-2 px-4"
        role="status"
        aria-live="polite"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`pointer-events-auto flex max-w-xl animate-rise items-center gap-3 rounded-xl px-4 py-2.5 text-sm shadow-float ${
              t.tone === "error" ? "bg-del text-white" : "bg-ink text-paper"
            }`}
          >
            {t.tone === "ok" && <span className="h-1.5 w-1.5 rounded-full bg-ok" aria-hidden />}
            <span>{t.text}</span>
            {t.action && (
              <button
                className="ml-1 rounded-md px-2 py-0.5 font-medium underline underline-offset-4 hover:no-underline"
                onClick={() => {
                  t.action!.run();
                  setToasts((all) => all.filter((x) => x.id !== t.id));
                }}
              >
                {t.action.label}
              </button>
            )}
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export const useToast = () => useContext(ToastContext);
