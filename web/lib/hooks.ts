"use client";

import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { api } from "./api";
import { useLive } from "./live";
import type { Glossary, Settings, SystemInfo } from "./types";

let systemCache: SystemInfo | null = null;
let systemPromise: Promise<SystemInfo> | null = null;

/** /api/system, fetched once per tab (refresh() re-runs the health check). */
export function useSystem() {
  const [info, setInfo] = useState<SystemInfo | null>(systemCache);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(!systemCache);
  const fetchInfo = useCallback((refresh: boolean) => {
    if (refresh || !systemPromise) systemPromise = api.system(refresh);
    systemPromise.then(
      (s) => {
        systemCache = s;
        setInfo(s);
        setError(null);
        setLoading(false);
      },
      (e) => {
        systemPromise = null;
        setError((e as Error).message);
        setLoading(false);
      },
    );
  }, []);
  useEffect(() => {
    if (!systemCache) fetchInfo(false);
  }, [fetchInfo]);
  const refresh = useCallback(() => {
    setLoading(true);
    fetchInfo(true);
  }, [fetchInfo]);
  return { info, error, loading, refresh };
}

/** Glossaries, reloaded whenever the server says they changed. */
export function useGlossaries() {
  const { libraryTick } = useLive();
  const [list, setList] = useState<Glossary[] | null>(null);
  const reload = useCallback(
    () =>
      api.glossaries().then(
        (r) => setList(r.glossaries),
        () => setList((l) => l ?? []),
      ),
    [],
  );
  useEffect(() => {
    reload();
  }, [reload, libraryTick]);
  return { list, reload };
}

export const DEFAULT_SETTINGS: Settings = {
  model: "parakeet-onnx",
  language: "en",
  diarize: true,
  formats: ["txt", "srt", "vtt", "json"],
};

// The last settings used, remembered in this browser. A tiny external store,
// so the server render and the first client render agree (both use defaults
// until the browser's copy is read).
const RECIPE_KEY = "wp-recipe";
const recipeSubs = new Set<() => void>();
let recipe: Settings | null = null;

function readRecipe(): Settings {
  if (recipe) return recipe;
  recipe = DEFAULT_SETTINGS;
  try {
    const saved = localStorage.getItem(RECIPE_KEY);
    if (saved) recipe = { ...DEFAULT_SETTINGS, ...JSON.parse(saved) };
  } catch {
    /* ignore */
  }
  return recipe!;
}

function subscribeRecipe(f: () => void) {
  recipeSubs.add(f);
  return () => {
    recipeSubs.delete(f);
  };
}

export function useRecipe() {
  const s = useSyncExternalStore(subscribeRecipe, readRecipe, () => DEFAULT_SETTINGS);
  const update = useCallback((patch: Partial<Settings>) => {
    const next = { ...readRecipe(), ...patch };
    for (const k of Object.keys(next) as (keyof Settings)[]) {
      if (next[k] === undefined) delete next[k];
    }
    recipe = next;
    try {
      localStorage.setItem(RECIPE_KEY, JSON.stringify(next));
    } catch {
      /* ignore */
    }
    recipeSubs.forEach((f) => f());
  }, []);
  return [s, update] as const;
}

/** Re-render every `ms` (for "2 min ago" and elapsed timers). */
export function useNow(ms = 1000) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(t);
  }, [ms]);
  return now;
}
