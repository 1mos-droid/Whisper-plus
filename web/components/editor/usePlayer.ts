"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export const PAD = 1.5; // seconds played either side of a clicked word
export const RATES = [0.75, 1, 1.25, 1.5, 1.75, 2];

/**
 * A thin layer over one <audio> element. Components that move every frame
 * (playhead, karaoke highlight) subscribe with onFrame instead of state,
 * so playback never re-renders the transcript.
 */
export function usePlayer(src: string | null) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [rate, setRateState] = useState(1);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const stopAt = useRef<number | null>(null);
  const frameSubs = useRef(new Set<(t: number) => void>());
  const listening = useRef(0); // seconds of playback since last taken
  const lastTick = useRef<number | null>(null);

  useEffect(() => {
    if (!src) return;
    const a = new Audio();
    a.preload = "auto";
    a.src = src;
    audio.current = a;
    const onPlay = () => setPlaying(true);
    const onPause = () => {
      setPlaying(false);
      lastTick.current = null;
    };
    const onReady = () => setReady(true);
    const onErr = () => setError("This recording can't be played in the browser.");
    a.addEventListener("play", onPlay);
    a.addEventListener("pause", onPause);
    a.addEventListener("ended", onPause);
    a.addEventListener("loadedmetadata", onReady);
    a.addEventListener("error", onErr);
    let raf = 0;
    let lastState = 0;
    const loop = (now: number) => {
      const t = a.currentTime;
      if (stopAt.current !== null && t >= stopAt.current) {
        a.pause();
        stopAt.current = null;
      }
      if (!a.paused) {
        if (lastTick.current !== null) listening.current += Math.min((now - lastTick.current) / 1000, 0.5);
        lastTick.current = now;
      }
      frameSubs.current.forEach((f) => f(t));
      if (now - lastState > 100) {
        lastState = now;
        setTime(t);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      a.pause();
      a.removeAttribute("src");
      a.load();
      a.removeEventListener("play", onPlay);
      a.removeEventListener("pause", onPause);
      a.removeEventListener("ended", onPause);
      a.removeEventListener("loadedmetadata", onReady);
      a.removeEventListener("error", onErr);
      audio.current = null;
    };
  }, [src]);

  const play = useCallback(() => {
    stopAt.current = null;
    audio.current?.play().catch(() => {});
  }, []);
  const pause = useCallback(() => audio.current?.pause(), []);
  const toggle = useCallback(() => {
    const a = audio.current;
    if (!a) return;
    if (a.paused) {
      stopAt.current = null;
      a.play().catch(() => {});
    } else a.pause();
  }, []);
  const seek = useCallback((t: number, andPlay = false) => {
    const a = audio.current;
    if (!a) return;
    a.currentTime = Math.max(0, Math.min(t, a.duration || t));
    setTime(a.currentTime);
    if (andPlay) {
      stopAt.current = null;
      a.play().catch(() => {});
    }
  }, []);
  /** Play [start - PAD, end + PAD] and stop. */
  const playRange = useCallback((start: number, end: number, pad = PAD) => {
    const a = audio.current;
    if (!a) return;
    a.currentTime = Math.max(0, start - pad);
    stopAt.current = end + pad;
    a.play().catch(() => {});
  }, []);
  const setRate = useCallback((r: number) => {
    if (audio.current) audio.current.playbackRate = r;
    setRateState(r);
  }, []);
  const onFrame = useCallback((f: (t: number) => void) => {
    frameSubs.current.add(f);
    return () => {
      frameSubs.current.delete(f);
    };
  }, []);
  /** Listening seconds since the last call (for review time). */
  const takeListening = useCallback(() => {
    const v = listening.current;
    listening.current = 0;
    return v;
  }, []);
  const now = useCallback(() => audio.current?.currentTime ?? 0, []);

  return { audio, playing, time, rate, ready, error, play, pause, toggle, seek, playRange, setRate, onFrame, takeListening, now };
}

export type Player = ReturnType<typeof usePlayer>;
