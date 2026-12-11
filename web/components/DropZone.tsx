"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Mic, Square, UploadCloud, X } from "lucide-react";
import { uploadFiles } from "@/lib/api";
import { useLive, useToast } from "@/lib/live";
import { bytes, clock } from "@/lib/format";
import type { Job, Settings } from "@/lib/types";
import { Button } from "./ui";

const ACCEPT = ".wav,.mp3,.m4a,.ogg,.opus,.flac,.aac,.wma,.amr,.mp4,.mkv,.webm,.mov,.weba,audio/*,video/*";

/** Ten bars that breathe while idle and follow the microphone while recording. */
function Bars({ levels, live }: { levels: number[]; live: boolean }) {
  return (
    <div className="flex h-16 items-center justify-center gap-[5px]" aria-hidden>
      {levels.map((v, i) => (
        <span
          key={i}
          className={`w-[5px] rounded-full transition-[height] duration-100 ${live ? "bg-signal" : "bg-ink/80"}`}
          style={{ height: `${Math.max(10, v * 100)}%` }}
        />
      ))}
    </div>
  );
}

const IDLE = [0.22, 0.4, 0.62, 0.45, 0.85, 1, 0.7, 0.5, 0.34, 0.2];

function useRecorder(onDone: (f: File) => void) {
  const [state, setState] = useState<"idle" | "recording">("idle");
  const [seconds, setSeconds] = useState(0);
  const [levels, setLevels] = useState(IDLE);
  const rec = useRef<MediaRecorder | null>(null);
  const stopFns = useRef<(() => void)[]>([]);

  const cleanup = () => {
    stopFns.current.forEach((f) => f());
    stopFns.current = [];
    setLevels(IDLE);
    setSeconds(0);
  };

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't record audio here (it needs https or localhost).");
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: false } });
    const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported(t));
    const mr = new MediaRecorder(stream, type ? { mimeType: type, audioBitsPerSecond: 96000 } : undefined);
    const chunks: Blob[] = [];
    mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    mr.onstop = () => {
      const mime = mr.mimeType || "audio/webm";
      const ext = mime.includes("mp4") ? "m4a" : mime.includes("ogg") ? "ogg" : "webm";
      const d = new Date();
      const name = `Recording ${d.toLocaleDateString("en-CA")} ${d.toTimeString().slice(0, 5).replace(":", ".")}.${ext}`;
      cleanup();
      setState("idle");
      if (chunks.length) onDone(new File(chunks, name, { type: mime }));
    };
    // level meter
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const an = ctx.createAnalyser();
    an.fftSize = 512;
    src.connect(an);
    const buf = new Uint8Array(an.frequencyBinCount);
    let raf = 0;
    const tick = () => {
      an.getByteTimeDomainData(buf);
      let peak = 0;
      for (const v of buf) peak = Math.max(peak, Math.abs(v - 128) / 128);
      setLevels((prev) => [...prev.slice(1), Math.min(1, peak * 2.2)]);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    const t0 = Date.now();
    const timer = setInterval(() => setSeconds((Date.now() - t0) / 1000), 250);
    stopFns.current = [
      () => cancelAnimationFrame(raf),
      () => clearInterval(timer),
      () => stream.getTracks().forEach((t) => t.stop()),
      () => ctx.close(),
    ];
    mr.start(1000);
    rec.current = mr;
    setState("recording");
  }, [onDone]);

  const stop = useCallback(() => rec.current?.state === "recording" && rec.current.stop(), []);
  const discard = useCallback(() => {
    if (rec.current) {
      rec.current.ondataavailable = null;
      rec.current.onstop = () => {
        cleanup();
        setState("idle");
      };
      rec.current.stop();
    }
  }, []);
  useEffect(() => () => stopFns.current.forEach((f) => f()), []);
  return { state, seconds, levels, start, stop, discard };
}

export function DropZone({ settings, onUploaded }: { settings: Settings; onUploaded?: (jobs: Job[]) => void }) {
  const toast = useToast();
  const { upsert } = useLive();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [upload, setUpload] = useState<{ names: string; size: number; fraction: number; abort: () => void } | null>(null);

  const send = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      const size = files.reduce((n, f) => n + f.size, 0);
      const { promise, abort } = uploadFiles(files, settings, (fraction) =>
        setUpload((u) => (u ? { ...u, fraction } : u)),
      );
      setUpload({ names: files.length === 1 ? files[0].name : `${files.length} files`, size, fraction: 0, abort });
      try {
        const jobs = await promise;
        jobs.forEach(upsert);
        toast(jobs.length === 1 ? `“${jobs[0].title}” is in the queue` : `${jobs.length} recordings queued`, "ok");
        onUploaded?.(jobs);
      } catch (e) {
        toast((e as Error).message, "error");
      } finally {
        setUpload(null);
      }
    },
    [settings, toast, upsert, onUploaded],
  );

  const recorder = useRecorder((f) => send([f]));

  useEffect(() => {
    // dropping anywhere on the page works, not just on the box
    const prevent = (e: DragEvent) => {
      if (e.dataTransfer?.types.includes("Files")) e.preventDefault();
    };
    window.addEventListener("dragover", prevent);
    window.addEventListener("drop", prevent);
    return () => {
      window.removeEventListener("dragover", prevent);
      window.removeEventListener("drop", prevent);
    };
  }, []);

  const recording = recorder.state === "recording";
  return (
    <div
      onDragEnter={(e) => {
        if (e.dataTransfer.types.includes("Files")) setOver(true);
      }}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        send(Array.from(e.dataTransfer.files));
      }}
      className={`relative overflow-hidden rounded-[28px] border-2 border-dashed bg-sheet px-6 py-10 text-center transition sm:px-10 sm:py-14 ${
        over ? "scale-[1.01] border-signal bg-signal-soft/40" : recording ? "border-signal/60" : "border-line-2"
      }`}
    >
      <input
        ref={input}
        type="file"
        multiple
        accept={ACCEPT}
        className="hidden"
        onChange={(e) => {
          send(Array.from(e.target.files ?? []));
          e.target.value = "";
        }}
      />
      <Bars levels={recorder.levels} live={recording} />

      {upload ? (
        <div className="mx-auto mt-6 max-w-sm animate-fade">
          <div className="truncate text-sm font-medium">Uploading {upload.names}</div>
          <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-line">
            <div className="h-full rounded-full bg-signal transition-[width]" style={{ width: `${upload.fraction * 100}%` }} />
          </div>
          <div className="mt-2 flex justify-between text-[12px] text-muted tabular">
            <span>
              {bytes(upload.size * upload.fraction)} of {bytes(upload.size)}
            </span>
            <button onClick={upload.abort} className="underline-offset-4 hover:text-ink hover:underline">
              Cancel
            </button>
          </div>
        </div>
      ) : recording ? (
        <div className="mt-6 animate-fade">
          <div className="font-mono text-3xl tabular">{clock(recorder.seconds)}</div>
          <p className="mt-1 text-sm text-muted">Recording from your microphone</p>
          <div className="mt-6 flex justify-center gap-3">
            <Button variant="signal" size="lg" onClick={recorder.stop}>
              <Square size={16} fill="currentColor" /> Stop and transcribe
            </Button>
            <Button variant="ghost" size="lg" onClick={recorder.discard}>
              <X size={16} /> Discard
            </Button>
          </div>
        </div>
      ) : (
        <>
          <h2 className="mt-6 font-display text-[34px] leading-tight sm:text-[40px]">
            Drop a recording <span className="italic text-muted">or several</span>
          </h2>
          <p className="mx-auto mt-2 max-w-md text-[14.5px] leading-relaxed text-muted">
            Lectures, sermons, interviews, WhatsApp voice notes, even video. MP3, M4A, WAV, OPUS, MP4 and more.
          </p>
          <div className="mt-7 flex flex-wrap justify-center gap-3">
            <Button variant="primary" size="lg" onClick={() => input.current?.click()}>
              <UploadCloud size={18} /> Choose files
            </Button>
            <Button
              size="lg"
              onClick={() => recorder.start().catch((e) => toast((e as Error).message || "Microphone unavailable", "error"))}
            >
              <Mic size={18} /> Record
            </Button>
          </div>
        </>
      )}
    </div>
  );
}
