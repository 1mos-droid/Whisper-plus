"use client";

import { NoteSettingsForm } from "@/components/meet/NoteSettings";
import { Check, CircleDashed, Cpu, HardDrive, RefreshCw, X } from "lucide-react";
import { Button, Pill, Spinner } from "@/components/ui";
import { duration, relative } from "@/lib/format";
import { useSystem } from "@/lib/hooks";
import { useLive } from "@/lib/live";

// model catalog id -> the cache folder doctor reports for it
const CACHE: Record<string, string[]> = {
  "parakeet-onnx": ["parakeet-v2-int8"],
  "parakeet-v3-onnx": ["parakeet-v3-int8"],
  "whisper-turbo-onnx": ["whisper-turbo-int8"],
  "whisper-large-v3-onnx": ["whisper-large-v3-int8"],
};

export default function SystemPage() {
  const { info, error, loading, refresh } = useSystem();
  const { engine, connected } = useLive();
  const report = info?.doctor.report;
  const downloaded = new Map((report?.models ?? []).map((m) => [m.name, m.downloaded]));
  const required = report?.checks.filter((c) => c.required) ?? [];
  const optional = report?.checks.filter((c) => !c.required) ?? [];

  return (
    <div className="mx-auto max-w-[1200px] px-4 pt-10 pb-24 sm:px-6 lg:pt-14">
      <header className="flex flex-wrap items-end justify-between gap-6">
        <div className="animate-rise">
          <p className="mb-3 text-[12.5px] font-semibold tracking-[0.14em] text-signal uppercase">System</p>
          <h1 className="font-display text-[52px] leading-[0.95] tracking-tight sm:text-[68px]">Under the hood</h1>
        </div>
        <Button onClick={refresh} disabled={loading}>
          {loading ? <Spinner /> : <RefreshCw size={14} />} Check again
        </Button>
      </header>

      {error && <p className="mt-6 rounded-xl border border-del/30 bg-del/5 px-4 py-3 text-del">{error}</p>}
      {!info ? (
        <div className="mt-16 flex justify-center">
          <Spinner />
        </div>
      ) : (
        <div className="mt-10 grid gap-6 lg:grid-cols-3">
          {/* engine */}
          <section className="rounded-3xl border border-line bg-sheet p-6 shadow-card">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-[26px]">Engine</h2>
              <Pill tone={engine?.alive ? "ok" : "warn"}>{engine?.alive ? "Running" : connected ? "Starting" : "Offline"}</Pill>
            </div>
            <dl className="mt-4 space-y-2.5 text-[14px]">
              <Row k="Now" v={engine?.current_job ? "Transcribing" : engine?.worker ? "Idle, model loaded" : "Idle"} />
              <Row k="Up since" v={info.engine.since ? relative(info.engine.since) : "—"} />
              <Row k="Server" v={`Go ${info.engine.go.replace(/^go/, "")} · ${info.engine.os}`} />
              <Row k="Worker" v={info.engine.python} />
              <Row k="Queue" v={info.queue.length ? `${info.queue.length} waiting` : "Empty"} />
              <Row k="Upload limit" v={`${(info.max_upload_mb / 1024).toFixed(info.max_upload_mb >= 1024 ? 0 : 1)} GB`} />
              <Row k="Data" v={<span className="font-mono text-[12.5px] break-all">{info.data_dir}</span>} />
            </dl>
            <p className="mt-5 text-[12.5px] leading-relaxed text-muted">
              One Python worker keeps the model in memory between recordings and exits after 15 idle minutes. Recordings are
              processed one at a time; the queue survives restarts.
            </p>
          </section>

          {/* health */}
          <section className="rounded-3xl border border-line bg-sheet p-6 shadow-card lg:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-[26px]">Health</h2>
              <span className="text-[12.5px] text-muted">
                {report ? (
                  <>
                    whisperplus {report.version} · {report.cpu_count} CPU cores · checked {relative(info.doctor.at)}
                  </>
                ) : (
                  info.doctor.error
                )}
              </span>
            </div>
            {report && (
              <div className="mt-4 grid gap-x-8 sm:grid-cols-2">
                <ul className="divide-y divide-line">
                  {required.map((c) => (
                    <CheckRow key={c.key} label={c.label} ok={c.ok} detail={c.detail} />
                  ))}
                </ul>
                <div>
                  <h3 className="mt-4 mb-1 text-[11.5px] font-medium tracking-wider text-muted uppercase sm:mt-2">Optional extras</h3>
                  <ul className="divide-y divide-line">
                    {optional.map((c) => (
                      <CheckRow key={c.key} label={c.label} ok={c.ok} detail={c.detail} />
                    ))}
                  </ul>
                </div>
              </div>
            )}
            {report && !report.ok && (
              <p className="mt-4 rounded-xl bg-del/5 px-4 py-3 text-[13.5px] text-del">
                Something required is missing. Run <code className="font-mono">pip install -e .</code> in the project folder, and
                install ffmpeg.
              </p>
            )}
          </section>

          {/* models */}
          <section className="rounded-3xl border border-line bg-sheet p-6 shadow-card lg:col-span-3">
            <h2 className="font-display text-[26px]">Models</h2>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full min-w-[720px] text-left text-[14px]">
                <thead className="text-[12px] text-muted">
                  <tr className="border-b border-line">
                    <th className="py-2 pr-4 font-medium">Model</th>
                    <th className="py-2 pr-4 font-medium">Languages</th>
                    <th className="py-2 pr-4 font-medium">Speed</th>
                    <th className="py-2 pr-4 font-medium">Status</th>
                    <th className="py-2 font-medium">On this computer</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {info.models.map((m) => {
                    const cache = CACHE[m.id];
                    const have = cache ? cache.every((c) => downloaded.get(c)) : null;
                    return (
                      <tr key={m.id}>
                        <td className="py-3 pr-4">
                          <div className="font-medium">
                            {m.name}
                            {m.recommended && <span className="ml-2 text-[12px] text-signal">Default</span>}
                          </div>
                          <div className="font-mono text-[12px] text-muted">{m.id}</div>
                        </td>
                        <td className="py-3 pr-4 text-ink-2">{m.languages}</td>
                        <td className="py-3 pr-4 text-ink-2">{m.speed}</td>
                        <td className="py-3 pr-4">
                          <Pill tone={m.status === "tested" ? "ok" : "warn"}>{m.status === "tested" ? "Tested" : "Experimental"}</Pill>
                        </td>
                        <td className="py-3 text-ink-2">
                          {m.needs ? (
                            <span className="text-muted">Needs {m.needs}</span>
                          ) : have ? (
                            <span className="inline-flex items-center gap-1.5">
                              <HardDrive size={13} className="text-ok" /> Downloaded
                            </span>
                          ) : (
                            <span className="text-muted">
                              Downloads on first use{m.size_mb ? ` (${m.size_mb >= 1000 ? `${(m.size_mb / 1000).toFixed(1)} GB` : `${m.size_mb} MB`})` : ""}
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section id="notes" className="rounded-3xl border border-line bg-sheet p-6 shadow-card lg:col-span-3">
            <h2 className="font-display text-[26px]">Meeting notes</h2>
            <p className="mt-1 mb-5 max-w-2xl text-[13.5px] text-muted">
              The model that writes each meeting&rsquo;s summary, decisions and action items. The recording and the
              transcript always stay on this computer; only the transcript&rsquo;s text goes to the model you choose here.
            </p>
            <NoteSettingsForm />
          </section>

          {/* totals */}
          <section className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:col-span-3">
            <Tile label="Transcripts" value={String(info.jobs.done ?? 0)} />
            <Tile label="Audio transcribed" value={duration(info.audio_seconds)} />
            <Tile label="Failed" value={String(info.jobs.failed ?? 0)} />
            <Tile
              label="Accepts"
              value={<span className="text-[13px] leading-snug">{info.accepted_suffixes.map((s) => s.replace(".", "")).join(" ")}</span>}
              icon={<Cpu size={13} />}
            />
          </section>
        </div>
      )}
    </div>
  );
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[104px_1fr] gap-3">
      <dt className="text-muted">{k}</dt>
      <dd className="min-w-0">{v}</dd>
    </div>
  );
}

function CheckRow({ label, ok, detail }: { label: string; ok: boolean | null; detail: string }) {
  return (
    <li className="flex items-start gap-3 py-2.5">
      <span
        className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full ${
          ok === true ? "bg-ok/15 text-ok" : ok === false ? "bg-del/15 text-del" : "bg-sheet-2 text-faint"
        }`}
      >
        {ok === true ? <Check size={12} strokeWidth={3} /> : ok === false ? <X size={12} strokeWidth={3} /> : <CircleDashed size={12} />}
      </span>
      <span className="min-w-0">
        <span className="block text-[14px] font-medium">{label}</span>
        <span className="block truncate text-[12.5px] text-muted" title={detail}>
          {detail}
        </span>
      </span>
    </li>
  );
}

function Tile({ label, value, icon }: { label: string; value: React.ReactNode; icon?: React.ReactNode }) {
  return (
    <div className="rounded-2xl border border-line bg-sheet px-4 py-3.5">
      <div className="flex items-center gap-1.5 text-[12px] text-muted">
        {icon}
        {label}
      </div>
      <div className="mt-1 font-mono text-[20px] tabular">{value}</div>
    </div>
  );
}
