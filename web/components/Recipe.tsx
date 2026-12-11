"use client";

import Link from "next/link";
import { useState } from "react";
import { BookA, ChevronDown, Cpu, Languages, SlidersHorizontal, Users } from "lucide-react";
import { useGlossaries, useSystem } from "@/lib/hooks";
import type { Model, Settings } from "@/lib/types";
import { Dialog, Field, Pill, Segmented, Switch } from "./ui";

function downloaded(model: Model, info: ReturnType<typeof useSystem>["info"]): boolean | null {
  const report = info?.doctor?.report;
  if (!report) return null;
  if (model.download) return report.models.some((m) => m.name === model.download && m.downloaded);
  if (model.needs) return report.checks.some((c) => c.key === model.needs && c.ok);
  return null;
}

export function ModelPicker({
  value,
  onChange,
  open,
  onClose,
}: {
  value: string;
  onChange: (id: string) => void;
  open: boolean;
  onClose: () => void;
}) {
  const { info } = useSystem();
  return (
    <Dialog open={open} onClose={onClose} title="Choose a speech model" wide>
      <p className="mb-4 text-sm text-muted">
        Every model runs on this computer. Nothing is uploaded anywhere. &ldquo;Tested&rdquo; models have been run end to
        end in this project&rsquo;s benchmark; experimental ones haven&rsquo;t yet.
      </p>
      <div className="grid gap-3 sm:grid-cols-2">
        {(info?.models ?? []).map((m) => {
          const have = downloaded(m, info);
          const selected = m.id === value;
          return (
            <button
              key={m.id}
              onClick={() => {
                onChange(m.id);
                onClose();
              }}
              aria-pressed={selected}
              className={`group flex flex-col gap-2 rounded-2xl border p-4 text-left transition ${
                selected ? "border-ink bg-sheet-2 shadow-card" : "border-line hover:border-line-2 hover:bg-sheet-2"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="font-medium">{m.name}</div>
                  <div className="text-[12.5px] text-muted">{m.languages}</div>
                </div>
                {m.recommended ? (
                  <Pill tone="signal">Recommended</Pill>
                ) : m.status === "tested" ? (
                  <Pill tone="ok">Tested</Pill>
                ) : (
                  <Pill>Experimental</Pill>
                )}
              </div>
              <p className="text-[13px] leading-snug text-ink-2">{m.summary}</p>
              <div className="mt-auto flex flex-wrap gap-x-3 gap-y-1 pt-1 text-[12px] text-muted">
                <span>{m.speed}</span>
                <span>{m.word_times ? "Word timings" : "Estimated timings"}</span>
                {m.vocabulary && <span>Uses your glossary</span>}
                {have === true && <span className="text-ok">Ready</span>}
                {have === false && m.size_mb && <span>Downloads {Math.round(m.size_mb / 100) / 10} GB on first use</span>}
                {have === false && m.needs && <span className="text-warn">Needs {m.needs.replace("_", "-")}</span>}
              </div>
            </button>
          );
        })}
      </div>
    </Dialog>
  );
}

/** The settings for the next upload, as one compact, readable row. */
export function Recipe({ settings, update }: { settings: Settings; update: (p: Partial<Settings>) => void }) {
  const { info } = useSystem();
  const { list: glossaries } = useGlossaries();
  const [picker, setPicker] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const model = info?.models.find((m) => m.id === settings.model);

  return (
    <div className="divide-y divide-line rounded-2xl border border-line bg-sheet">
      <button
        onClick={() => setPicker(true)}
        className="flex w-full items-center gap-3 rounded-t-2xl px-4 py-3 text-left transition hover:bg-sheet-2"
      >
        <Cpu size={17} className="shrink-0 text-muted" />
        <div className="min-w-0 flex-1">
          <div className="text-[12px] text-muted">Model</div>
          <div className="truncate text-sm font-medium">
            {model?.name ?? settings.model}
            <span className="font-normal text-muted"> · {model?.languages ?? ""}</span>
          </div>
        </div>
        <ChevronDown size={16} className="text-muted" />
      </button>

      <div className="flex items-center gap-3 px-4 py-3">
        <Languages size={17} className="shrink-0 text-muted" />
        <label htmlFor="lang" className="flex-1 text-sm font-medium">
          Language
        </label>
        <select
          id="lang"
          value={settings.language}
          onChange={(e) => update({ language: e.target.value })}
          className="h-8 max-w-[52%] rounded-lg border border-line bg-sheet-2 px-2 text-[13px]"
        >
          {(info?.languages ?? [{ code: "en", name: "English" }]).map((l) => (
            <option key={l.code} value={l.code}>
              {l.name}
            </option>
          ))}
        </select>
      </div>

      <div className="flex flex-wrap items-center gap-3 px-4 py-3">
        <Users size={17} className="shrink-0 text-muted" />
        <label htmlFor="diar" className="flex-1 text-sm font-medium">
          Label speakers
        </label>
        {settings.diarize && (
          <Segmented
            label="Number of speakers"
            value={settings.num_speakers ? String(Math.min(settings.num_speakers, 5)) : "auto"}
            onChange={(v) => update({ num_speakers: v === "auto" ? undefined : Number(v) })}
            options={[
              { value: "auto", label: "Auto" },
              { value: "2", label: "2" },
              { value: "3", label: "3" },
              { value: "4", label: "4" },
              { value: "5", label: "5" },
            ]}
          />
        )}
        <Switch id="diar" label="Label speakers" checked={settings.diarize} onChange={(v) => update({ diarize: v, num_speakers: v ? settings.num_speakers : undefined })} />
      </div>

      <div className="flex items-center gap-3 px-4 py-3">
        <BookA size={17} className="shrink-0 text-muted" />
        <label htmlFor="gloss" className="flex-1 text-sm font-medium">
          Glossary
          {model && !model.vocabulary && settings.glossary && (
            <span className="block text-[12px] font-normal text-muted">Spelling only with this model</span>
          )}
        </label>
        {glossaries && glossaries.length > 0 ? (
          <select
            id="gloss"
            value={settings.glossary ?? ""}
            onChange={(e) => update({ glossary: e.target.value || undefined })}
            className="h-8 max-w-[52%] rounded-lg border border-line bg-sheet-2 px-2 text-[13px]"
          >
            <option value="">None</option>
            {glossaries.map((g) => (
              <option key={g.name} value={g.name}>
                {g.name} ({g.terms.length})
              </option>
            ))}
          </select>
        ) : (
          <Link href="/glossaries" className="text-[13px] font-medium text-fix underline-offset-4 hover:underline">
            Create one
          </Link>
        )}
      </div>

      <button
        onClick={() => setAdvanced(true)}
        className="flex w-full items-center gap-3 rounded-b-2xl px-4 py-3 text-left text-sm transition hover:bg-sheet-2"
      >
        <SlidersHorizontal size={17} className="shrink-0 text-muted" />
        <span className="flex-1 font-medium">Fine-tuning</span>
        <span className="text-[12.5px] text-muted">
          {[
            settings.vad_threshold !== undefined && "speech threshold",
            settings.vocab_boost !== undefined && "boost",
            settings.max_chunk_s !== undefined && "chunks",
            settings.diarize_threshold !== undefined && "speakers",
            settings.skip_check_threshold !== undefined && "skip check",
          ]
            .filter(Boolean)
            .join(", ") || "Defaults"}
        </span>
      </button>

      <ModelPicker open={picker} onClose={() => setPicker(false)} value={settings.model} onChange={(id) => update({ model: id })} />
      <AdvancedDialog open={advanced} onClose={() => setAdvanced(false)} settings={settings} update={update} />
    </div>
  );
}

function NumberSetting({
  id,
  label,
  hint,
  value,
  fallback,
  min,
  max,
  step,
  onChange,
}: {
  id: string;
  label: string;
  hint: React.ReactNode;
  value: number | undefined;
  fallback: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number | undefined) => void;
}) {
  return (
    <Field label={label} hint={hint} htmlFor={id}>
      <div className="flex items-center gap-3">
        <input
          id={id}
          type="range"
          min={min}
          max={max}
          step={step}
          value={value ?? fallback}
          onChange={(e) => onChange(Number(e.target.value))}
          className="flex-1 accent-[var(--ink)]"
        />
        <span className="w-12 text-right font-mono text-[13px] tabular">{(value ?? fallback).toFixed(step < 1 ? 2 : 0)}</span>
        <button
          className={`text-[12px] text-muted underline-offset-4 hover:underline ${value === undefined ? "invisible" : ""}`}
          onClick={() => onChange(undefined)}
        >
          Reset
        </button>
      </div>
    </Field>
  );
}

function AdvancedDialog({
  open,
  onClose,
  settings,
  update,
}: {
  open: boolean;
  onClose: () => void;
  settings: Settings;
  update: (p: Partial<Settings>) => void;
}) {
  const formats = ["txt", "srt", "vtt"];
  return (
    <Dialog open={open} onClose={onClose} title="Fine-tuning">
      <div className="space-y-6">
        <p className="text-sm text-muted">
          The defaults are the ones this project measured. Change them when a recording misbehaves.
        </p>
        <NumberSetting
          id="vad"
          label="Speech threshold"
          value={settings.vad_threshold}
          fallback={0.5}
          min={0.1}
          max={0.9}
          step={0.05}
          onChange={(v) => update({ vad_threshold: v })}
          hint="Lower keeps quieter speech but lets in more noise. Stretches left out that may hold speech are always listed for you to check."
        />
        <NumberSetting
          id="boost"
          label="Glossary boost"
          value={settings.vocab_boost}
          fallback={3}
          min={0}
          max={10}
          step={0.5}
          onChange={(v) => update({ vocab_boost: v })}
          hint="How hard Parakeet is pushed towards your glossary terms. 0 turns it off. Using a glossary roughly doubles recognition time on CPU."
        />
        <NumberSetting
          id="chunk"
          label="Longest chunk (seconds)"
          value={settings.max_chunk_s}
          fallback={25}
          min={5}
          max={30}
          step={1}
          onChange={(v) => update({ max_chunk_s: v })}
          hint="Audio is cut at pauses into chunks no longer than this."
        />
        <NumberSetting
          id="diar"
          label="Speaker threshold"
          value={settings.diarize_threshold}
          fallback={0.5}
          min={0.1}
          max={1.5}
          step={0.05}
          onChange={(v) => update({ diarize_threshold: v })}
          hint="Lower finds more speakers. Prefer setting the number of speakers when you know it."
        />
        <Field label="Files to write" hint="The JSON transcript is always written: review needs its word timings.">
          <div className="flex gap-2">
            {formats.map((f) => {
              const on = settings.formats.includes(f);
              return (
                <button
                  key={f}
                  aria-pressed={on}
                  onClick={() =>
                    update({
                      formats: on ? settings.formats.filter((x) => x !== f) : [...settings.formats, f],
                    })
                  }
                  className={`h-8 rounded-lg border px-3 font-mono text-[12.5px] uppercase transition ${
                    on ? "border-ink bg-ink text-paper" : "border-line text-muted hover:border-line-2"
                  }`}
                >
                  .{f}
                </button>
              );
            })}
          </div>
        </Field>
        <button
          className="text-[13px] font-medium text-muted underline-offset-4 hover:text-ink hover:underline"
          onClick={() =>
            update({
              vad_threshold: undefined,
              vocab_boost: undefined,
              max_chunk_s: undefined,
              diarize_threshold: undefined,
              skip_check_threshold: undefined,
              formats: ["txt", "srt", "vtt", "json"],
            })
          }
        >
          Reset everything to the defaults
        </button>
      </div>
    </Dialog>
  );
}

