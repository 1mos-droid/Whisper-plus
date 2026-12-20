"use client";

import { useEffect, useState } from "react";
import { CheckCircle2, ExternalLink, KeyRound, XCircle } from "lucide-react";
import { meetApi, type NoteSettings } from "@/lib/meet";
import { useToast } from "@/lib/live";
import { Button, Dialog, Field, Segmented, Spinner, Switch, inputClass } from "../ui";

type Provider = Exclude<NoteSettings["provider"], "">;

const PROVIDERS: { value: Provider; label: string }[] = [
  { value: "groq", label: "Groq (free)" },
  { value: "ollama", label: "On this computer" },
  { value: "openai", label: "Other server" },
];

const HINTS: Record<Provider, React.ReactNode> = {
  groq: (
    <>
      Open models such as gpt-oss-120b on Groq&rsquo;s free plan. Your transcript is sent to Groq to write the notes.{" "}
      <a className="underline underline-offset-2" href="https://console.groq.com/keys" target="_blank" rel="noreferrer">
        Get a free key <ExternalLink size={11} className="inline" />
      </a>
    </>
  ),
  ollama: <>A model you run with Ollama. Nothing leaves this computer, but a laptop writes notes more slowly.</>,
  openai: <>Any server that speaks the OpenAI chat API: OpenRouter, LM Studio, vLLM and others.</>,
  off: <>No notes are written. Transcripts still work.</>,
};

const SUGGESTED: Record<Provider, string[]> = {
  groq: ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"],
  ollama: ["qwen3:8b", "llama3.1:8b", "gemma3:12b"],
  openai: [],
  off: [],
};

/** Who writes the meeting notes. Used on the System page and from a meeting. */
export function NoteSettingsForm({ onSaved }: { onSaved?: (s: NoteSettings) => void }) {
  const toast = useToast();
  const [cur, setCur] = useState<NoteSettings | null>(null);
  const [provider, setProvider] = useState<Provider>("groq");
  const [model, setModel] = useState("");
  const [url, setUrl] = useState("");
  const [key, setKey] = useState("");
  const [live, setLive] = useState(true);
  const [busy, setBusy] = useState(false);
  const [test, setTest] = useState<{ ok: boolean; text: string; models?: string[] } | null>(null);

  useEffect(() => {
    meetApi.noteSettings().then((s) => {
      setCur(s);
      const p: Provider = s.provider === "" || s.provider === "off" ? "groq" : s.provider;
      setProvider(p);
      setModel(s.model || SUGGESTED[p][0] || "");
      setUrl(s.url || (p === "groq" ? "https://api.groq.com/openai/v1" : ""));
      setLive(s.live_notes);
    });
  }, []);

  const pick = (p: Provider) => {
    setProvider(p);
    setTest(null);
    if (cur && p === cur.provider) {
      setModel(cur.model);
      setUrl(cur.url);
    } else {
      setModel(SUGGESTED[p][0] ?? "");
      setUrl(p === "ollama" ? "http://127.0.0.1:11434" : p === "groq" ? "https://api.groq.com/openai/v1" : "");
    }
  };

  const save = async (andTest: boolean) => {
    setBusy(true);
    setTest(null);
    try {
      const s = await meetApi.saveNoteSettings({ provider, model, url, api_key: key, live_notes: live });
      setCur(s);
      setKey("");
      onSaved?.(s);
      if (andTest) {
        const r = await meetApi.testNoteSettings();
        setTest(
          r.ok
            ? { ok: true, text: `It works. The model answered in ${(r.seconds ?? 0).toFixed(1)} s.`, models: r.models }
            : { ok: false, text: r.error || "It didn't answer.", models: r.models },
        );
      } else toast("Saved", "ok");
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setBusy(false);
    }
  };

  if (!cur) {
    return (
      <div className="flex justify-center py-8">
        <Spinner />
      </div>
    );
  }
  const needsKey = provider === "groq" || provider === "openai";
  const keyNote =
    cur.provider === provider && cur.key_set
      ? cur.key_from_env
        ? "Set by an environment variable. Type here to replace it."
        : "Saved. Leave empty to keep it."
      : provider === "groq"
        ? "Starts with gsk_. Stored only on this computer, never shown again."
        : "If the server needs one.";

  return (
    <div className="space-y-5">
      <Segmented label="Who writes the notes" value={provider} options={PROVIDERS} onChange={pick} />
      <p className="text-[13px] leading-relaxed text-muted">{HINTS[provider]}</p>

      <div className="grid gap-4 sm:grid-cols-2">
        <Field label="Model" htmlFor="ns-model" hint={SUGGESTED[provider].length ? "Suggested: " + SUGGESTED[provider].join(", ") : undefined}>
          <input
            id="ns-model"
            className={inputClass}
            value={model}
            onChange={(e) => setModel(e.target.value)}
            list="ns-models"
            placeholder={SUGGESTED[provider][0] ?? "model name"}
            autoComplete="off"
            spellCheck={false}
          />
          <datalist id="ns-models">
            {[...new Set([...(test?.models ?? []), ...SUGGESTED[provider]])].map((m) => (
              <option key={m} value={m} />
            ))}
          </datalist>
        </Field>
        {provider !== "groq" && (
          <Field label="Server address" htmlFor="ns-url">
            <input
              id="ns-url"
              className={inputClass}
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder={provider === "ollama" ? "http://127.0.0.1:11434" : "https://…/v1"}
              spellCheck={false}
            />
          </Field>
        )}
        {needsKey && (
          <Field label="API key" htmlFor="ns-key" hint={keyNote}>
            <div className="relative">
              <KeyRound size={14} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
              <input
                id="ns-key"
                type="password"
                className={`${inputClass} pl-8`}
                value={key}
                onChange={(e) => setKey(e.target.value)}
                placeholder={cur.provider === provider && cur.key_set ? "••••••••" : provider === "groq" ? "gsk_…" : ""}
                autoComplete="off"
              />
            </div>
          </Field>
        )}
      </div>

      <label className="flex items-center justify-between gap-4 rounded-xl border border-line bg-sheet-2 px-4 py-3">
        <span>
          <span className="block text-[14px] font-medium">Notes while the meeting runs</span>
          <span className="block text-[12.5px] text-muted">A short &ldquo;so far&rdquo; every few minutes, so you can catch up mid-meeting.</span>
        </span>
        <Switch checked={live} onChange={setLive} label="Notes while the meeting runs" />
      </label>

      {test && (
        <div
          className={`flex items-start gap-2 rounded-xl px-4 py-3 text-[13.5px] ${test.ok ? "bg-ok/10 text-ok" : "bg-del/8 text-del"}`}
          role="status"
        >
          {test.ok ? <CheckCircle2 size={16} className="mt-0.5 shrink-0" /> : <XCircle size={16} className="mt-0.5 shrink-0" />}
          <span>{test.text}</span>
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        <Button variant="primary" onClick={() => save(true)} disabled={busy || !model}>
          {busy ? <Spinner /> : null} Save and test
        </Button>
        <Button onClick={() => save(false)} disabled={busy || !model}>
          Save
        </Button>
      </div>
    </div>
  );
}

export function NoteSettingsDialog({
  open,
  onClose,
  onSaved,
}: {
  open: boolean;
  onClose: () => void;
  onSaved?: (s: NoteSettings) => void;
}) {
  return (
    <Dialog open={open} onClose={onClose} title="Meeting notes" wide>
      {open && <NoteSettingsForm onSaved={onSaved} />}
    </Dialog>
  );
}
