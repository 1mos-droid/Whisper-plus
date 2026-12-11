"use client";

import { useMemo, useState } from "react";
import { BookOpen, Plus, Save, Trash2 } from "lucide-react";
import { Button, Dialog, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { plural, relative } from "@/lib/format";
import { useGlossaries } from "@/lib/hooks";
import { useToast } from "@/lib/live";

const NAME = /^[A-Za-z0-9_-](?:[A-Za-z0-9 _-]{0,58}[A-Za-z0-9_-])?$/;

function parse(text: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of text.split("\n")) {
    const t = raw.trim();
    if (!t || t.startsWith("#")) continue;
    const k = t.toLowerCase();
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(t);
  }
  return out;
}

export default function Glossaries() {
  const toast = useToast();
  const { list, reload } = useGlossaries();
  const [current, setCurrent] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [saving, setSaving] = useState(false);
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [confirm, setConfirm] = useState(false);

  const selected = list?.find((g) => g.name === current) ?? list?.[0] ?? null;
  // load the terms into the box whenever another glossary (or a newer copy) is shown
  const shown = selected ? `${selected.name}\0${selected.updated}` : "";
  const [loaded, setLoaded] = useState("");
  if (loaded !== shown) {
    setLoaded(shown);
    setText(selected ? selected.terms.join("\n") : "");
  }

  const terms = useMemo(() => parse(text), [text]);
  const dirty = selected ? terms.join("\n") !== selected.terms.join("\n") : false;
  const longest = terms.filter((t) => t.length > 100);

  const save = async () => {
    if (!selected) return;
    setSaving(true);
    try {
      await api.saveGlossary(selected.name, terms);
      await reload();
      toast(`Saved ${plural(terms.length, "term")}`, "ok");
    } catch (e) {
      toast((e as Error).message, "error");
    } finally {
      setSaving(false);
    }
  };
  const create = async () => {
    const n = newName.trim();
    try {
      await api.createGlossary(n, []);
      await reload();
      setCurrent(n);
      setCreating(false);
      setNewName("");
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };
  const remove = async () => {
    if (!selected) return;
    try {
      await api.deleteGlossary(selected.name);
      setCurrent(null);
      setConfirm(false);
      await reload();
      toast("Glossary deleted");
    } catch (e) {
      toast((e as Error).message, "error");
    }
  };

  return (
    <div className="mx-auto max-w-[1200px] px-4 pt-10 pb-24 sm:px-6 lg:pt-14">
      <header className="grid gap-6 lg:grid-cols-[1.2fr_1fr] lg:items-end">
        <div className="animate-rise">
          <p className="mb-3 text-[12.5px] font-semibold tracking-[0.14em] text-signal uppercase">Glossaries</p>
          <h1 className="font-display text-[52px] leading-[0.95] tracking-tight sm:text-[68px]">The words it must get right</h1>
        </div>
        <p className="max-w-md text-[15px] leading-relaxed text-ink-2">
          Names, places, course codes, jargon. With Parakeet, each chunk is decoded twice, once with these terms boosted,
          and only the glossary fixes are kept. Every transcript then gets your exact spelling and capitals.
        </p>
      </header>

      <div className="mt-12 grid gap-8 lg:grid-cols-[280px_minmax(0,1fr)]">
        <nav aria-label="Glossaries" className="space-y-1">
          {list === null ? (
            <Spinner />
          ) : (
            list.map((g) => (
              <button
                key={g.name}
                onClick={() => setCurrent(g.name)}
                aria-current={g.name === selected?.name}
                className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                  g.name === selected?.name ? "bg-sheet shadow-card ring-1 ring-line" : "hover:bg-sheet-2"
                }`}
              >
                <BookOpen size={16} className="shrink-0 text-muted" />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-[14px] font-medium">{g.name}</span>
                  <span className="block text-[12px] text-muted">
                    {plural(g.terms.length, "term")} · {relative(g.updated)}
                  </span>
                </span>
              </button>
            ))
          )}
          <Button variant="ghost" className="mt-2 w-full justify-start" onClick={() => setCreating(true)}>
            <Plus size={15} /> New glossary
          </Button>
        </nav>

        {selected ? (
          <section className="rounded-3xl border border-line bg-sheet p-5 shadow-card sm:p-7">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-[32px] leading-tight">{selected.name}</h2>
                <p className="text-[13px] text-muted">
                  One term per line. Lines starting with # are notes. {plural(terms.length, "term")}
                  {dirty && " · unsaved"}
                </p>
              </div>
              <div className="flex gap-2">
                <Button variant="danger" onClick={() => setConfirm(true)}>
                  <Trash2 size={14} /> Delete
                </Button>
                <Button variant="primary" onClick={save} disabled={!dirty || saving || longest.length > 0}>
                  {saving ? <Spinner /> : <Save size={14} />} Save
                </Button>
              </div>
            </div>
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "s") {
                  e.preventDefault();
                  if (dirty) save();
                }
              }}
              spellCheck={false}
              aria-label={`Terms in ${selected.name}`}
              placeholder={"CHEMSA\nKwame Nkrumah\nKNUST\nAsantehene"}
              className="mt-5 h-[52vh] min-h-[280px] w-full resize-y rounded-2xl border border-line bg-paper p-4 font-mono text-[14px] leading-[1.8] focus:border-ink focus:outline-none"
            />
            {longest.length > 0 && (
              <p className="mt-2 text-[13px] text-del">Terms can be at most 100 characters: {longest[0].slice(0, 40)}…</p>
            )}
            <p className="mt-3 text-[12.5px] text-muted">
              Tip: while reviewing a transcript, tick &ldquo;Add to glossary&rdquo; on a correction to grow this list as you work.
              Boosting roughly doubles recognition time on CPU.
            </p>
          </section>
        ) : (
          list !== null && (
            <section className="rounded-3xl border border-dashed border-line-2 px-6 py-16 text-center">
              <p className="font-display text-3xl">No glossaries yet</p>
              <p className="mx-auto mt-2 max-w-sm text-muted">
                Make one for each course, show or client, and choose it when you transcribe.
              </p>
              <Button variant="primary" className="mt-6" onClick={() => setCreating(true)}>
                <Plus size={15} /> New glossary
              </Button>
            </section>
          )
        )}
      </div>

      <Dialog open={creating} onClose={() => setCreating(false)} title="New glossary">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (NAME.test(newName.trim())) create();
          }}
        >
          <label htmlFor="gname" className="text-[13px] text-muted">
            Name
          </label>
          <input
            id="gname"
            autoFocus
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="e.g. Physics 101"
            className="mt-1 h-11 w-full rounded-xl border border-line bg-paper px-3 focus:border-ink focus:outline-none"
          />
          <p className="mt-2 text-[12.5px] text-muted">Letters, numbers, spaces, dashes and underscores, up to 60 characters.</p>
          <div className="mt-6 flex justify-end gap-2">
            <Button onClick={() => setCreating(false)}>Cancel</Button>
            <Button type="submit" variant="primary" disabled={!NAME.test(newName.trim())}>
              Create
            </Button>
          </div>
        </form>
      </Dialog>
      <Dialog open={confirm} onClose={() => setConfirm(false)} title={`Delete ${selected?.name ?? ""}?`}>
        <p className="text-[14px] text-ink-2">
          Transcripts already made keep their spelling. New ones can&rsquo;t use this glossary any more.
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <Button onClick={() => setConfirm(false)}>Keep it</Button>
          <Button variant="danger" onClick={remove}>
            <Trash2 size={14} /> Delete
          </Button>
        </div>
      </Dialog>
    </div>
  );
}
