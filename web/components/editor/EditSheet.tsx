"use client";

import { useEffect, useRef, useState } from "react";
import { BookPlus, Check, CheckCheck, ListChecks, Play, Plus, RotateCcw, SkipForward, X } from "lucide-react";
import { Button, Kbd } from "../ui";

export interface Selection {
  kind: "words" | "segment" | "gap";
  start?: number;
  end?: number;
  index?: number;
  fixId?: number; // the selection is an existing correction
}

interface Props {
  selection: Selection;
  heard: string; // what the model wrote, or "" for a gap
  initial: string; // the box's starting text
  seconds?: number; // length of a gap
  glossary: string | null;
  glossaries: string[];
  extending: boolean;
  onExtend: () => void;
  onSave: (text: string, addToGlossary: boolean) => void;
  onNothing: () => void;
  onReplay: () => void;
  onRevert: (() => void) | null;
  onPickGlossary: (name: string) => void;
  /** "Looks right": keep the words as they are (null when it doesn't apply) */
  onConfirm: (() => void) | null;
  /** set while walking through "Check next" */
  walk: { left: number; onSkip: () => void } | null;
  onClose: () => void;
  busy: boolean;
}

/**
 * The correction editor, docked to the bottom so the words stay visible.
 * The parent keys it by selection, so a new selection starts fresh.
 */
export function EditSheet(p: Props) {
  const box = useRef<HTMLInputElement>(null);
  const [text, setText] = useState(p.initial);
  const [gloss, setGloss] = useState(false);
  const isGap = p.selection.kind === "gap";

  useEffect(() => {
    const t = setTimeout(() => {
      box.current?.focus();
      box.current?.select();
    }, 30);
    return () => clearTimeout(t);
  }, []);

  const save = () => p.onSave(text, gloss);

  return (
    <section
      aria-label="Correct the selected words"
      className="fixed inset-x-0 bottom-0 z-30 animate-rise border-t border-line bg-sheet/95 shadow-float backdrop-blur-md"
    >
      <div className="mx-auto max-w-[1100px] px-4 pt-4 pb-5 sm:px-6">
        <div className="mb-3 flex flex-wrap items-baseline gap-x-2 text-[13.5px] text-muted">
          {p.walk && (
            <span className="mr-1 inline-flex items-center gap-1.5 self-center rounded-full bg-signal-soft px-2.5 py-0.5 text-[12px] font-medium text-signal">
              <ListChecks size={12} /> Checking · {p.walk.left} left
            </span>
          )}
          {isGap ? (
            <span>
              The model never heard these {p.seconds?.toFixed(1)} seconds. Type what was said, or mark that nothing was.
            </span>
          ) : (
            <>
              <span>Heard as</span>
              <q className="font-read text-[17px] text-ink">{p.heard || "(nothing)"}</q>
            </>
          )}
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            save();
          }}
          className="flex flex-wrap items-center gap-2.5"
        >
          <input
            ref={box}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                p.onClose();
              }
            }}
            aria-label="Correction"
            autoComplete="off"
            spellCheck
            placeholder={isGap ? "What was said here" : "Leave empty to delete the words"}
            className="h-12 min-w-0 flex-[1_1_320px] rounded-xl border border-line-2 bg-paper px-4 font-read text-[19px] focus:border-ink focus:outline-none"
          />
          <Button type="submit" variant="primary" size="lg" disabled={p.busy}>
            <Check size={17} /> Save
          </Button>
          {isGap && (
            <Button size="lg" onClick={p.onNothing} disabled={p.busy}>
              Nothing said here
            </Button>
          )}
          {p.onConfirm && (
            <Button size="lg" onClick={p.onConfirm} disabled={p.busy} title="The words are right as they are (Enter without changes)">
              <CheckCheck size={17} /> Looks right
            </Button>
          )}
          {p.walk && (
            <Button size="lg" variant="ghost" onClick={p.walk.onSkip} disabled={p.busy} title="Leave this one for later">
              <SkipForward size={16} /> Skip
            </Button>
          )}
        </form>
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <Button size="sm" variant="ghost" onClick={p.onReplay}>
            <Play size={13} /> Play again
          </Button>
          {p.selection.kind === "words" && !p.selection.fixId && (
            <Button size="sm" variant={p.extending ? "primary" : "ghost"} onClick={p.onExtend} aria-pressed={p.extending}>
              <Plus size={13} /> {p.extending ? "Now tap the last word" : "Select more words"}
            </Button>
          )}
          {!isGap &&
            (p.glossary ? (
              <label className="inline-flex h-8 cursor-pointer items-center gap-2 rounded-lg px-2.5 text-[13px] text-ink-2 hover:bg-sheet-2">
                <input type="checkbox" checked={gloss} onChange={(e) => setGloss(e.target.checked)} className="accent-[var(--ink)]" />
                <BookPlus size={13} /> Add to <span className="font-medium">{p.glossary}</span>
              </label>
            ) : p.glossaries.length ? (
              <label className="inline-flex h-8 items-center gap-2 rounded-lg px-2.5 text-[13px] text-muted">
                <BookPlus size={13} /> Glossary for new terms
                <select
                  className="h-7 rounded-md border border-line bg-sheet px-1 text-[12.5px] text-ink"
                  value=""
                  onChange={(e) => e.target.value && p.onPickGlossary(e.target.value)}
                >
                  <option value="">Choose…</option>
                  {p.glossaries.map((g) => (
                    <option key={g}>{g}</option>
                  ))}
                </select>
              </label>
            ) : null)}
          {p.onRevert && (
            <Button size="sm" variant="ghost" onClick={p.onRevert} disabled={p.busy}>
              <RotateCcw size={13} /> Undo this correction
            </Button>
          )}
          <span className="ml-auto hidden items-center gap-1.5 text-[12px] text-faint md:inline-flex">
            <Kbd>Enter</Kbd> saves <Kbd>Esc</Kbd> closes
          </span>
          <Button size="sm" variant="ghost" onClick={p.onClose} aria-label="Close">
            <X size={14} />
          </Button>
        </div>
      </div>
    </section>
  );
}
