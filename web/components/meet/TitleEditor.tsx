"use client";

import { useEffect, useRef, useState } from "react";
import { Pencil } from "lucide-react";
import { useToast } from "@/lib/live";
import { meetApi, type Meeting } from "@/lib/meet";

/** The meeting's name, renamed in place: click, type, Enter. */
export function TitleEditor({
  meeting,
  onSaved,
  size = "lg",
}: {
  meeting: Pick<Meeting, "id" | "title">;
  onSaved: (title: string) => void;
  size?: "sm" | "lg";
}) {
  const toast = useToast();
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(meeting.title);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (editing) input.current?.select();
  }, [editing]);

  const cls =
    size === "lg"
      ? "font-display text-[40px] leading-[1.05] tracking-tight sm:text-[52px]"
      : "text-[16px] font-semibold";
  const save = async () => {
    const t = value.trim();
    setEditing(false);
    if (!t || t === meeting.title) return;
    onSaved(t);
    try {
      await meetApi.rename(meeting.id, t);
    } catch (e) {
      toast((e as Error).message, "error");
      onSaved(meeting.title);
    }
  };
  if (editing) {
    return (
      <input
        ref={input}
        aria-label="Meeting name"
        value={value}
        maxLength={120}
        onChange={(e) => setValue(e.target.value)}
        onBlur={save}
        onKeyDown={(e) => {
          if (e.key === "Enter") void save();
          if (e.key === "Escape") {
            setValue(meeting.title);
            setEditing(false);
          }
        }}
        className={`${cls} w-full rounded-lg bg-transparent outline-none ring-2 ring-fix/40`}
      />
    );
  }
  return (
    <button
      type="button"
      onClick={() => {
        setValue(meeting.title);
        setEditing(true);
      }}
      className={`group inline-flex max-w-full items-center gap-2 rounded-lg text-left ${cls}`}
      title="Rename"
    >
      <span className="truncate">{meeting.title}</span>
      <Pencil size={size === "lg" ? 18 : 13} className="shrink-0 text-faint opacity-0 transition group-hover:opacity-100" aria-hidden />
      <span className="sr-only">Rename</span>
    </button>
  );
}
