"use client";

import { forwardRef, useEffect, useRef } from "react";

type Variant = "primary" | "signal" | "quiet" | "ghost" | "danger";
type Size = "sm" | "md" | "lg";

const variants: Record<Variant, string> = {
  primary: "bg-ink text-paper hover:bg-ink-2 shadow-[0_1px_0_rgb(0_0_0/0.2)]",
  signal: "bg-signal text-white hover:brightness-110 shadow-[0_1px_0_rgb(0_0_0/0.15)]",
  quiet: "bg-sheet text-ink border border-line hover:border-line-2 hover:bg-sheet-2",
  ghost: "text-ink-2 hover:bg-sheet-2 hover:text-ink",
  danger: "bg-sheet text-del border border-line hover:border-del/50 hover:bg-del/5",
};
const sizes: Record<Size, string> = {
  sm: "h-8 px-3 text-[13px] gap-1.5 rounded-lg",
  md: "h-10 px-4 text-sm gap-2 rounded-xl",
  lg: "h-12 px-6 text-[15px] gap-2.5 rounded-2xl",
};

export const Button = forwardRef<
  HTMLButtonElement,
  React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size }
>(function Button({ variant = "quiet", size = "md", className = "", type = "button", ...rest }, ref) {
  return (
    <button
      ref={ref}
      type={type}
      className={`inline-flex shrink-0 select-none items-center justify-center font-medium whitespace-nowrap transition active:translate-y-px disabled:pointer-events-none disabled:opacity-45 ${variants[variant]} ${sizes[size]} ${className}`}
      {...rest}
    />
  );
});

export function IconButton({
  label,
  className = "",
  children,
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={`inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl text-ink-2 transition hover:bg-sheet-2 hover:text-ink active:translate-y-px disabled:opacity-40 ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

export function Switch({
  checked,
  onChange,
  label,
  id,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  id?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      id={id}
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={`relative h-6 w-10 shrink-0 rounded-full transition ${checked ? "bg-ink" : "bg-line-2"}`}
    >
      <span
        className={`absolute top-0.5 left-0.5 h-5 w-5 rounded-full bg-sheet shadow transition-transform ${
          checked ? "translate-x-4" : ""
        }`}
      />
    </button>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { value: T; label: React.ReactNode }[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-xl border border-line bg-sheet-2 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          role="radio"
          type="button"
          aria-checked={value === o.value}
          onClick={() => onChange(o.value)}
          className={`h-8 rounded-[10px] px-3 text-[13px] font-medium transition ${
            value === o.value ? "bg-sheet text-ink shadow-card" : "text-muted hover:text-ink"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Kbd({ children }: { children: React.ReactNode }) {
  return (
    <kbd className="inline-flex h-5 min-w-5 items-center justify-center rounded-md border border-line-2 border-b-2 bg-sheet px-1.5 font-mono text-[11px] text-ink-2">
      {children}
    </kbd>
  );
}

export function Pill({
  children,
  tone = "neutral",
  className = "",
}: {
  children: React.ReactNode;
  tone?: "neutral" | "signal" | "ok" | "warn" | "del" | "fix";
  className?: string;
}) {
  const tones = {
    neutral: "bg-sheet-2 text-ink-2 border-line",
    signal: "bg-signal-soft text-signal border-transparent",
    ok: "bg-ok/10 text-ok border-transparent",
    warn: "bg-warn/12 text-warn border-transparent",
    del: "bg-del/10 text-del border-transparent",
    fix: "bg-fix-soft text-fix border-transparent",
  };
  return (
    <span
      className={`inline-flex h-6 items-center gap-1.5 rounded-full border px-2.5 text-[12px] font-medium whitespace-nowrap ${tones[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

/** A modal on the native <dialog>: focus trap, Esc and backdrop for free. */
export function Dialog({
  open,
  onClose,
  title,
  children,
  wide = false,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  children: React.ReactNode;
  wide?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}
      className={`m-auto w-[calc(100%-2rem)] ${
        wide ? "max-w-3xl" : "max-w-lg"
      } rounded-3xl border border-line bg-sheet p-0 text-ink shadow-float backdrop:bg-ink/30 backdrop:backdrop-blur-[2px] open:animate-rise`}
    >
      <div className="flex items-center justify-between border-b border-line px-6 py-4">
        <h2 className="font-display text-2xl">{title}</h2>
        <button
          onClick={onClose}
          className="rounded-lg px-2 py-1 text-sm text-muted hover:bg-sheet-2 hover:text-ink"
          aria-label="Close"
        >
          Esc
        </button>
      </div>
      <div className="max-h-[75vh] overflow-auto px-6 py-5 scroll-soft">{children}</div>
    </dialog>
  );
}

export function Field({
  label,
  hint,
  children,
  htmlFor,
}: {
  label: string;
  hint?: React.ReactNode;
  children: React.ReactNode;
  htmlFor?: string;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={htmlFor} className="text-[13px] font-medium text-ink-2">
        {label}
      </label>
      {children}
      {hint && <p className="text-[12px] leading-snug text-muted">{hint}</p>}
    </div>
  );
}

export const inputClass =
  "h-10 w-full rounded-xl border border-line bg-sheet px-3 text-sm text-ink placeholder:text-faint transition hover:border-line-2 focus:border-ink focus:outline-none";

export function Spinner({ className = "" }: { className?: string }) {
  return (
    <span
      aria-hidden
      className={`inline-block h-4 w-4 animate-spin rounded-full border-2 border-current border-r-transparent ${className}`}
    />
  );
}

export function SpeakerDot({ color, className = "" }: { color: string; className?: string }) {
  return <span aria-hidden className={`inline-block h-2 w-2 shrink-0 rounded-full ${className}`} style={{ background: color }} />;
}
