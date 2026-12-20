"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Moon, Sun } from "lucide-react";
import { useEffect, useState, useSyncExternalStore } from "react";
import { useLive } from "@/lib/live";
import { ShortcutsDialog } from "./Shortcuts";

const NAV = [
  { href: "/", label: "Studio" },
  { href: "/meet", label: "Meetings" },
  { href: "/library", label: "Library" },
  { href: "/glossaries", label: "Glossaries" },
  { href: "/system", label: "System" },
];

export function Logo({ className = "" }: { className?: string }) {
  return (
    <span className={`inline-flex items-baseline gap-0.5 ${className}`}>
      <svg viewBox="0 0 22 16" className="mr-1.5 h-[15px] w-[20px] self-center" aria-hidden>
        {[1, 5, 9, 13, 17].map((x, i) => (
          <rect
            key={x}
            x={x}
            width="2.6"
            rx="1.3"
            y={[6, 2, 0, 3, 6][i]}
            height={[4, 12, 16, 10, 4][i]}
            fill={i === 2 ? "var(--signal)" : "currentColor"}
          />
        ))}
      </svg>
      <span className="hidden font-display text-[26px] leading-none italic tracking-tight min-[480px]:inline">whisper</span>
      <span className="hidden font-display text-[26px] leading-none text-signal min-[480px]:inline">+</span>
    </span>
  );
}

function EngineBadge() {
  const { engine, connected, list } = useLive();
  const running = list.find((j) => j.status === "running");
  const queued = list.filter((j) => j.status === "queued").length;
  let tone = "bg-ok";
  let text = "Engine ready";
  if (!connected) {
    tone = "bg-del";
    text = "Reconnecting…";
  } else if (running) {
    tone = "bg-signal";
    text = `Transcribing${queued ? ` · ${queued} waiting` : ""}`;
  } else if (queued) {
    tone = "bg-warn";
    text = `${queued} waiting`;
  } else if (engine && !engine.alive) {
    tone = "bg-faint";
    text = "Engine idle";
  }
  return (
    <Link
      href={running ? `/t/${running.id}` : "/system"}
      className="hidden h-8 items-center gap-2 rounded-full border border-line bg-sheet px-3 text-[12.5px] font-medium text-ink-2 transition hover:border-line-2 sm:inline-flex"
    >
      <span className={`h-2 w-2 rounded-full ${tone} ${running ? "animate-pulse-dot" : ""}`} aria-hidden />
      {text}
    </Link>
  );
}

// The theme lives on <html data-theme>, set before paint by the layout's script.
function subscribeTheme(f: () => void) {
  const mo = new MutationObserver(f);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return () => mo.disconnect();
}
const readTheme = () => (document.documentElement.dataset.theme === "dark" ? "dark" : "light");

function ThemeToggle() {
  const theme = useSyncExternalStore(subscribeTheme, readTheme, () => null);
  const flip = () => {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("wp-theme", next);
    } catch {
      /* private mode */
    }
  };
  return (
    <button
      onClick={flip}
      aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}
      title="Theme"
      className="inline-flex h-8 w-8 items-center justify-center rounded-full text-ink-2 transition hover:bg-sheet-2 hover:text-ink"
    >
      {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
    </button>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const [help, setHelp] = useState(false);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select, [contenteditable=true]")) return;
      if (e.key === "?" && !e.metaKey && !e.ctrlKey) {
        e.preventDefault();
        setHelp(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const active = (href: string) =>
    href === "/"
      ? path === "/"
      : path.startsWith(href) || (href === "/library" && path.startsWith("/t/")) || (href === "/meet" && path.startsWith("/m/"));
  return (
    <div className="flex min-h-screen flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:bg-ink focus:px-3 focus:py-2 focus:text-paper">
        Skip to content
      </a>
      <header className="sticky top-0 z-40 border-b border-line/80 bg-paper/85 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center gap-3 px-4 sm:gap-6 sm:px-6">
          <Link href="/" aria-label="whisper+ home" className="text-ink">
            <Logo />
          </Link>
          <nav aria-label="Main" className="flex min-w-0 items-center gap-0.5 overflow-x-auto [scrollbar-width:none]">
            {NAV.map((n) => (
              <Link
                key={n.href}
                href={n.href}
                aria-current={active(n.href) ? "page" : undefined}
                className={`relative rounded-lg px-2 py-1.5 text-[13.5px] sm:px-3 font-medium transition ${
                  active(n.href) ? "text-ink" : "text-muted hover:text-ink"
                }`}
              >
                {n.label}
                {active(n.href) && <span className="absolute inset-x-2 -bottom-[13px] sm:inset-x-3 h-[2px] rounded-full bg-signal" />}
              </Link>
            ))}
          </nav>
          <div className="ml-auto flex shrink-0 items-center gap-2">
            <EngineBadge />
            <button
              onClick={() => setHelp(true)}
              className="hidden h-8 items-center rounded-full px-2.5 font-mono text-[12px] text-muted transition hover:bg-sheet-2 hover:text-ink md:inline-flex"
              aria-label="Keyboard shortcuts"
              title="Keyboard shortcuts"
            >
              ?
            </button>
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main id="main" className="flex-1">
        {children}
      </main>
      <ShortcutsDialog open={help} onClose={() => setHelp(false)} />
    </div>
  );
}
