/** 75.3 -> "1:15", 3725 -> "1:02:05" */
export function clock(seconds: number | null | undefined): string {
  const s = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor(s / 60) % 60;
  const x = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${x}` : `${m}:${x}`;
}

/** 75.3 -> "1:15.3" for precise positions */
export function clockTenths(seconds: number): string {
  const t = Math.max(0, seconds);
  return `${clock(t)}.${Math.floor((t % 1) * 10)}`;
}

/** Human duration: "42 s", "3 min", "1 h 12 min" */
export function duration(seconds: number | null | undefined): string {
  const s = Math.round(seconds || 0);
  if (s < 60) return `${s} s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  const rest = m % 60;
  return rest ? `${h} h ${rest} min` : `${h} h`;
}

export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${units[i]}`;
}

export function relative(iso: string | undefined): string {
  if (!iso) return "";
  const d = new Date(iso).getTime();
  const diff = (Date.now() - d) / 1000;
  if (diff < 45) return "just now";
  if (diff < 3600) return `${Math.round(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.round(diff / 3600)} h ago`;
  if (diff < 86400 * 7) return `${Math.round(diff / 86400)} d ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

export function plural(n: number, one: string, many = one + "s"): string {
  return `${n.toLocaleString()} ${n === 1 ? one : many}`;
}

/** Stable colour slot for a speaker label, in order of first appearance. */
export function speakerSlot(label: string | null | undefined, order: string[]): number {
  if (!label) return -1;
  const i = order.indexOf(label);
  return (i < 0 ? order.length : i) % 8;
}

export const speakerVar = (slot: number) => (slot < 0 ? "var(--faint)" : `var(--spk-${slot})`);
