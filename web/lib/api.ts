import type { Correction, Glossary, Job, ReviewState, SearchResult, Settings, SystemInfo, Target, Timing } from "./types";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { cache: "no-store", ...init });
  } catch {
    throw new ApiError("Can't reach the whisper+ server. Is it running?", 0);
  }
  const text = await res.text();
  let data: unknown = undefined;
  try {
    data = text ? JSON.parse(text) : undefined;
  } catch {
    /* not JSON: an error page */
  }
  if (!res.ok) {
    const msg = (data as { error?: string } | undefined)?.error || `Request failed (${res.status})`;
    throw new ApiError(msg, res.status);
  }
  return data as T;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export interface Activity {
  active: number;
  listening: number;
}

export const api = {
  jobs: () => request<{ jobs: Job[] }>("/api/jobs"),
  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  rename: (id: string, title: string) => request<Job>(`/api/jobs/${id}`, json("PATCH", { title })),
  setReviewGlossary: (id: string, name: string) =>
    request<Job>(`/api/jobs/${id}`, json("PATCH", { review_glossary: name })),
  remove: (id: string) => request<{ deleted: string }>(`/api/jobs/${id}`, json("DELETE")),
  cancel: (id: string) => request<Job>(`/api/jobs/${id}/cancel`, json("POST")),
  retry: (id: string, settings?: Settings) =>
    request<Job>(`/api/jobs/${id}/retry`, json("POST", settings ? { settings } : {})),

  /** Every finished transcript (and your corrections), for the words in q. */
  search: (q: string, signal?: AbortSignal) => request<SearchResult>(`/api/search?q=${encodeURIComponent(q)}`, { signal }),

  system: (refresh = false) => request<SystemInfo>(`/api/system${refresh ? "?refresh=1" : ""}`),

  glossaries: () => request<{ glossaries: Glossary[] }>("/api/glossaries"),
  createGlossary: (name: string, terms: string[]) => request<Glossary>("/api/glossaries", json("POST", { name, terms })),
  saveGlossary: (name: string, terms: string[]) =>
    request<Glossary>(`/api/glossaries/${encodeURIComponent(name)}`, json("PUT", { terms })),
  deleteGlossary: (name: string) =>
    request<{ deleted: string }>(`/api/glossaries/${encodeURIComponent(name)}`, json("DELETE")),

  review: (id: string, open = false) =>
    request<{ state: ReviewState }>(`/api/jobs/${id}/review${open ? "?open=1" : ""}`),
  correct: (id: string, target: Target, edited: string, addToGlossary: boolean, activity?: Activity) =>
    request<{ state: ReviewState; correction: Correction; replaced: number }>(
      `/api/jobs/${id}/review/correct`,
      json("POST", { target, edited, add_to_glossary: addToGlossary, activity }),
    ),
  revert: (id: string, correctionId: number, activity?: Activity) =>
    request<{ state: ReviewState; reverted: boolean }>(
      `/api/jobs/${id}/review/revert`,
      json("POST", { id: correctionId, activity }),
    ),
  renameSpeaker: (id: string, label: string, name: string, activity?: Activity) =>
    request<{ state: ReviewState }>(`/api/jobs/${id}/review/speakers`, json("POST", { label, name, activity })),
  activity: (id: string, a: Activity) => request<{ timing: Timing }>(`/api/jobs/${id}/review/activity`, json("POST", a)),
  exportReview: (id: string, activity?: Activity) =>
    request<{ written: string[]; timing: Timing }>(`/api/jobs/${id}/review/export`, json("POST", { activity })),
};

/** Upload files with progress. Resolves with the created jobs. */
export function uploadFiles(
  files: File[],
  settings: Settings,
  onProgress: (fraction: number) => void,
  title?: string,
): { promise: Promise<Job[]>; abort: () => void } {
  const xhr = new XMLHttpRequest();
  const promise = new Promise<Job[]>((resolve, reject) => {
    const form = new FormData();
    form.append("settings", JSON.stringify(settings)); // settings first: the server streams
    if (title) form.append("title", title);
    for (const f of files) form.append("file", f, f.name);
    xhr.open("POST", "/api/jobs");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      let data: { jobs?: Job[]; error?: string } = {};
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300 && data.jobs) resolve(data.jobs);
      else reject(new ApiError(data.error || `Upload failed (${xhr.status})`, xhr.status));
    };
    xhr.onerror = () => reject(new ApiError("Upload failed: the connection dropped.", 0));
    xhr.onabort = () => reject(new ApiError("Upload cancelled.", 0));
    xhr.send(form);
  });
  return { promise, abort: () => xhr.abort() };
}

export const fileUrl = (id: string, name: string, inline = false) =>
  `/api/jobs/${id}/files/${name}${inline ? "?inline=1" : ""}`;
