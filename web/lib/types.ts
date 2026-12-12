// Mirrors the JSON written by web/internal (Go). Keep in step with
// internal/store/store.go, internal/review/review.go and internal/engine.

export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled";

export interface Settings {
  model: string;
  language: string;
  diarize: boolean;
  num_speakers?: number;
  glossary?: string;
  vocab_boost?: number;
  vad_threshold?: number;
  max_chunk_s?: number;
  skip_check_threshold?: number;
  diarize_threshold?: number;
  formats: string[];
}

export interface Progress {
  stage: string;
  fraction: number;
  detail: string;
}

export interface Summary {
  status: "ok" | "no_speech" | "no_text_returned" | "partial" | string;
  duration: number;
  model: string;
  words: number;
  segments: number;
  speakers: { label: string; seconds: number }[];
  warnings: string[];
  skipped: number;
  skipped_seconds: number;
  empty_chunks: number;
  timings: Record<string, number | null>;
  mean_confidence: number | null;
  preview: string;
}

export interface Job {
  id: string;
  title: string;
  file_name: string;
  stem: string;
  size: number;
  settings: Settings;
  status: JobStatus;
  progress: Progress;
  error?: string;
  log?: string[];
  summary?: Summary;
  outputs?: string[];
  has_audio: boolean;
  has_peaks: boolean;
  review_glossary?: string;
  attempts: number;
  created_at: string;
  updated_at: string;
  started_at?: string;
  finished_at?: string;
  queue_position: number;
}

export interface Model {
  id: string;
  name: string;
  languages: string;
  summary: string;
  status: "tested" | "experimental";
  speed: string;
  word_times: boolean;
  vocabulary: boolean;
  download?: string;
  size_mb?: number;
  needs?: string;
  recommended?: boolean;
}

export interface Check {
  key: string;
  label: string;
  ok: boolean | null;
  detail: string;
  required: boolean;
}

export interface Doctor {
  checks: Check[];
  models: { name: string; downloaded: boolean }[];
  cpu_count: number;
  version: string;
  ok: boolean;
}

export interface SystemInfo {
  models: Model[];
  languages: { code: string; name: string }[];
  formats: string[];
  engine: {
    alive: boolean;
    pid: number;
    since: string;
    worker_pid: number;
    current_job: string;
    python: string;
    go: string;
    os: string;
  };
  doctor: { at: string; report: Doctor | null; error?: string };
  jobs: Record<string, number>;
  audio_seconds: number;
  queue: string[];
  max_upload_mb: number;
  data_dir: string;
  accepted_suffixes: string[];
}

export interface Glossary {
  name: string;
  terms: string[];
  updated: string;
}

export interface EngineStatus {
  alive: boolean;
  worker: boolean;
  current_job: string;
}

// ------------------------------------------------------------------ review

export interface StateWord {
  start: number;
  end: number;
  text: string;
  speaker: string | null;
  approx: boolean;
  confidence: number | null;
}

export interface StateSegment {
  index: number;
  start: number;
  end: number;
  speaker: string | null;
  text: string;
  approx: boolean;
  word_indices: number[];
}

export interface Gap {
  start: number;
  end: number;
  seconds: number;
}

export type Target =
  | { kind: "words"; start: number; end: number }
  | { kind: "segment"; index: number }
  | { kind: "gap"; index: number };

export interface Correction {
  id: number;
  target: Target;
  original: string;
  edited: string;
  saved_at: string;
  active_seconds_at_save: number;
  added_to_glossary: boolean;
}

export interface Timing {
  active_seconds: number;
  listening_seconds: number;
  first_edit_active_seconds: number | null;
  sittings: number;
}

export interface GapSummary {
  skipped_stretches: number;
  speech_confirmed: number;
  no_speech: number;
  not_yet_reviewed: number;
  total_gap_time_containing_confirmed_speech_s: number;
}

export interface ReviewState {
  name: string;
  source: string;
  status: string;
  duration: number;
  model: string;
  has_audio: boolean;
  glossary: string | null;
  words: StateWord[];
  segments: StateSegment[];
  skipped: Gap[];
  gap_summary: GapSummary;
  corrections: Correction[];
  timing: Timing;
  speaker_names: Record<string, string>;
  warnings: string[];
}

export interface Peaks {
  seconds: number;
  per_second: number;
  peaks: number[];
}

// ------------------------------------------------------------------ search

/** One place a search was found: a sentence, or a correction you typed. */
export interface SearchHit {
  job_id: string;
  title: string;
  start: number;
  speaker?: string;
  text: string;
  /** [start, end) character offsets into text to highlight */
  marks: [number, number][];
  fix?: boolean;
  original?: string;
}

export interface SearchResult {
  query: string;
  hits: SearchHit[];
  searched: number;
  truncated: boolean;
}
