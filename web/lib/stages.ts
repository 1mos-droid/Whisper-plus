import type { Job } from "./types";

// The pipeline's progress stages (whisperplus/pipeline.py STAGES), in order,
// with the words the app uses for them.
export interface Stage {
  key: string;
  label: string;
  hint: string;
}

export const STAGES: Stage[] = [
  { key: "load", label: "Load", hint: "Load the model (the first run downloads it)" },
  { key: "normalise", label: "Prepare", hint: "Convert to 16 kHz mono with ffmpeg" },
  { key: "vad", label: "Find speech", hint: "Silero VAD skips silence, music and applause" },
  { key: "chunk", label: "Split", hint: "Cut at pauses, never mid-word" },
  { key: "asr", label: "Recognise", hint: "The speech model writes the words" },
  { key: "speakers", label: "Speakers", hint: "Diarization works out who spoke when" },
  { key: "segment", label: "Sentences", hint: "Stitch words into readable sentences" },
  { key: "outputs", label: "Files", hint: "Write txt, srt, vtt and json" },
];

export function stagesFor(job: Job): Stage[] {
  return STAGES.filter((s) => s.key !== "speakers" || job.settings.diarize);
}

/** Index of the job's current stage in stagesFor(job); -1 before starting. */
export function stageIndex(job: Job): number {
  const list = stagesFor(job);
  if (job.status === "done") return list.length;
  const key = job.progress?.stage === "cleanup" ? "segment" : job.progress?.stage;
  return list.findIndex((s) => s.key === key);
}

export function statusWord(job: Job): string {
  switch (job.status) {
    case "queued":
      return job.queue_position > 1 ? `Queued · #${job.queue_position}` : "Up next";
    case "running":
      return job.progress?.detail || "Working";
    case "done":
      if (job.summary?.status === "no_speech") return "No speech found";
      if (job.summary?.status === "no_text_returned") return "No text returned";
      if (job.summary?.status === "partial") return "Done, with warnings";
      return "Ready";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Cancelled";
  }
}
