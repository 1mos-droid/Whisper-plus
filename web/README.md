# whisper+ web app

The whisper-plus pipeline as a desktop-quality web app: drop recordings in, watch them move through the pipeline, then review each transcript against its audio and export the corrected files. Built with Next.js (React front end) and Go (every API route), driving the Python pipeline in the repository root.

It runs on your own computer. Nothing is uploaded anywhere else, and by default it only listens on `127.0.0.1`.

## Run it

You need Python 3.10+ with ffmpeg (for the pipeline), Node.js 20.9+ and Go 1.24+ (Next.js compiles the Go route handlers with it).

```bash
# once, in the repository root: the pipeline
pip install -e .

# then the app
cd web
npm install
npm run dev          # http://127.0.0.1:3000
```

For everyday use, build once and run the production server (one process, faster pages; Go isn't needed after the build):

```bash
npm run build
npm start            # http://127.0.0.1:3000
```

The first transcription downloads the default model (about 700 MB with speaker labelling) into `~/.cache/whisperplus`. The **System** page shows what's installed and downloaded.

### Settings

| Variable | Default | What it does |
| --- | --- | --- |
| `WHISPERPLUS_DATA` | `web/.data` | Where recordings, transcripts, corrections and glossaries are kept |
| `WHISPERPLUS_PYTHON` | `python3` | The Python that has whisperplus installed (e.g. a virtualenv's `bin/python`) |
| `WHISPERPLUS_ROOT` | found automatically | The repository root, if the app can't find `whisperplus/` above `web/` |
| `WHISPERPLUS_MAX_UPLOAD_MB` | `4096` | Largest upload accepted |

The app has no login. To use it from another device on your network, run `npx next start -H 0.0.0.0` only on a network you trust.

## What's in it

- **Studio.** Drop one or many files (audio or video), or record straight from the microphone. Pick a model, language, speaker labelling and glossary once; the choice is remembered. Each recording shows its stage live (prepare, find speech, split, recognise, speakers, sentences, files) with a chunk counter and time remaining.
- **Transcript desk.** A waveform coloured by speaker, with stretches the model never heard hatched and corrections ticked. Click a word to hear it with 1.5 s either side, Shift-click to select a phrase, type the fix. The original stays visible, struck through; every change is listed and can be undone. Karaoke highlight follows the audio, find (Ctrl F), doubtful-word view (C), playback speed, keyboard control throughout (press ? for the list).
- **Speakers.** Rename "Speaker 1" to a person once and the name is used everywhere, exports included. Talk time per speaker and a strip of who spoke when.
- **Insights.** Speaking pace, speed against real time, where the processing time went, confidence, warnings from the pipeline, and how long the review itself has taken.
- **Exports.** The model's original `.txt/.srt/.vtt/.json`, or corrected versions with your fixes and speaker names. The original transcript is never changed.
- **Glossaries.** Lists of names and terms to boost during recognition and spell exactly; grow them from the transcript desk as you correct.
- **Check next (N).** Walks you through every doubtful word and skipped stretch in time order. Each one plays with its context; type the fix, press "Looks right" to keep it as heard, or skip. Words you confirm get a green underline and stay confirmed on this device, and the button counts what is left.
- **Library and System.** Search everything transcribed, by title and by what was said: the library search also finds the moment in every recording where your words were spoken, your own fixes included, under the speaker's name. Click a result to open the transcript at that moment with the words highlighted. Health checks, installed models and engine state.

## How it works

```
browser ──HTTP/SSE──▶ Next.js ──▶ app/api/**/route.go ──▶ internal/api
                                                            │
                         internal/store (files + locks) ◀───┤
                                                            ▼
                         internal/engine (one runner) ──stdin/stdout JSON──▶ python -m whisperplus.worker
```

- **The filesystem is the database.** Each recording is a folder under `WHISPERPLUS_DATA/jobs/<id>/` with `job.json`, the source file, outputs and a playback copy. Writes are atomic and guarded by file locks, so requests served by different processes (in `next dev` each Go route is its own process) always agree.
- **One runner, elected by a lock.** Whichever process first takes `runner.lock` processes the queue, one recording at a time. A restart re-queues anything that was running.
- **A long-lived Python worker** keeps models loaded between recordings and reports progress as JSON lines. It is killed with its process group if the server dies, and exits after 15 idle minutes.
- **Review in Go, with Python parity.** Corrections, undo, speaker names and review time are handled in Go (`internal/review`), writing the same `<name>.review.json` as `whisperplus review`. A test runs the same edits through both and compares the results, so the two never drift. Exports go through the Python code that already writes every format.
- **Live updates** come over Server-Sent Events, so every open tab stays in step.

## Develop

```bash
npm run typecheck && npm run lint
npm test             # Go: store, engine, API and review (with the Python parity check)
```

`go vet ./internal/...` (not `./...`: route folders like `[id]` aren't valid Go import paths; Next.js compiles them itself).
