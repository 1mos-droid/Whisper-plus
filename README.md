# whisper-plus

A free transcription pipeline with speaker labels and custom vocabulary. It runs on a plain CPU (no GPU, no Hugging Face account) and also in the cloud on Colab or Kaggle, so you don't need to install anything locally.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1mos-droid/Whisper-plus/blob/main/notebooks/whisper_plus.ipynb)

## What it does

| Stage | What it's for |
| --- | --- |
| 1. Normalise (ffmpeg → 16 kHz mono) | Any format works: mp3, m4a, WhatsApp .opus, video |
| 2. Voice activity detection (Silero) | Silence, music and applause are skipped, so the model can't invent text there. A second, lenient check lists any left-out stretch that may still hold speech (`skipped`), so a cut can't go unnoticed |
| 3. Chunking at pauses | Long recordings without memory errors, and no words cut in half |
| 4. Speech recognition | Parakeet (default), Whisper or Qwen3-ASR, biased towards your vocabulary |
| 5. Stitch + segment | Every recognised word lands on one timeline as readable sentences. Words with no timestamp are kept with an estimated time, marked `approx` |
| Diarization (runs in parallel) | Who spoke when. Built-in ONNX engine needs no account; pyannote optional |
| 6. Merge speakers | Each word goes to the speaker talking at that moment, or "Unknown" if nobody was |
| Vocabulary spelling | Your exact spelling and capitals: "Chemsa" → "CHEMSA" |
| 7. LLM cleanup (optional) | Punctuation and capitals only. It can never add, remove or change a word, and numbers and signs are protected ("1.5" never becomes "15") |
| 8. Outputs | `.txt`, `.srt`, `.vtt`, `.json` (the JSON keeps the model's raw text too) |

## Measured results

Two scores on 7 **synthetic** test clips (computer voices with noise, music, applause, echo, a phone-quality voice note and Ghanaian names; 2 CPU cores):

- **WER** (word error rate): lower is better.
- **Terms**: how many of the 13 glossary names spoken in the clips came out exactly right.

| Setup | WER | Terms right |
| --- | --- | --- |
| Parakeet (`parakeet-onnx`) | 10.2% | 0 / 13 |
| Parakeet + vocabulary file | **8.0%** | **5 / 13** |
| Whisper large-v3 inside this pipeline (`whisper-large-v3-onnx`) | 8.7% | 1 / 13 |

Read these with three caveats:

- **The Whisper row isn't stock Whisper.** It ran through this pipeline's silence removal and chunking. Unmodified Whisper still needs its own run.
- **The vocabulary list wasn't frozen.** It was written knowing which names were in the clips, so the gain is an upper bound. For a fair test, freeze the glossary before anyone reads the reference transcripts.
- **Even with the vocabulary, 8 of 13 names were wrong,** all in the echo, background-chatter and voice-note clips. Names in hard audio are the main open problem.

Synthetic voices are far easier than real lectures, so **none of this shows the tool beats Whisper on real Ghanaian audio**. Only your own benchmark (below) can show that.

**Reliability checks that pass:**
- A 10-minute two-speaker file: 0% error, no segment given the wrong speaker, about 1.9 GB peak RAM.
- 20 seconds of music and applause: no invented text.
- A silent file: marked "no speech" without calling the model.
- A corrupt file in a batch: reported clearly, and the other files still processed.
- Files with the same name (`talk.wav`, `talk.mp3`): separate outputs.
- Words with no timestamp: kept, with an estimated time.
- Cleanup: can't change numbers ("1.5" stays "1.5").

The full list is in `tests/test_reliability.py`.

## Use it (no install)

1. Click **Open in Colab** above.
2. Run the cells in order: install, settings, audio, transcribe, download.

The default model runs on CPU, so the GPU is optional. On Kaggle, use *File → Import notebook* with this repo's notebook URL.

## Use the app

whisper+ also comes as an app that runs on your own computer: drop in recordings (or record from the microphone), watch each one go through the pipeline, then check the transcript against the audio, name the speakers and export corrected files. It's built with Next.js and Go, and drives this Python pipeline.

```bash
pip install -e .                  # the pipeline, once
cd web && npm install && npm run dev
```

Then open http://127.0.0.1:3000. You need Node.js 20.9+, Go 1.24+ and ffmpeg. See [`web/README.md`](web/README.md) for production use, settings and how it works.

## Meetings: live notes

The app's **Meetings** page takes notes while people talk. Pick where the meeting is:

- **In the room:** your laptop's microphone listens to everyone.
- **Online call:** the browser records the tab your Google Meet, Zoom or Teams call is in (choose the tab and tick *Share tab audio*), plus your own microphone. Your words are marked *You*, everyone else's *Others*.

Text appears as people speak: a grey line that sharpens while someone talks, then final text about a second after they pause. You can mark a moment (M) or type your own notes (N) as you go. When you end the meeting you get a summary, decisions, action items with who and when, key points, open questions and topics, each linked to the moment it was said. A minute or two later the whole recording is transcribed again with speaker labels, and the notes are rewritten from that.

### See it

![A meeting from the start screen to the finished notes, played at twice the speed](docs/demo/meeting-demo.gif)

The clip above runs at twice the speed. [Watch it at normal speed (MP4, about 70 s)](docs/demo/meeting-demo.mp4).

| | |
| --- | --- |
| ![Start screen](docs/demo/01-start.png) **Start:** pick *In the room* or *Online call*, then press Start. | ![Recording, a grey line still being heard](docs/demo/02-live.png) **Live:** final text, and a grey line still being heard. |
| ![Transcript with a mark and a typed note](docs/demo/03-live-transcript.png) **During the meeting:** a marked moment (M) and a typed note (N) sit in the transcript. | ![Writing the notes](docs/demo/04-writing.png) **End:** the notes are written from the transcript. |
| ![Notes and transcript](docs/demo/05-notes.png) **Notes:** summary, action items, decisions, key points, open questions and topics. | ![Playing from a time](docs/demo/06-playing.png) **Jump:** a time on any note plays that moment. |
| ![Speaker labels after the full run](docs/demo/07-notes-final.png) **A minute later:** the full run adds speaker labels. | ![Dark theme](docs/demo/08-notes-dark.png) **Dark theme.** |
| ![Notes settings](docs/demo/09-settings.png) **System page:** choose who writes the notes. | ![On a phone](docs/demo/10-phone.png) **Phone width.** |

**What is real and what was staged.** Every picture and the video are the app itself, running in Chrome on GitHub's servers, recorded by [`.github/workflows/demo.yml`](.github/workflows/demo.yml) and [`web/demo/record.mjs`](web/demo/record.mjs). These parts are real: the pages, the browser's microphone capture and upload, the live transcription by Parakeet, the after-meeting run with speaker labels, and the times on every note. These parts were staged:

- The "microphone" is a sound file of six sentences read by computer voices (flite), so the voices sound robotic. Mistakes like "shadis" for "cedis" are left as the model heard them.
- The notes in these pictures were written by hand for the demo ([`web/demo/stand_in_notes.py`](web/demo/stand_in_notes.py)), not by a model, because the workflow has no Groq key. Only their times come from the real transcript. To record it with notes from `gpt-oss-120b`, add a `GROQ_API_KEY` repository secret and run the **demo** workflow from the Actions tab.
- *Online call* mode isn't shown: a test browser has no call to share.

The recording and the transcript stay on your computer. The notes are written by a model you choose on the **System** page:

| Choice | What it costs | What leaves your computer |
| --- | --- | --- |
| Groq, `openai/gpt-oss-120b` (default suggestion) | Free plan, with a key from [console.groq.com](https://console.groq.com/keys) | The transcript's text |
| Ollama on this computer, e.g. `qwen3:8b` | Free | Nothing |
| Any OpenAI-compatible server | Depends on the server | The transcript's text |

Long meetings are read in parts that fit Groq's free-plan limits and then merged, and rate limits are waited out. Measured on this project's 4-core test machine with Parakeet: final text 0.7 to 1.3 s after each sentence ends, and the live transcriber used about 8% of real time, so it keeps up easily. A desktop meeting app (not a browser tab) on Linux can't share its sound through the browser: join from the browser, or choose *In the room* with your speakers' "Monitor" device as the microphone.

## Models

| Name | Status | Notes |
| --- | --- | --- |
| `parakeet-onnx` (default) | **Tested** | Parakeet TDT 0.6B v2 (English), int8 ONNX. Light install, CPU, vocabulary boosting |
| `parakeet-v3-onnx` | Tested (install) | 25 European languages |
| `whisper-large-v3-onnx` | **Tested** | Whisper large-v3 on CPU, run inside this pipeline (not stock Whisper). Slow. Gives no word timings: use it to compare text, not timing |
| `whisper-turbo-onnx` | Untested | Faster Whisper on CPU |
| `parakeet`, `parakeet-v3` | Experimental | Same models via NeMo, for GPU. Heavy install |
| `qwen3-asr`, `qwen3-asr-0.6b` | Experimental | Needs a GPU; uses your vocabulary as context |
| `whisper-large-v3`, `whisper-turbo` | Experimental | faster-whisper, GPU or CPU |
| `nemo:<id>`, `qwen:<id>`, `whisper:<id>` | Experimental | Any compatible checkpoint, e.g. a future fine-tune |

"Experimental" means the code targets each library's current API but hasn't run in a real GPU session yet. Check each model's licence on its model card before using it commercially.

## Command line

```bash
pip install "whisper-plus @ git+https://github.com/1mos-droid/Whisper-plus"
whisperplus doctor                                   # check ffmpeg, packages, disk, models
whisperplus transcribe talk.mp3 --diarize --vocab vocab.txt
whisperplus transcribe recordings/ --diarize --num-speakers 2 --formats txt,srt --out run1
whisperplus benchmark --audio bench/audio --refs bench/refs \
    --models whisper-large-v3-onnx,parakeet-onnx --vocab vocab.txt
```

**Batches are safe by default:**
- Every input and setting is checked before any model loads.
- Each input gets its own output name.
- Existing outputs are never replaced without `--overwrite`.
- A bad file doesn't stop the others, and the exit code is non-zero if any file failed.

**Vocabulary file:** one name or term per line (see `vocab.example.txt`). With `parakeet-onnx` it decodes each chunk twice, normally and with your terms boosted, and takes only the vocabulary fixes from the boosted decode. That matters because boosting alone was seen both dropping unclear words and repeating common boosted words. Use `--vocab-boost` to tune the strength (default 3.0; 0 turns it off).

**Speaker labels:** `--diarize` uses the built-in ONNX engine (pyannote's segmentation model plus TitaNet voice embeddings, downloaded from GitHub, no account needed). If it finds the wrong number of speakers, pass `--num-speakers N` or adjust `--diarize-threshold`. For hard audio, `--diarize-engine pyannote` needs a free Hugging Face token (`HF_TOKEN`) and accepted terms on [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).

## Reviewing a transcript

```bash
whisperplus review outputs/lecture.json --audio lecture.mp3 --glossary course.txt
```

This opens a page in your browser, served from your own computer (`127.0.0.1` only). Nothing is uploaded.

- **Listen:** click any word to hear it with 1.5 seconds either side. To select a phrase, Shift-click its last word; on a touch screen, tap "Select more words" and then the last word. Space plays and pauses, and the yellow highlight follows the audio word by word.
- **Correct:** type the fix and press Enter. The original stays visible, struck through next to your correction, and every change is listed beside the transcript with an undo.
- **Glossary:** a correction goes into the glossary file only when you tick "Add to course glossary" for it.
- **Export:** "Export corrected transcript" writes `lecture.reviewed.json/.txt/.srt/.vtt`. Your original `lecture.json` is never changed.

Everything is saved as you go to `lecture.review.json`, next to the transcript:
- **Corrections:** each one with the original and edited text.
- **Review time:** active time for the whole clip, counted while the page is visible and you're listening or using it. It includes listening and the time before your first edit. Listening time and time-to-first-edit are also recorded separately.
- **Glossary additions:** the terms you chose to add.

**Skipped stretches:** if the speech detector left out a stretch of at least 1 second that may contain speech, the page shows it in place as "Not transcribed: 6.7 s that may contain speech". Click it to listen, then either type what was said or choose "Nothing said here". Both are logged. The page, the export and the closing message summarise the stretches as speech confirmed, no speech and not yet reviewed, plus the **total gap time containing confirmed speech**. That's the full length of each stretch where you found speech, not the amount of speech itself: a 6-second stretch may hold only 2 seconds of words. The `.txt` output shows the same marker, and the JSON lists each stretch under `skipped`. `--skip-check-threshold` sets how lenient the check is (default: half of `--vad-threshold`, so 0.25 at the default 0.5; 0 turns it off). The check never changes what the model hears.

**Audio processed, no text returned:** a chunk that *was* sent to the model but came back empty is logged in the JSON under `empty_chunks`, with its time range. It's separate from `skipped` (audio never sent to the model). If every chunk of a recording comes back empty, its status is `no_text_returned`: not `ok`, and not `no_speech`, which means the speech detector found nothing. It doesn't claim the chunk held speech, and for now it shows only in the JSON and a console line, not in the page or the `.txt`. In the pilot test, one such chunk accounted for 14 missed words. Its result was very sensitive to the exact chunk start and to the batch partner (see `tests/fixtures/README.md`).

Words you correct get estimated timings and no confidence score, because they're your words, not the model's. The JSON also stores each word's `confidence` and its `confidence_source` where the model provides one; `parakeet-onnx` does, the Whisper ONNX baseline doesn't. The page doesn't use these scores yet. Flagging doubtful words waits until the pilot shows it saves time.

## Proving it on your own audio

1. **Clips:** collect a few 2–5 minute clips: a lecture, a sermon, a WhatsApp voice note and a meeting. Include names, numbers, quiet voices and code-switching (Twi, Ewe) if you can. Get consent from the speakers.
2. **Glossary:** write the vocabulary file (course names, places, people, technical terms) **before** anyone reads the answer transcripts, then don't change it for this test.
3. **References:** type exactly what was said into `refs/<same name as the audio>.txt`. If names don't line up, use a manifest CSV with the columns `clip_id,audio,reference`.
4. **Run:** use `whisperplus benchmark` (or notebook section 7), with and without `--vocab`.
   - Each run writes to a new folder, and transcripts are scored from their JSON.
   - A clip a model fails on counts as 100% wrong.
   - Two audio files with the same clip name are an error, not a guess.
5. **Spelling (optional):** British and American spellings ("recognising" against "recognizing") count as errors in ordinary WER. To also see a spelling-adjusted score, pass `--spelling` with a list of equivalent spellings. `spelling.example.txt` is a starter list: review it, add your course's words, and freeze it with the glossary. Matching is whole-word only and applied the same way to both texts, so "were" against "are" still counts. Ordinary WER stays the headline and never changes; each results row records the list's fingerprint.
6. **Results:** every score goes into `results.csv`, including term accuracy and a blank `correction_minutes` column. Fill that in after reviewing each transcript: how long it took to make it usable is the number that matters most.

## Code map

```
whisperplus/
  audio.py      1  ffmpeg normalise (clear errors for corrupt files), load/save
  vad.py        2  Silero VAD -> speech regions (sample-accurate)
  chunking.py   3  pack regions into <=25 s chunks, cut at pauses
  asr.py        4  backends: ONNX Parakeet/Whisper, NeMo, Qwen3-ASR, faster-whisper; hotword merge
  segment.py    5  stitch chunk results (never drops a chunk), group words into segments
  diarize.py    -  ONNX or pyannote diarization + indexed speaker assignment (6)
  vocab.py         vocabulary file, exact spelling/case fixing
  cleanup.py    7  LLM cleanup limited to punctuation, case and vocabulary
  outputs.py    8  txt / srt / vtt / json, atomic writes, wrapped and escaped captions
  evaluate.py      WER scoring (missing clips count), results log
  downloads.py     model downloads: locked, retried, size-checked, atomic
  pipeline.py      wires the stages; optional stages can fail without losing the transcript
  review.py        correction log, review time, explicit glossary additions, export
  review_server.py local review server (127.0.0.1, standard library only)
  review_ui/       the review page (one HTML file, works offline)
  worker.py        long-lived JSON-lines worker the web app drives (progress, playback copy, waveform)
  live.py          live meeting transcriber: follows each meeting's audio file, writes final and partial text
  cli.py           whisperplus command: transcribe, eval, benchmark, review, doctor
web/             the app: Next.js front end, Go API and job engine (see web/README.md)
  app/             pages, and app/api/**/route.go (thin Go route handlers)
  internal/        Go: store (files + locks), engine (queue + worker), review (Python parity), api,
                   meet (live meetings), llm (meeting notes: Groq, Ollama, OpenAI-compatible)
  components/      the studio, the transcript desk (waveform, editor, side panel), shared UI
tests/          pytest -q   (real models: WHISPERPLUS_RUN_MODELS=1 pytest -q tests/test_models.py)
.github/        CI: fast tests and the web app (Go tests, typecheck, lint, build) on every push and PR;
                real-model tests weekly, on tags, or on demand
```

## Known limits

- **Memory:** whole recordings are loaded into memory, about 230 MB per hour of audio on top of the models. Very long (3-hour or more) recordings with diarization are untested.
- **Speed with vocabulary:** using a vocabulary roughly doubles recognition time on CPU, because each chunk is decoded twice.
- **Approximate timings:** when a backend gives no word timings for a chunk, its text is kept but its subtitle times are spread evenly, marked `approx` in the JSON.
- **No content checks on downloads:** models download from GitHub and are size-checked, but there are no published checksums to verify them against.

## Roadmap

- [ ] Build the personal benchmark on real, consented Ghanaian audio and record the Whisper baseline
- [ ] Test the GPU backends in a real Colab session
- [ ] Windowed processing for 3-hour+ recordings
- [ ] Fine-tune the best model on Ghanaian-English audio
- [x] An app: upload, progress, review against the audio, speaker names, corrected exports (`web/`)
- [x] Live transcription: meeting notes from a microphone or an online call (`web/`, Meetings)
- [ ] Measure live accuracy against the full pass on real meetings
