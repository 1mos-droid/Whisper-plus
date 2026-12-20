# Changelog

All notable changes to whisper-plus. Versions follow [semantic versioning](https://semver.org/); before 1.0, minor versions may change behaviour.

## [Unreleased]

Transcription text is unchanged from v0.2.1, which stays the baseline for the pilot, except where the model returned nothing for a stretch of speech (see Fixed): that stretch is now read again on its own. This adds the foundations for the review screen, and scoring fixes.

### Fixed
- **Sentences skipped inside a long chunk.** Parakeet sometimes returns no words for a short sentence in the middle of a 30-second chunk, such as a different voice between two others, though the same audio on its own reads fine. The pipeline now finds speech regions with no words and reads each one again on its own; the recovered words get speaker labels like the rest. Found in the meeting demo, where a full run dropped one of six sentences.
- **Speech detection on PyTorch 2.16.** PyTorch removed `torch.jit.load`, which Silero VAD's TorchScript model needs, so a fresh install failed at the speech detection stage. Silero now runs through its ONNX model with `onnxruntime` (a new dependency), with the same results; the TorchScript model is still used if `onnxruntime` is missing.

### Added
- **Meetings: live notes** (`/meet` in the app). Two modes: *in the room* (microphone) and *online call* (the call's browser tab, plus your microphone as a second channel so your words are marked *You*). Text appears while people speak, as a partial line that becomes final text about a second after the speaker pauses. Mark moments, type notes, pause. Ending the meeting writes notes: summary, decisions, action items with owner and due date, key points, open questions and topics, each linked to its moment in the recording. A full pipeline run with speaker labels follows, and the notes are rewritten from it. Copy or download the notes and transcript (Markdown, text) and the recording (WAV).
  - `python -m whisperplus.live`: the live transcriber, a long-lived process that follows each meeting's audio file. Streaming Silero VAD, adaptive partial decodes, final decodes with glossary boosting, speaker attribution by channel loudness for calls, and resume-after-crash without lost or repeated sentences. Tests with a fake model in `tests/test_live.py`; a real-time test with Parakeet in `tests/test_live_models.py` (WER 12% on synthetic voices, final text 0.7 to 1.3 s after each sentence).
  - Notes are written by Groq (free plan, `openai/gpt-oss-120b` by default), Ollama on your computer, or any OpenAI-compatible server, chosen on the System page. Long meetings are read in parts and merged; rate limits are waited out; a request too large is split smaller.
  - Audio upload with byte offsets: retries are never stored twice, gaps are refused, and the page keeps audio through an outage.
- **The whisper+ app** (`web/`, Next.js with Go API routes). Runs locally, on 127.0.0.1 by default.
  - **Studio:** drop many files or record from the microphone; model, language, speaker labelling and glossary are set once and remembered. A queue processes one recording at a time and survives restarts; each recording shows its pipeline stage live, with chunk progress and time remaining, and can be stopped, retried or re-run with other settings.
  - **Transcript desk:** a speaker-coloured waveform marking never-heard stretches and corrections; click-to-hear, phrase selection and typed corrections with undo, saved in the same `<name>.review.json` as `whisperplus review`; word-by-word highlight, find, playback speed, a doubtful-words view using the per-word confidence, and full keyboard control.
  - **Speaker names:** rename a diarizer label once and the name is used in the page and in corrected exports (also in `ReviewSession.rename_speaker`, stored as `speaker_names` in the log). Talk time and a who-spoke-when strip.
  - **Insights:** speaking pace, speed against real time, time per pipeline stage, confidence, pipeline warnings and review time.
  - **Glossaries, Library and System** pages: edit term lists, search past transcripts, check installed dependencies and downloaded models.
  - **Search what was said:** the library search also looks inside every finished transcript (`GET /api/search?q=`), with corrections and speaker names applied. Each hit shows who said it and when, and opens the transcript at that moment with the words highlighted.
  - **Check next (N):** steps through doubtful words and undecided skipped stretches in time order, playing each one. Fix it, mark it "Looks right" (kept on this device), or skip.
  - **Engine:** a long-lived Python worker (`python -m whisperplus.worker`) keeps models loaded between recordings and reports progress as JSON lines; it also makes a seekable playback copy and the waveform envelope. Review operations are implemented in Go and tested against the Python `ReviewSession` for identical results.
- **Progress reporting** in `Transcriber.transcribe(path, progress=...)`: stage, fraction and detail. Recognition reports every few chunks; groups are whole multiples of the backend's batch size, so no chunk changes batch partner and the text is the same as without a reporter.
- **Review page** (`whisperplus review transcript.json --audio rec.mp3 --glossary course.txt`), served on 127.0.0.1 only. Click a word to hear it in context, shift-click a phrase, type the fix. Corrections show next to the struck-out original and can be undone. "Export corrected transcript" writes `<name>.reviewed.*`; the original JSON is never changed.
- **Correction log** (`<name>.review.json`), saved as you go:
  - every correction, with the original and edited text;
  - active review time for the whole clip, including listening and the time before the first edit, plus listening time and time-to-first-edit on their own;
  - glossary additions, which only happen when you tick the box.
- **Per-word confidence with its source**, or null. Verified that sherpa-onnx returns token log-probabilities for Parakeet (`parakeet-onnx:min_token_prob`, the lowest token probability in each word); the Whisper ONNX path returns none. Approximate timestamps stay null rather than "low", and glossary corrections never inherit the replaced word's score. Not shown in the review page yet.
- **Skipped-audio markers.** A second, lenient speech-detection pass (by default at half the main threshold: 0.25 at 0.5) looks only at audio left out of the model's input. Any stretch of at least 1 second in which it hears possible speech is listed in the JSON (`skipped`), shown inline in the `.txt`, and shown in the review page as a marker you can click to listen. There you type the missing words, or mark "Nothing said here". The model's input is unchanged, and the default threshold (0.5) is kept. In a pilot test run, the default dropped about 6.7 s of real speech at 1:34; this makes such a drop visible.
- **Skipped-stretch summary** in the review page, the export (`review.skipped_audio`) and the closing message: counts of speech confirmed, no speech and not yet reviewed, and the total gap time containing confirmed speech. That total is the whole length of those stretches, not the length of the speech in them.
- **Empty model responses are logged** (`empty_chunks` in the JSON, plus a console line): chunks sent to the model that came back with no text, labelled "audio processed, no text returned". Kept apart from skipped audio; no page or `.txt` warning and no retry yet. In the pilot test, one such chunk (3:11.26–3:15.78) held 14 of the 60 missed words.
- **Optional spelling-adjusted score** (`--spelling FILE` on `eval` and `benchmark`). It's a second WER, next to the ordinary one, after mapping equivalent spellings ("recognising" and "recognizing"). Whole words only, applied the same way to reference and transcript; transcripts are never rewritten. Ordinary WER is unchanged. Results rows record a 12-character fingerprint of the list, and a word listed on two lines is an error. `spelling.example.txt` is a starter list of British/American pairs to review and freeze.
- **A `no_text_returned` status** for a recording where audio was sent to the model and every chunk came back empty. Before, it was reported as `ok`, indistinguishable from success. It counts as transcribed, not failed, and there's no retry. The batch summary names it, the `.txt` says "[no text returned by the model]" (the scorer ignores that line), and the review page says the model returned no text instead of "No speech was found". `no_speech` still means the speech detector found nothing, so the model wasn't called.
- **A reproducible fixture pair** for that chunk (`tests/fixtures/`): the bit-exact 4.5 s chunk, and the same audio with 1 s of lead-in. Recorded alongside: the empty result flips with 2–8 ms shifts of the chunk start, and with the batch partner (sherpa-onnx pads each batch to its longest clip).
- **CI:** the fast regression suite runs on every push and pull request (Python 3.10 and 3.12), and so do the web app's Go tests, typecheck, lint and production build. Real-model tests run separately: weekly, on release tags, or on demand.
- **Wrongly added terms.** `eval` and `benchmark` count glossary terms that appear in the transcript but weren't spoken, including terms never said in the clip at all. This catches the vocabulary pushing names into stretches where they don't belong. Shown as "wrongly added" next to "terms right", and saved as `term_false` in the results log.
- **Term scoring is by position.** The transcript is aligned to the reference word by word, and a term only counts as right where it lines up with the same term. A name dropped in one place and inserted in another now scores one miss and one wrong insertion, instead of cancelling out.

### Fixed
- **Whisper ONNX no longer invents word timings.** Its decoder gives no token timestamps, and the old code filled them in from neighbouring words: in the pilot test, "money" was stamped at 1.54 s instead of 6.90 s and marked exact. Now a chunk without real timestamps becomes one segment marked approximate.
- **The scorer keeps signs, percentages and decimals.** "-5" and "5", "20%" and "20", and "1.5" and "15" used to score as identical, and a correct "1.5" for "one point five" scored as wrong. They are now read as "minus five", "twenty percent" and "one point five".
- **Phrase selection works on touch screens.** A "Select more words" button makes the next tapped word the end of the phrase (Shift-click still works). On phones, the selection now stays visible above the edit panel.
- **Reviewed transcripts score correctly after filling a gap in an empty recording.** A recording with status `no_speech` or `no_text_returned` whose skipped gap you fill in review now exports with status `ok`. The scorer always reads the JSON's text rather than trusting the status, so the reviewed JSON and TXT score the same.
- **Repeated terms are counted correctly.** "Legon Legon" now counts as two occurrences; before, a term spoken several times in a row was undercounted.
- **Results logs never mix column layouts.** A run with new columns starts `results.v3.csv` and so on, instead of appending to an older file.

## [0.2.1] - 2026-12-04

A correctness pass from the review of v0.2.0, plus a name-accuracy score. **Use this version for benchmarking**: earlier versions could score the wrong transcript.

### Fixed
- **No more lost words with partial timestamps.** Each chunk is rebuilt from the model's full text. A word with no timestamp is kept with an estimated time and marked `approx` ("Never share your password" no longer loses "Never").
- **Cleanup can't change numbers.** A token with a digit must come back unchanged apart from surrounding punctuation ("1.5" → "15", "-5" → "5", "20%" → "2%" are rejected). Hyphen and apostrophe changes are rejected too.
- **Vocabulary swaps in cleanup are separate and limited.** Only a word that already resembles a term may become it ("kakrobiti" → "Kokrobitey", never "the" → "CHEMSA"). Swaps are listed in `vocab_swaps` in the JSON.
- **Scoring pairs clips explicitly.** Transcripts are scored from their JSON and matched to references by clip ID, or by a manifest CSV (`clip_id,audio,reference`). Two possible matches (`lecture_wav`, `lecture_mp3`) is now an error instead of a silent pick.
- **"[no speech detected]" no longer counts as three hallucinated words.**
- **Broken model caches are detected.** Each model's required files are checked, with sizes recorded at download time. An encoder-only folder or a marker with no files no longer counts as ready.

### Added
- **Term accuracy** (`--terms` on `eval` and `benchmark`; defaults to the `--vocab` file). It shows how many glossary terms spoken in each clip came out right, shown next to WER and saved to `results.csv`.
- A `correction_minutes` column in `results.csv`, to fill in by hand after reviewing each transcript.
- `benchmark --manifest` and `eval --manifest` for explicit clip pairing.

### Changed
- Whisper ONNX results are labelled "inside this pipeline". They use this tool's silence removal and chunking, so they aren't stock Whisper.
- Results logs written by older versions are left untouched; a new `.v2.csv` file is started beside them.

### Measured (7 synthetic clips, 2 CPU cores)

| Setup | WER | Terms right |
| --- | --- | --- |
| `parakeet-onnx` | 10.2% | 0 / 13 |
| `parakeet-onnx` + vocabulary | 8.0% | 5 / 13 |
| `whisper-large-v3-onnx` (inside this pipeline) | 8.7% | 1 / 13 |

The voices are synthetic and the vocabulary wasn't frozen beforehand, so these numbers don't show anything about real Ghanaian audio.

## [0.2.0] - 2026-12-03

A reliability release from the first review (of v0.1.0), plus vocabulary boosting and a runnable Whisper baseline.

### Fixed
- Stitching never drops a whole chunk. A backend returning the wrong number of results is an error.
- Two recordings with the same name (`talk.wav`, `talk.mp3`) get separate outputs. Each file is processed in a private temp folder, writes are atomic, and existing outputs need `--overwrite`.
- Cleanup may only change punctuation, capitals and vocabulary terms (an inserted "not" is rejected). The model's raw text is kept.
- The benchmark counts a missing transcript as 100% wrong, handles silence-only references, and writes each run to a fresh folder.
- One corrupt file no longer stops a batch. A summary is printed, and the exit code is non-zero if anything failed.
- Inputs, formats and settings are checked before any model loads. A zero chunk length no longer loops forever.
- Silent files skip the model (status `no_speech`). A failed diarization or cleanup keeps the transcript (status `partial`).
- Words far from any speaker turn are labelled "Unknown" instead of guessed, and speaker lookup is indexed for long files.
- Subtitles: untimed text is split evenly, cues wrap to two lines, WebVTT is escaped, and times always move forward.
- Model downloads are locked, retried, size-checked and atomic.
- Qwen3-ASR uses float16 on GPUs without bfloat16 support, such as Colab's T4.

### Added
- **Vocabulary boosting** for `parakeet-onnx` (`--vocab`, `--vocab-boost`). Each chunk is decoded twice and only the vocabulary fixes are merged in, because boosting alone dropped and repeated words in tests.
- Exact vocabulary spelling and capitals restored after decoding ("Chemsa" → "CHEMSA").
- A `whisper-large-v3-onnx` baseline that runs on CPU.
- Diarization runs in parallel with recognition.
- A `whisperplus doctor` command.
- The notebook builds checked argument lists, writes to a new folder per run, and prompts for tokens without showing them.

## [0.1.0] - 2026-12-03

First release.

- The pipeline: ffmpeg normalisation → Silero VAD → chunking at pauses → speech recognition → segments → diarization → optional LLM cleanup → `.txt`, `.srt`, `.vtt`, `.json`.
- Backends: `parakeet-onnx` (default, CPU, tested), plus NeMo Parakeet, Qwen3-ASR and faster-whisper (experimental, for GPU).
- Token-free ONNX diarization (pyannote segmentation + TitaNet), with pyannote.audio as an option.
- `whisperplus transcribe`, `eval` and `benchmark` commands.
- A one-click Colab notebook.

[Unreleased]: https://github.com/1mos-droid/Whisper-plus/compare/v0.2.1...main
[0.2.1]: https://github.com/1mos-droid/Whisper-plus/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/1mos-droid/Whisper-plus/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/1mos-droid/Whisper-plus/releases/tag/v0.1.0
