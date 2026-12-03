# whisper-plus

A free transcription pipeline with speaker labels and custom vocabulary. It runs on a plain CPU (no GPU, no Hugging Face account) and also in the cloud on Colab or Kaggle, so you don't need to install anything locally.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1mos-droid/Whisper-plus/blob/main/notebooks/whisper_plus.ipynb)

## What it does

| Stage | What it's for |
| --- | --- |
| 1. Normalise (ffmpeg → 16 kHz mono) | Any format works: mp3, m4a, WhatsApp .opus, video |
| 2. Voice activity detection (Silero) | Silence, music and applause are skipped, so the model can't invent text there |
| 3. Chunking at pauses | Long recordings without memory errors, and no words cut in half |
| 4. Speech recognition | Parakeet (default), Whisper or Qwen3-ASR, biased towards your vocabulary |
| 5. Stitch + segment | Every chunk lands on one timeline as readable sentences; chunks without word timings are kept, marked approximate |
| Diarization (runs in parallel) | Who spoke when. Built-in ONNX engine needs no account; pyannote optional |
| 6. Merge speakers | Each word goes to the speaker talking at that moment, or "Unknown" if nobody was |
| Vocabulary spelling | Your exact spelling and capitals: "Chemsa" → "CHEMSA" |
| 7. LLM cleanup (optional) | Punctuation and capitals only. It can never add, remove or change a word |
| 8. Outputs | `.txt`, `.srt`, `.vtt`, `.json` (the JSON keeps the model's raw text too) |

## Measured results

All numbers are word error rates (lower is better) on 7 **synthetic** test clips: computer voices, with added noise, music, applause, echo, a phone-quality voice note and Ghanaian names. Runs used 2 CPU cores.

| Setup | All 7 clips | Names clip |
| --- | --- | --- |
| Stock Whisper large-v3 (`whisper-large-v3-onnx`) | 9.8% | 16.7% |
| Parakeet (`parakeet-onnx`) | 10.2% | 21.4% |
| Parakeet + vocabulary file | **8.0%** | **9.5%** |

- **What made the difference:** the vocabulary file. With it, "Kakrobiti", "QAC" and "Molulo" became Kokrobitey, Kumesi and Mawulolo. It made no other clip worse.
- **Caveat:** that vocabulary list was written knowing which names were in the clips. In real use it helps only with names you include.
- **Where Whisper did better:** the echo and music clips, by small margins.
- **Where Whisper did worse:** it invented a sentence in background chatter that nobody said.
- **Speed:** Whisper large-v3 took about 9× longer on CPU.

Synthetic voices are far easier than real lectures, so **these numbers don't show it beats Whisper on real Ghanaian audio**. Only your own benchmark (below) can show that.

**Reliability checks that pass:**
- A 10-minute two-speaker file: 0% error, no segment given the wrong speaker, about 1.9 GB peak RAM.
- 20 seconds of music and applause: no invented text.
- A silent file: marked "no speech" without calling the model.
- A corrupt file in a batch: reported clearly, and the other files still processed.
- Files with the same name (`talk.wav`, `talk.mp3`): separate outputs.

The full list is in `tests/test_reliability.py`.

## Use it (no install)

1. Click **Open in Colab** above.
2. Run the cells in order: install, settings, audio, transcribe, download.

The default model runs on CPU, so the GPU is optional. On Kaggle, use *File → Import notebook* with this repo's notebook URL.

## Models

| Name | Status | Notes |
| --- | --- | --- |
| `parakeet-onnx` (default) | **Tested** | Parakeet TDT 0.6B v2 (English), int8 ONNX. Light install, CPU, vocabulary boosting |
| `parakeet-v3-onnx` | Tested (install) | 25 European languages |
| `whisper-large-v3-onnx` | **Tested** | Stock Whisper large-v3 on CPU: the baseline to compare against. Slow |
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

## Proving it on your own audio

1. Collect a few 2–5 minute clips: a lecture, a sermon, a WhatsApp voice note and a meeting. Include names, quiet voices and code-switching (Twi, Ewe) if you can. Get consent from the speakers.
2. Type exactly what was said into `refs/<same name>.txt`.
3. Run `whisperplus benchmark` (or notebook section 7) with `whisper-large-v3-onnx` and `parakeet-onnx`, with and without `--vocab`.
   - Each run writes to a new folder, so old transcripts can't be scored by mistake.
   - A clip a model fails on counts as 100% wrong.
   - Every score is appended to `results.csv`.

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
  cli.py           whisperplus command: transcribe, eval, benchmark, doctor
tests/          pytest -q   (real models: WHISPERPLUS_RUN_MODELS=1 pytest -q tests/test_models.py)
```

## Known limits

- **Memory:** whole recordings are loaded into memory, about 230 MB per hour of audio on top of the models. Very long (3-hour or more) recordings with diarization are untested.
- **Speed with vocabulary:** using a vocabulary roughly doubles recognition time on CPU, because each chunk is decoded twice.
- **Approximate timings:** when a backend gives no word timings for a chunk, its text is kept but its subtitle times are spread evenly, marked `approx` in the JSON.
- **No content checks on downloads:** models download from GitHub and are size-checked, but there are no published checksums to verify them against.

## Roadmap

- [ ] Build the personal benchmark on real, consented Ghanaian audio and record the Whisper baseline
- [ ] Test the GPU backends in a real Colab session; add a CI workflow that runs the tests on every push
- [ ] Windowed processing for 3-hour+ recordings
- [ ] Fine-tune the best model on Ghanaian-English audio
- [ ] Live transcription and a simple UI, only after the above
