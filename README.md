# whisper-plus

A free transcription pipeline that wraps the best open-weight speech models in the stages stock Whisper is missing. It runs entirely in the cloud on a free Colab or Kaggle GPU, so you don't need to install anything locally.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1mos-droid/Whisper-plus/blob/main/notebooks/whisper_plus.ipynb)

## Why it can beat Whisper

On the Hugging Face Open ASR Leaderboard (Oct 2026), Whisper large-v3 averages about 7.2% word error rate. Qwen3-ASR-1.7B scores about 5.4% and Parakeet TDT 0.6B about 6%. The model is only one part of the gain, though. The stages around it matter just as much:

| Stage | What it fixes |
| --- | --- |
| 1. Normalise (ffmpeg → 16 kHz mono) | Any format works: mp3, m4a, WhatsApp .opus, video |
| 2. Voice activity detection (Silero) | No invented text during silence, music or applause |
| 3. Chunking at pauses | Long recordings without memory errors, and no words cut in half |
| 4. ASR (choose the model) | Better base accuracy than Whisper |
| 5. Stitch + segment | Word timestamps on one timeline, grouped into readable sentences |
| Diarization (pyannote) | Labels who spoke when |
| 6. Merge speakers | Each word assigned to the speaker who was talking at that moment |
| 7. LLM cleanup (optional) | Punctuation and the spelling of your names and terms, with guards against rewriting |
| 8. Outputs | `.txt`, `.srt`, `.vtt`, `.json` |

## Use it (no install)

1. Click **Open in Colab** above.
2. Set *Runtime → Change runtime type → T4 GPU*.
3. Run the cells in order: pick a model, upload audio, and download the transcripts.

On Kaggle, use *File → Import notebook*, paste this repo's notebook URL, and turn on the GPU.

## Models

| Name | Model | Notes |
| --- | --- | --- |
| `parakeet` (default) | nvidia/parakeet-tdt-0.6b-v2 | English, fast, word timestamps |
| `parakeet-v3` | nvidia/parakeet-tdt-0.6b-v3 | 25 European languages |
| `qwen3-asr` | Qwen/Qwen3-ASR-1.7B | Most accurate option here; needs a GPU |
| `qwen3-asr-0.6b` | Qwen/Qwen3-ASR-0.6B | Lighter Qwen |
| `whisper-large-v3` | Whisper via faster-whisper | **The baseline to beat** |
| `whisper-turbo` | large-v3-turbo | Faster Whisper |
| `nemo:<id>`, `qwen:<id>`, `whisper:<id>` | any compatible checkpoint | e.g. your own fine-tune later |

Check each model's licence on its model card before using it commercially.

## Command line

```bash
whisperplus transcribe talk.mp3 --model qwen3-asr --diarize --num-speakers 2 --formats txt,srt
whisperplus transcribe recordings/ --model parakeet --vocab vocab.txt --cleanup
whisperplus eval --refs bench/refs --hyps outputs
whisperplus benchmark --audio bench/audio --refs bench/refs --models whisper-large-v3,parakeet,qwen3-asr
```

`--diarize` needs a free Hugging Face token in `HF_TOKEN`, and you must accept the terms on [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).

## Proving it on your own audio

Leaderboard scores come mostly from American and British English. The only number that counts for this project is WER on **your** recordings.

1. Collect about 4 clips of around 5 minutes each: a lecture, a sermon, a voice note and a noisy meeting.
2. Type exactly what was said into `refs/<same name>.txt`.
3. Run notebook section 8 (or `whisperplus benchmark`). Every run is appended to `results.csv`.
4. Keep a model or setting only if it lowers WER. For example, test `--cleanup` both on and off.

## Code map

```
whisperplus/
  audio.py      1  ffmpeg normalise, load/save
  vad.py        2  Silero VAD -> speech regions
  chunking.py   3  pack regions into <=25 s chunks, cut at pauses
  asr.py        4  backends: NeMo (Parakeet), Qwen3-ASR, faster-whisper
  segment.py    5  stitch chunk times, group words into segments
  diarize.py    -  pyannote + speaker assignment (6)
  cleanup.py    7  LLM cleanup with safety guards
  outputs.py    8  txt / srt / vtt / json writers
  evaluate.py      WER scoring and the results log
  pipeline.py      wires the stages together
  cli.py           whisperplus command
tests/          logic tests (no models needed): pytest -q
```

To add a model, write a class with `transcribe(chunks) -> list[ChunkResult]` in `asr.py` and register it in `ALIASES`.

## Roadmap

- [ ] Build the personal benchmark and record the Whisper baseline
- [ ] Add NVIDIA Nemotron 3.5 Transcribe and Cohere Transcribe backends once their loading APIs are confirmed
- [ ] Fine-tune the best model on Ghanaian-English audio
- [ ] Live microphone transcription with a streaming model
- [ ] Simple web or Qt front end
