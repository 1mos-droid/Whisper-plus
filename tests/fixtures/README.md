# Test fixtures

Synthetic audio (two flite voices) cut from the pilot cloud test lecture,
`lecture_full.mp3`, made with ffmpeg's flite filter. No real person is recorded.

| File | What it is |
| --- | --- |
| `empty_chunk_bare.flac` | Samples 3,060,096–3,132,544 at 16 kHz (191.256–195.784 s): bit-exact, the chunk the VAD-0.50 run sent to Parakeet. Parakeet returned no text for it. |
| `empty_chunk_leadin.flac` | The same audio with exactly 1 s more before it. Parakeet transcribes the clause. |

The empty result is on a knife edge. On the reference machine (x86-64 CPU,
sherpa-onnx 2.0.3, Parakeet TDT 0.6B v2 int8), moving the chunk start gave:

| Start shifted by | Parakeet output |
| --- | --- |
| 0 ms | (nothing) |
| +2 ms | "Consistent between groups." |
| +4 ms | (nothing) |
| +8 ms | "throttle calculation down clearly and make the order consistent between groups" |
| -4 ms | "Disrupt the calculation down clearly and make the order consistent between groups." |

It also depends on the batch partner. sherpa-onnx pads every clip in a batch to
the longest one, and the same bare audio gave:

| Bare chunk decoded… | Parakeet output |
| --- | --- |
| alone | (nothing) |
| with the previous pilot chunk (14.9 s) | (nothing) |
| with the next pilot chunk (20.8 s) | (nothing) |
| with `empty_chunk_leadin.flac` (5.5 s) | the full clause |

So this shows a chunk starting right at speech onset can come back empty or
truncated, and that the result can depend on unrelated audio in the same batch. It does not show the clause is unrecognisable. Another CPU or
onnxruntime build may not reproduce the empty result exactly; the test asserts
only that the lead-in version recovers the clause.

Reference for the clause: "the fix is to write the calculation down clearly
and make the order consistent between groups."

Used by `tests/test_models.py::test_empty_chunk_pair_reproduces`.
