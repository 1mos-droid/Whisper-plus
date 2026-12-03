"""Regression tests for the reliability review of commit b1195a9.

Each test reproduces a failure the review found (no models needed).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from whisperplus.chunking import plan_chunks
from whisperplus.cleanup import accept, clean_segments
from whisperplus.cli import UsageError, check_overwrite, expand_inputs, output_names, parse_formats
from whisperplus.diarize import UNKNOWN, TurnIndex, assign_speakers
from whisperplus.evaluate import score, score_dirs
from whisperplus.outputs import cues, to_srt, to_vtt, write_all
from whisperplus.pipeline import Config
from whisperplus.segment import build_segments, stitch
from whisperplus.types import Chunk, ChunkResult, Segment, SpeakerTurn, Transcript, Word


# --- P0: whole chunks must never vanish ---------------------------------

def test_mixed_timed_and_untimed_chunks_keep_all_text():
    chunks = [Chunk(0, 5), Chunk(10, 15)]
    results = [ChunkResult("hello there", [Word(0.1, 0.4, "hello"), Word(0.5, 0.9, "there")]),
               ChunkResult("second chunk has no word times")]
    words, coarse = stitch(chunks, results)
    segs = build_segments(words, coarse)
    text = " ".join(s.text for s in segs)
    assert "hello there" in text and "second chunk has no word times" in text
    assert coarse[0].approx and coarse[0].start == 10 and coarse[0].end == 15


def test_wrong_number_of_results_is_an_error_not_silent_loss():
    with pytest.raises(ValueError, match="2 chunks"):
        stitch([Chunk(0, 5), Chunk(10, 15)], [ChunkResult("only one")])


def test_partial_word_timings_fall_back_to_whole_chunk_text():
    # aligner returned 1 timed word for a 6-word chunk: keep the full text
    r = ChunkResult("one two three four five six", [Word(0, 0.2, "one")])
    words, coarse = stitch([Chunk(0, 5)], [r])
    assert not words and coarse[0].text == "one two three four five six"


def test_word_times_are_clamped_inside_their_chunk():
    r = ChunkResult("a b", [Word(-1, 0.5, "a"), Word(4, 99, "b")])
    words, _ = stitch([Chunk(10, 15)], [r])
    assert words[0].start == 10 and words[-1].end == 15


# --- P0: recordings must not overwrite each other ------------------------

def test_same_stem_inputs_get_unique_output_names(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    files = [tmp_path / "talk.wav", tmp_path / "talk.mp3", tmp_path / "a" / "x.wav",
             tmp_path / "b" / "x.wav", tmp_path / "solo.ogg"]
    names = output_names(files)
    assert len(set(names.values())) == len(files)
    assert names[tmp_path / "talk.wav"] == "talk_wav"
    assert names[tmp_path / "solo.ogg"] == "solo"
    assert names[tmp_path / "a" / "x.wav"] == "a_x_wav"


def test_existing_outputs_need_overwrite_flag(tmp_path):
    (tmp_path / "talk.txt").write_text("old")
    with pytest.raises(UsageError, match="already exist"):
        check_overwrite({Path("talk.wav"): "talk"}, tmp_path, ["txt"], overwrite=False)
    check_overwrite({Path("talk.wav"): "talk"}, tmp_path, ["txt"], overwrite=True)


def test_writes_are_atomic_and_leave_no_temp_files(tmp_path):
    t = Transcript("x.wav", "m", 1.0, [Segment(0, 1, "hi")], [])
    write_all(t, tmp_path, ["txt", "json"], name="x")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json", "x.txt"]


def test_input_and_format_validation_happens_up_front(tmp_path):
    with pytest.raises(UsageError):
        parse_formats(" , ")
    with pytest.raises(UsageError):
        parse_formats("txt,docx")
    with pytest.raises(UsageError, match="not found"):
        expand_inputs([str(tmp_path / "nope.mp3")])
    f = tmp_path / "a.wav"; f.write_bytes(b"x")
    assert expand_inputs([str(f), str(f)]) == [f]  # duplicates collapse


def test_bad_settings_are_rejected():
    assert Config(max_chunk_s=0).validate()
    assert Config(max_chunk_s=float("nan")).validate()
    assert Config(min_speakers=4, max_speakers=2).validate()
    assert Config(num_speakers=5, max_speakers=3).validate()
    assert not Config().validate()
    with pytest.raises(ValueError):
        plan_chunks([(0, 10)], max_len=0)  # used to loop forever


# --- P0: cleanup must not change meaning ---------------------------------

def test_cleanup_rejects_inserted_not():
    original = "you should take the medicine twice a day"
    flipped = "You should not take the medicine twice a day."
    assert accept(original, flipped) == original


def test_cleanup_allows_punctuation_case_and_vocab_only():
    assert accept("the lord is my shepherd", "The Lord is my shepherd.") == "The Lord is my shepherd."
    assert accept("we met at kakrobiti", "We met at Kokrobitey.", ["Kokrobitey"]) == "We met at Kokrobitey."
    assert accept("we met at kakrobiti", "We met at Kasoa.", ["Kokrobitey"]) == "we met at kakrobiti"


def test_cleanup_keeps_raw_text_and_updates_words():
    class FakeLLM:
        def chat(self, system, user):
            return "[0] The Lord is my shepherd.\n[1] You should NOT go."
    s0 = Segment(0, 1, "the lord is my shepherd", None,
                 [Word(0, .2, "the"), Word(.2, .4, "lord"), Word(.4, .6, "is"),
                  Word(.6, .8, "my"), Word(.8, 1, "shepherd")])
    s1 = Segment(1, 2, "you should go")
    changed, rejected = clean_segments([s0, s1], FakeLLM(), [])
    assert (changed, rejected) == (1, 1)
    assert s0.raw_text == "the lord is my shepherd" and s0.text == "The Lord is my shepherd."
    assert [w.text for w in s0.words] == ["The", "Lord", "is", "my", "shepherd."]
    assert s1.text == "you should go" and s1.raw_text is None


# --- P1: the benchmark must not hide missing results ---------------------

def test_missing_transcript_counts_as_errors(tmp_path):
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.mkdir(); hyps.mkdir()
    (refs / "a.txt").write_text("hello world")
    (refs / "b.txt").write_text("one two three four")
    (hyps / "a.txt").write_text("hello world")
    rows = score_dirs(refs, hyps)
    total = rows[-1]
    assert rows[1]["status"] == "missing"
    assert total["wer"] == round(4 / 6 * 100, 2) and total["missing"] == 1


def test_silence_only_reference_does_not_crash():
    r = score("", "")
    assert r["wer"] is None and r["false_speech"] == 0
    r = score("", "thank you for watching")
    assert r["false_speech"] == 4


def test_silent_set_aggregate(tmp_path):
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.mkdir(); hyps.mkdir()
    (refs / "s.txt").write_text("")
    (hyps / "s.txt").write_text("you")
    rows = score_dirs(refs, hyps)
    assert rows[-1]["wer"] is None and rows[-1]["false_speech"] == 1


def test_same_stem_outputs_are_found_by_scorer(tmp_path):
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.mkdir(); hyps.mkdir()
    (refs / "talk.txt").write_text("hello")
    (hyps / "talk_long.txt").write_text("wrong wrong")
    (hyps / "talk_mp3.txt").write_text("hello")
    assert score_dirs(refs, hyps)[0]["wer"] == 0.0


# --- timestamps, subtitles, speakers ---------------------------------------

def test_untimed_long_segment_is_split_into_short_cues():
    seg = Segment(0, 25, "word " * 48, approx=True)
    cs = cues([seg])
    assert len(cs) > 1 and all(len(c.text) <= 84 for c in cs)
    assert all(b.start >= a.end for a, b in zip(cs, cs[1:]))


def test_srt_lines_wrap_and_vtt_escapes():
    t = Transcript("x", "m", 3, [Segment(0, 3, "Tom & Jerry <live> said a fairly long sentence here")], [])
    srt = to_srt(t)
    assert all(len(line) <= 42 for line in srt.splitlines() if line and "-->" not in line)
    vtt = to_vtt(t)
    assert "&amp;" in vtt and "&lt;live&gt;" in vtt


def test_caption_fixes_do_not_change_the_transcript():
    seg = Segment(5, 5.05, "hi")
    t = Transcript("x", "m", 6, [seg], [])
    to_srt(t)
    assert (seg.start, seg.end) == (5, 5.05)


def test_far_words_get_unknown_speaker_not_a_guess():
    turns = [SpeakerTurn(0, 5, "Speaker 1")]
    words = [Word(1, 2, "near"), Word(30, 31, "far")]
    assign_speakers(words, turns)
    assert words[0].speaker == "Speaker 1" and words[1].speaker == UNKNOWN


def test_speaker_lookup_is_fast_for_long_files():
    turns = [SpeakerTurn(i, i + 0.9, f"S{i % 3}") for i in range(5000)]
    words = [Word(i + 0.1, i + 0.5, "w") for i in range(5000)]
    t0 = time.perf_counter()
    assign_speakers(words, turns)
    assert time.perf_counter() - t0 < 1.0
    assert words[10].speaker == "S1"


# --- batches: one bad file must not stop the rest --------------------------

def test_batch_continues_after_a_corrupt_file(tmp_path, capsys):
    from whisperplus.cli import run_batch

    good, bad = tmp_path / "good.wav", tmp_path / "bad.mp3"
    good.write_bytes(b"ok"); bad.write_bytes(b"garbage")

    class FakeTranscriber:
        def transcribe(self, f):
            if f == bad:
                raise RuntimeError("could not read bad.mp3 as audio")
            return Transcript(str(f), "m", 1, [Segment(0, 1, "fine")], [])

    files = [bad, good]
    written, failed = run_batch(FakeTranscriber(), files, output_names(files), tmp_path / "out", ["txt"])
    assert [f for f, _ in written] == [good] and [f for f, _ in failed] == [bad]
    assert (tmp_path / "out" / "good.txt").read_text().strip().endswith("fine")


def test_cli_exit_codes(tmp_path):
    def run(*args):
        return subprocess.run([sys.executable, "-m", "whisperplus", *args],
                              capture_output=True, text=True)
    r = run("transcribe", str(tmp_path / "missing.wav"))
    assert r.returncode == 2 and "not found" in r.stderr
    f = tmp_path / "a.wav"; f.write_bytes(b"x")
    r = run("transcribe", str(f), "--formats", "")
    assert r.returncode == 2 and "empty" in r.stderr
    r = run("transcribe", str(f), "--max-chunk", "0")
    assert r.returncode == 2 and "max chunk" in r.stderr
