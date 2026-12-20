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


# --- second review (v0.2.0) ------------------------------------------------

def test_partial_timings_never_drop_words():
    # 3 of 4 words timed: "Never" has no timestamp but must survive
    r = ChunkResult("Never share your password.",
                    [Word(1.0, 1.3, "share"), Word(1.3, 1.6, "your"), Word(1.6, 2.2, "password")])
    words, coarse = stitch([Chunk(10, 15)], [r])
    assert [w.text for w in words] == ["Never", "share", "your", "password."]
    assert words[0].approx and not words[1].approx
    assert 10 <= words[0].start <= words[0].end <= words[1].start
    seg = build_segments(words, coarse)[0]
    assert seg.text == "Never share your password." and seg.approx


def test_untimed_word_in_the_middle_is_kept():
    r = ChunkResult("take one point five volts",
                    [Word(0, .2, "take"), Word(.2, .4, "one"), Word(.8, 1, "five"), Word(1, 1.3, "volts")])
    words, _ = stitch([Chunk(0, 5)], [r])
    assert " ".join(w.text for w in words) == "take one point five volts"
    assert words[2].approx and 0.4 <= words[2].start < words[2].end <= 0.8


def test_aligner_extra_words_do_not_enter_the_text():
    r = ChunkResult("hello world", [Word(0, .5, "hello"), Word(.5, .7, "um"), Word(.7, 1, "world")])
    words, _ = stitch([Chunk(0, 5)], [r])
    assert [w.text for w in words] == ["hello", "world"]


def test_cleanup_protects_numbers_and_signs():
    assert accept("apply 1.5 volts", "Apply 15 volts.") == "apply 1.5 volts"
    assert accept("it is -5 degrees", "It is 5 degrees.") == "it is -5 degrees"
    assert accept("about 20% of them", "About 2% of them.") == "about 20% of them"
    assert accept("it costs $20", "It costs $200.") == "it costs $20"
    # punctuation around a number is fine
    assert accept("apply 1.5 volts", "Apply 1.5 volts.") == "Apply 1.5 volts."
    assert accept("chapter 23", "Chapter 23,") == "Chapter 23,"


def test_vocab_swaps_must_resemble_the_word_and_are_reported():
    from whisperplus.cleanup import review_edit
    vocab = ["CHEMSA", "Kokrobitey"]
    assert review_edit("the meeting", "CHEMSA meeting", vocab) == ("the meeting", [])
    text, swaps = review_edit("we met at kakrobiti", "We met at Kokrobitey.", vocab)
    assert text == "We met at Kokrobitey." and swaps == [("kakrobiti", "Kokrobitey.")]


def test_cleanup_rejects_hyphen_and_apostrophe_meaning_changes():
    assert accept("its fine", "It's fine.") == "its fine"
    assert accept("re-sign the form", "Resign the form.") == "re-sign the form"


def test_scorer_refuses_to_guess_between_two_transcripts(tmp_path):
    from whisperplus.evaluate import PairingError
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.mkdir(); hyps.mkdir()
    (refs / "lecture.txt").write_text("hello world")
    (hyps / "lecture_wav.json").write_text('{"text": "hello world"}')
    (hyps / "lecture_mp3.json").write_text('{"text": "goodbye"}')
    with pytest.raises(PairingError, match="lecture_mp3, lecture_wav"):
        score_dirs(refs, hyps)


def test_scorer_reads_json_text_and_ignores_no_speech_label(tmp_path):
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.mkdir(); hyps.mkdir()
    (refs / "talk.txt").write_text("hello world")
    (hyps / "talk.json").write_text('{"text": "hello world", "status": "ok"}')
    (hyps / "talk.txt").write_text("[00:00:01] Speaker 1: totally different")
    (refs / "quiet.txt").write_text("")
    (hyps / "quiet.txt").write_text("[no speech detected]\n")
    rows = {r["file"]: r for r in score_dirs(refs, hyps)}
    assert rows["talk"]["wer"] == 0.0          # JSON was scored, not the TXT
    assert rows["quiet"]["false_speech"] == 0  # our label isn't hallucination


def test_term_accuracy():
    from whisperplus.evaluate import term_hits
    ref = "We meet at Legon. Kokrobitey is far. Back to Legon on Friday."
    hyp = "We meet at Legon. Kakrobiti is far. Back to Lagos on Friday."
    assert term_hits(ref, hyp, ["Legon", "Kokrobitey", "CHEMSA"]) == (1, 3)
    assert term_hits("chapter 23", "Chapter twenty three", ["chapter 23"]) == (1, 1)


def test_benchmark_rejects_two_audio_files_with_one_name(tmp_path):
    import argparse
    from whisperplus.cli import benchmark_clips
    audio, refs = tmp_path / "audio", tmp_path / "refs"
    audio.mkdir(); refs.mkdir()
    (audio / "lecture.wav").write_bytes(b"x"); (audio / "lecture.mp3").write_bytes(b"x")
    (refs / "lecture.txt").write_text("hi")
    a = argparse.Namespace(manifest=None, audio=str(audio), refs=str(refs))
    with pytest.raises(UsageError, match="share a clip name"):
        benchmark_clips(a)


def test_benchmark_manifest_pairs_explicitly(tmp_path):
    import argparse
    from whisperplus.cli import benchmark_clips
    (tmp_path / "a.mp3").write_bytes(b"x"); (tmp_path / "b.wav").write_bytes(b"x")
    (tmp_path / "ra.txt").write_text("one"); (tmp_path / "rb.txt").write_text("two")
    m = tmp_path / "m.csv"
    m.write_text("clip_id,audio,reference\nlec1,a.mp3,ra.txt\nlec2,b.wav,rb.txt\n")
    clips = benchmark_clips(argparse.Namespace(manifest=str(m), audio=None, refs=None))
    assert [(c, a.name, r.name) for c, a, r in clips] == [("lec1", "a.mp3", "ra.txt"), ("lec2", "b.wav", "rb.txt")]
    m.write_text("clip_id,audio,reference\nlec1,a.mp3,ra.txt\nlec1,b.wav,rb.txt\n")
    with pytest.raises(UsageError, match="twice"):
        benchmark_clips(argparse.Namespace(manifest=str(m), audio=None, refs=None))


def test_cache_requires_every_model_file(tmp_path, monkeypatch):
    from whisperplus import downloads as d
    monkeypatch.setenv("WHISPERPLUS_CACHE", str(tmp_path))
    folder = tmp_path / d.MODELS["parakeet-v2-int8"][1]
    folder.mkdir()
    big = b"x" * (d.MIN_ONNX_BYTES + 1)
    (folder / "encoder.int8.onnx").write_bytes(big)          # encoder only
    assert not d.is_complete("parakeet-v2-int8")
    assert any("decoder" in p for p in d.missing_files("parakeet-v2-int8"))
    # a completion marker with no model files is not enough either
    marker = tmp_path / f".{folder.name}.complete"
    marker.write_text("{}")
    assert not d.is_complete("parakeet-v2-int8")
    for f in ("decoder.int8.onnx", "joiner.int8.onnx"):
        (folder / f).write_bytes(big)
    (folder / "tokens.txt").write_text("a 0\n")
    assert d.is_complete("parakeet-v2-int8")
    # sizes recorded at download time catch a file truncated later
    marker.write_text('{"%s/joiner.int8.onnx": 999999999}' % folder.name)
    assert not d.is_complete("parakeet-v2-int8")
    # a tiny placeholder .onnx is rejected
    marker.unlink()
    (folder / "joiner.int8.onnx").write_bytes(b"x")
    assert "too small" in " ".join(d.missing_files("parakeet-v2-int8"))


def test_glossary_terms_wrongly_added_are_counted():
    from whisperplus.evaluate import term_counts
    glossary = ["Legon", "Kokrobitey", "CHEMSA"]
    ref = "We meet at Legon on Friday. The lab opens at noon."
    hyp = "We meet at Legon on Friday. The CHEMSA lab opens at Kokrobitey noon."
    assert term_counts(ref, hyp, glossary) == {"term_hits": 1, "term_total": 1, "term_false": 2}
    # a term said once but written twice: one right, one wrongly added
    assert term_counts("Legon is big", "Legon Legon is big", glossary)["term_false"] == 1


def test_repeated_terms_are_all_counted():
    from whisperplus.evaluate import term_counts
    # " legon legon ".count(" legon ") == 1 was undercounting
    c = term_counts("legon legon legon", "legon legon", ["Legon"])
    assert (c["term_hits"], c["term_total"], c["term_false"]) == (2, 3, 0)


def test_results_log_never_mixes_column_layouts(tmp_path):
    from whisperplus.evaluate import LOG_HEADER, append_log
    log = tmp_path / "results.csv"
    log.write_text("date,model,old,columns\n")
    (tmp_path / "results.v2.csv").write_text("date,model,other,old,columns\n")
    row = {"file": "a", "wer": 1.0, "substitutions": 0, "deletions": 0, "insertions": 0,
           "ref_words": 1, "term_hits": 0, "term_total": 0, "term_false": 0}
    written = append_log([row], log, "m")
    assert written.name == "results.v3.csv"
    assert written.read_text().splitlines()[0].split(",") == LOG_HEADER
    assert append_log([row], log, "m") == written  # later runs append to the same file


def test_dropped_and_reinserted_term_does_not_cancel_out():
    from whisperplus.evaluate import term_counts
    ref = "We drove to Kokrobitey this morning. Later we had lunch at the beach."
    hyp = "We drove to Kakrobiti this morning. Later we had lunch at Kokrobitey beach."
    # counting would say: 1 spoken, 1 written -> 1/1 right, 0 added. Wrong.
    assert term_counts(ref, hyp, ["Kokrobitey"]) == {"term_hits": 0, "term_total": 1, "term_false": 1}


def test_multi_word_term_must_line_up_whole():
    from whisperplus.evaluate import term_counts
    g = ["Balme Library"]
    assert term_counts("meet at the Balme Library", "meet at the Balme Library.", g)["term_hits"] == 1
    c = term_counts("meet at the Balme Library", "meet at the Balme library today Balme Library", g)
    assert (c["term_hits"], c["term_false"]) == (1, 1)


# --- confidence -------------------------------------------------------------

def test_word_confidence_is_lowest_token_probability():
    import math
    from whisperplus.asr import tokens_to_words
    toks = [" K", "ak", "ro", "b", "it", "i", " every"]
    lp = [math.log(p) for p in (0.775, 0.389, 0.97, 0.876, 0.347, 0.968, 1.0)]
    w = tokens_to_words(toks, [0, .1, .2, .3, .4, .5, .6], [], lp, "parakeet-onnx:min_token_prob")
    assert [x.text for x in w] == ["Kakrobiti", "every"]
    assert w[0].confidence == 0.347 and w[1].confidence == 1.0
    assert w[0].confidence_source == "parakeet-onnx:min_token_prob"


def test_no_scores_means_null_not_a_guess():
    from whisperplus.asr import tokens_to_words
    w = tokens_to_words([" hi", " there"], [0, .5], [], [], "x")
    assert all(x.confidence is None and x.confidence_source is None for x in w)
    w = tokens_to_words([" hi", " there"], [0, .5], [], [-0.1], "x")  # wrong length: ignore
    assert all(x.confidence is None for x in w)


def test_confidence_survives_stitching_and_approx_words_stay_null():
    r = ChunkResult("Never share your password.",
                    [Word(1.0, 1.3, "share", confidence=0.9, confidence_source="s"),
                     Word(1.3, 1.6, "your", confidence=0.8, confidence_source="s"),
                     Word(1.6, 2.2, "password", confidence=0.4, confidence_source="s")])
    words, _ = stitch([Chunk(0, 5)], [r])
    assert words[0].approx and words[0].confidence is None   # untimed: no score, not "low"
    assert [w.confidence for w in words[1:]] == [0.9, 0.8, 0.4]


def test_glossary_corrections_do_not_inherit_scores():
    from whisperplus.asr import merge_hotword_result
    def cr(text, conf):
        ws = [Word(float(i), i + .5, t, confidence=conf, confidence_source="s")
              for i, t in enumerate(text.split())]
        return ChunkResult(text, ws)
    m, n = merge_hotword_result(cr("meets in Kakrobiti today", 0.3),
                                cr("meets in Kokrobitey today", 0.99), ["Kokrobitey"])
    by = {w.text: w for w in m.words}
    assert n == 1 and by["Kokrobitey"].confidence is None
    assert by["meets"].confidence == 0.3  # untouched words keep the plain score
    # the best-match swap path also clears the score
    m, _ = merge_hotword_result(cr("University of Canyon Comp chips in Kakrobiti today", 0.3),
                                cr("University of Canada Kokrobitey today", 0.99), ["Kokrobitey"])
    assert {w.text: w.confidence for w in m.words}["Kokrobitey"] is None


def test_cleanup_keeps_score_for_punctuation_but_not_for_vocab_swaps():
    class FakeLLM:
        def chat(self, system, user):
            return "[0] We met at Kokrobitey, today."
    ws = [Word(i, i + .5, t, confidence=0.5, confidence_source="s")
          for i, t in enumerate("we met at kakrobiti today".split())]
    seg = Segment(0, 5, "we met at kakrobiti today", None, ws)
    clean_segments([seg], FakeLLM(), ["Kokrobitey"])
    assert seg.vocab_swaps == ["kakrobiti -> Kokrobitey,"]
    assert ws[3].text == "Kokrobitey," and ws[3].confidence is None
    assert ws[0].text == "We" and ws[0].confidence == 0.5


def test_subtract_intervals():
    from whisperplus.vad import subtract
    assert subtract([(0, 10)], [(2, 3), (5, 7)]) == [(0, 2), (3, 5), (7, 10)]
    assert subtract([(0, 10)], [(0, 10)]) == []
    assert subtract([(1, 2), (4, 6)], [(1.5, 5)]) == [(1, 1.5), (5, 6)]
    assert subtract([(0, 1)], []) == [(0, 1)]


def test_skipped_stretches_appear_in_text_but_are_not_scored(tmp_path):
    from whisperplus.outputs import to_txt
    from whisperplus.evaluate import load_hypothesis_text, normalise
    t = Transcript("x", "m", 10, [Segment(0, 2, "hello there"), Segment(8, 9, "goodbye")], [],
                   skipped=[{"start": 3.0, "end": 9.7, "seconds": 6.7}])
    txt = to_txt(t)
    lines = txt.splitlines()
    assert lines[1] == "[00:00:03] [not transcribed: 6.7 s that may contain speech]"
    (tmp_path / "x.txt").write_text(txt)
    assert normalise(load_hypothesis_text(tmp_path / "x.txt")) == "hello there goodbye"
    silent = Transcript("y", "m", 5, [], [], status="no_speech",
                        skipped=[{"start": 1.0, "end": 3.0, "seconds": 2.0}])
    assert "not transcribed" in to_txt(silent) and "no speech detected" in to_txt(silent)


def test_skip_check_settings_are_validated():
    assert Config(skip_check_threshold=0.6).validate()          # must be below the VAD threshold
    assert not Config(skip_check_threshold=0).validate()        # 0 = off
    assert not Config().validate()


def test_skip_check_follows_any_vad_threshold_by_default():
    # --vad-threshold 0.20 used to fail unless --skip-check-threshold was set too
    for vad, expected in [(0.5, 0.25), (0.35, 0.175), (0.2, 0.1), (0.05, 0.025)]:
        c = Config(vad_threshold=vad)
        assert not c.validate() and c.effective_skip_threshold == expected
    assert Config(vad_threshold=0.2, skip_check_threshold=0).effective_skip_threshold == 0
    assert Config(vad_threshold=0.2, skip_check_threshold=0.3).validate()  # explicit and too high
    assert not Config(vad_threshold=0.35, skip_check_threshold=0.2).validate()


def test_missing_token_timestamps_give_no_invented_times():
    # sherpa-onnx Whisper: tokens but no timestamps. Before, times were made up
    # (a word stamped at 1.54 s that was said at 6.90 s) and marked exact.
    from whisperplus.asr import tokens_to_words
    assert tokens_to_words([" the", " money", " was"], [], []) == []
    assert tokens_to_words([" the", " money"], [0.5], []) == []   # incomplete: same
    r = ChunkResult("the money was counted", tokens_to_words([" the", " money", " was", " counted"], [], []))
    words, coarse = stitch([Chunk(5.0, 9.0)], [r])
    assert words == [] and coarse[0].approx and (coarse[0].start, coarse[0].end) == (5.0, 9.0)


def test_scorer_keeps_signs_percentages_and_decimals():
    from whisperplus.evaluate import normalise
    assert score("a change of minus five", "a change of -5")["wer"] == 0.0
    assert score("a change of minus five", "a change of 5")["wer"] > 0      # sign lost = error
    assert score("about twenty percent", "about 20%")["wer"] == 0.0
    assert score("about twenty percent", "about 20")["wer"] > 0
    assert score("one point five is not fifteen", "1.5 is not 15")["wer"] == 0.0
    assert score("one point five", "15")["wer"] > 0
    assert normalise("pages 3-4") == "pages three four"                  # a range is not minus
    assert normalise("1.25 volts") == "one point two five volts"
    assert normalise("It's 5.") == "it's five"                           # sentence full stop


def test_empty_model_responses_are_logged_apart_from_skipped_audio():
    from whisperplus.pipeline import find_empty_chunks
    chunks = [Chunk(10.0, 15.0), Chunk(191.26, 195.78), Chunk(200.0, 205.0)]
    results = [ChunkResult("hello"), ChunkResult(""), ChunkResult("   ")]
    assert find_empty_chunks(chunks, results) == [
        {"start": 191.26, "end": 195.78, "seconds": 4.52},
        {"start": 200.0, "end": 205.0, "seconds": 5.0}]
    t = Transcript("x", "m", 1, [], [], empty_chunks=[{"start": 1.0, "end": 2.0, "seconds": 1.0}])
    from whisperplus.outputs import to_json, to_txt
    assert json.loads(to_json(t))["empty_chunks"][0]["seconds"] == 1.0
    assert "no text returned" not in to_txt(t)   # logged only: no text-file or UI warning


def test_all_chunks_empty_is_no_text_returned_not_ok():
    from whisperplus.pipeline import transcript_status
    from whisperplus.outputs import to_txt
    from whisperplus.evaluate import load_hypothesis_text
    chunks = [Chunk(0, 5), Chunk(6, 9)]
    assert transcript_status(chunks, [], []) == "no_text_returned"
    assert transcript_status(chunks, [], ["diarization failed: x"]) == "no_text_returned"
    assert transcript_status(chunks, [Segment(0, 1, "hi")], []) == "ok"
    assert transcript_status(chunks, [Segment(0, 1, "hi")], ["cleanup failed: x"]) == "partial"
    t = Transcript("x", "m", 9, [], [], status="no_text_returned",
                   empty_chunks=[{"start": 0, "end": 5, "seconds": 5}])
    assert to_txt(t) == "[no text returned by the model]\n"


def test_no_text_label_is_not_scored_as_speech(tmp_path):
    from whisperplus.evaluate import load_hypothesis_text, normalise
    (tmp_path / "a.txt").write_text("[no text returned by the model]\n")
    assert load_hypothesis_text(tmp_path / "a.txt") == ""
    (tmp_path / "b.json").write_text('{"status": "no_text_returned", "text": ""}')
    assert load_hypothesis_text(tmp_path / "b.json") == ""
    assert normalise("[no text returned by the model] hello") == "hello"


def test_batch_summary_names_no_text_returned(tmp_path, capsys):
    from whisperplus.cli import _summary
    t = Transcript("a.wav", "m", 9, [], [], status="no_text_returned")
    code = _summary([(Path("a.wav"), t)], [])
    out = capsys.readouterr().out
    assert code == 0 and "1 transcribed (1 with no text returned), 0 failed" in out
    assert "no_text_returned" in out


# --- opt-in spelling equivalences --------------------------------------------

def test_spelling_list_matches_whole_words_only(tmp_path):
    from whisperplus.evaluate import SpellingList, spelling_errors
    f = tmp_path / "sp.txt"
    f.write_text("# comment\nrecognise recognize\ncolour color\n")
    sp = SpellingList(f)
    ref = "they were recognising the colour"
    assert score(ref, "they were recognizing the color")["wer"] == 40.0      # ordinary: unchanged
    assert spelling_errors(ref, "they are recognizing the color", sp) == 2   # were/are + recognising (not listed)
    f.write_text("recognising recognizing\ncolour color\n")
    sp = SpellingList(f)
    assert spelling_errors(ref, "they were recognizing the color", sp) == 0
    assert spelling_errors(ref, "they are recognizing the color", sp) == 1   # were/are still counts
    assert spelling_errors("the colourful hall", "the colorful hall", sp) == 1  # no prefix/suffix matching


def test_spelling_list_rejects_conflicts_and_bad_lines(tmp_path):
    from whisperplus.evaluate import SpellingList
    bad = {"color colour\ncolor hue\n": "already in another line",
           "colour\n": "at least two", "recognise re-cognize\n": "single word"}
    for text, msg in bad.items():
        f = tmp_path / "b.txt"
        f.write_text(text)
        with pytest.raises(ValueError, match=msg):
            SpellingList(f)


def test_spelling_score_is_extra_and_fingerprinted(tmp_path):
    from whisperplus.evaluate import LOG_HEADER, SpellingList, append_log, score_pairs
    f = tmp_path / "sp.txt"
    f.write_text("recognising recognizing\n")
    sp = SpellingList(f)
    ref, hyp = tmp_path / "r.txt", tmp_path / "h.json"
    ref.write_text("we are recognising it")
    hyp.write_text('{"text": "we are recognizing it"}')
    plain = score_pairs([("c", ref, hyp)])
    adj = score_pairs([("c", ref, hyp)], spelling=sp)
    assert plain[0]["wer"] == adj[0]["wer"] == 25.0          # ordinary score identical
    assert "wer_spelling" not in plain[0] and adj[0]["wer_spelling"] == 0.0
    assert adj[-1]["wer_spelling"] == 0.0                     # ALL row too
    log = append_log(adj, tmp_path / "res.csv", "m", spelling_fingerprint=sp.fingerprint)
    row = log.read_text().splitlines()[1].split(",")
    assert row[LOG_HEADER.index("spelling_list")] == sp.fingerprint and len(sp.fingerprint) == 12
    f.write_text("recognising recognizing\ncolour color\n")
    assert SpellingList(f).fingerprint != sp.fingerprint       # a changed list is visible


def test_example_spelling_list_loads():
    from whisperplus.evaluate import SpellingList
    sp = SpellingList(Path(__file__).parent.parent / "spelling.example.txt")
    assert sp.canon["recognizing"] == "recognising" and "were" not in sp.canon


def test_speech_the_model_passed_over_is_found():
    from whisperplus.pipeline import find_passed_over
    from whisperplus.types import Segment, Word
    speech = [(1.0, 4.0), (5.0, 8.0), (9.0, 9.3), (10.0, 12.0), (13.0, 15.0)]
    words = [Word(start=1.2, end=1.6, text="one"), Word(start=10.5, end=10.9, text="two"),
             Word(start=12.1, end=12.25, text="three")]  # ends just past its region: still counts
    coarse = [Segment(start=12.8, end=15.2, text="untimed", approx=True)]
    # (5, 8) has no words; (9, 9.3) is too short to bother; the rest are covered
    assert find_passed_over(speech, words, coarse) == [(5.0, 8.0)]
    assert find_passed_over([], words, coarse) == []
    assert find_passed_over(speech, [], []) == [(1.0, 4.0), (5.0, 8.0), (10.0, 12.0), (13.0, 15.0)]
