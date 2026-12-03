"""Tests for the pure-logic parts (no models, no GPU needed).

Run with:  pytest -q
"""
import numpy as np

from whisperplus.chunking import cut, plan_chunks
from whisperplus.cleanup import accept, parse_reply, similarity
from whisperplus.diarize import assign_speakers, rename_speakers, speaker_for
from whisperplus.evaluate import normalise, score
from whisperplus.outputs import cues, to_srt, to_txt, to_vtt, ts
from whisperplus.segment import group_words, join_words, stitch
from whisperplus.types import Chunk, ChunkResult, Segment, SpeakerTurn, Transcript, Word


def test_plan_chunks_packs_regions_and_drops_long_silence():
    speech = [(0, 5), (5.5, 12), (12.4, 20), (30, 35)]
    # first three fit in 25 s with small gaps; the 10 s silence starts a new chunk
    assert plan_chunks(speech, max_len=25, max_gap=2) == [(0, 20), (30, 35)]


def test_plan_chunks_respects_max_len():
    speech = [(0, 10), (10.5, 20), (20.5, 30)]
    assert plan_chunks(speech, max_len=25) == [(0, 20), (20.5, 30)]


def test_plan_chunks_hard_splits_overlong_region():
    assert plan_chunks([(0, 60)], max_len=25) == [(0, 25), (25, 50), (50, 60)]


def test_cut_skips_slivers():
    audio = np.zeros(16000 * 10, dtype=np.float32)
    chunks = cut(audio, [(0, 2), (3, 3.05)])
    assert len(chunks) == 1 and len(chunks[0].audio) == 32000


def test_stitch_shifts_times():
    chunks = [Chunk(0, 5), Chunk(10, 15)]
    results = [ChunkResult("hi there", [Word(0.1, 0.3, "hi"), Word(0.4, 0.8, "there")]),
               ChunkResult("bye", [Word(1.0, 1.2, "bye")])]
    words, coarse = stitch(chunks, results)
    assert [w.start for w in words] == [0.1, 0.4, 11.0]
    assert coarse == []  # every chunk had word timings


def test_group_words_splits_on_speaker_and_sentence():
    w = [Word(0, 0.5, "Hello", "Speaker 1"), Word(0.6, 1.0, "everyone.", "Speaker 1"),
         Word(1.1, 1.5, "Welcome", "Speaker 1"), Word(1.6, 2.0, "Thanks", "Speaker 2")]
    segs = group_words(w, min_len=0.5)
    assert [s.text for s in segs] == ["Hello everyone.", "Welcome", "Thanks"]
    assert segs[-1].speaker == "Speaker 2"


def test_join_words_punctuation():
    assert join_words([Word(0, 1, "Hello"), Word(1, 2, ","), Word(2, 3, "world")]) == "Hello, world"


def test_speakers():
    turns = rename_speakers([SpeakerTurn(0, 5, "SPEAKER_07"), SpeakerTurn(5, 9, "SPEAKER_02")])
    assert turns[0].speaker == "Speaker 1" and turns[1].speaker == "Speaker 2"
    assert speaker_for(4, 6.5, turns) == "Speaker 2"   # more overlap with second
    assert speaker_for(9.3, 9.6, turns) == "Speaker 2"  # nearest turn, within 1 s
    assert speaker_for(20, 21, turns) == "Unknown"      # too far to guess
    words = [Word(1, 2, "a"), Word(6, 7, "b")]
    assign_speakers(words, turns)
    assert [x.speaker for x in words] == ["Speaker 1", "Speaker 2"]


def test_timestamps_and_formats():
    assert ts(3725.5) == "01:02:05,500"
    seg = Segment(0, 2, "Hello world.", "Speaker 1", [Word(0, 1, "Hello"), Word(1, 2, "world.")])
    t = Transcript("talk.mp3", "parakeet", 2.0, [seg], seg.words)
    assert "00:00:00,000 --> 00:00:02,000" in to_srt(t)
    assert to_vtt(t).startswith("WEBVTT")
    assert "<v Speaker 1>" in to_vtt(t)
    assert "Speaker 1: Hello world." in to_txt(t)


def test_cues_split_long_segments():
    words = [Word(i, i + 0.9, f"w{i}") for i in range(20)]
    seg = Segment(0, 20, join_words(words), None, words)
    out = cues([seg], max_cue_s=6)
    assert len(out) > 1 and all(c.end - c.start <= 6 for c in out)


def test_cleanup_guards():
    assert similarity("hello world", "Hello, world.") == 1.0
    assert accept("the lord is my shepherd", "The Lord is my shepherd.") == "The Lord is my shepherd."
    # a rewrite gets rejected
    assert accept("we go to legon", "Students travel to the University of Ghana campus") == "we go to legon"
    assert parse_reply("[0] Hi.\n[1] There.\nextra", 2) == {0: "Hi.", 1: "There."}


def test_wer_normalisation():
    assert normalise("[00:00:01] Speaker 1: I have 10 Cedis!") == "i have ten cedis"
    r = score("the quick brown fox", "the quick brown fox jumps")
    assert r["insertions"] == 1 and r["wer"] == 25.0


# --- regression tests for bugs found while testing with real models ---

def test_tokens_to_words_parakeet_style():
    from whisperplus.asr import tokens_to_words
    toks = [" G", "ood", " m", "or", "ning", " every", "one", ","]
    starts = [0.16, 0.32, 0.4, 0.48, 0.64, 0.8, 1.04, 1.2]
    durs = [0.16, 0.08, 0.08, 0.16, 0.16, 0.24, 0.16, 0.24]
    words = tokens_to_words(toks, starts, durs)
    assert [w.text for w in words] == ["Good", "morning", "everyone,"]
    assert words[0].start == 0.16 and words[-1].end == 1.44


def test_restore_punctuation_for_bare_aligner_words():
    # Qwen3-ForcedAligner gives bare words; the text has the punctuation.
    from whisperplus.segment import restore_punctuation
    words = [Word(0, 1, "the"), Word(1, 2, "lord"), Word(2, 3, "is"), Word(3, 4, "my"),
             Word(4, 5, "shepherd"), Word(5, 6, "amen")]
    restore_punctuation("The Lord is my shepherd. Amen!", words)
    assert join_words(words) == "The Lord is my shepherd. Amen!"
    # sentences now split correctly
    assert len(group_words(words, min_len=0.5)) == 2


def test_restore_punctuation_skips_missing_words():
    from whisperplus.segment import restore_punctuation
    words = [Word(0, 1, "hello"), Word(1, 2, "world")]
    restore_punctuation("Hello, um, world.", words)
    assert [w.text for w in words] == ["Hello,", "world."]


def test_eval_pairs_exact_names(tmp_path):
    # 'convo' must not be scored against 'convo_long.txt'
    from whisperplus.evaluate import score_dirs
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.mkdir(); hyps.mkdir()
    (refs / "convo.txt").write_text("hello world")
    (hyps / "convo_long.txt").write_text("hello world " * 20)
    (hyps / "convo.txt").write_text("hello world")
    rows = score_dirs(refs, hyps)
    assert rows[0]["file"] == "convo" and rows[0]["wer"] == 0.0


def test_qwen_language_names():
    from whisperplus.asr import _qwen_language
    assert _qwen_language("en") == "English"
    assert _qwen_language("english") == "English"
    assert _qwen_language("") is None


def _cr(text):
    words = [Word(float(i), i + 0.5, t) for i, t in enumerate(text.split())]
    return ChunkResult(text, words)


def test_hotword_merge_takes_only_vocab_fixes():
    from whisperplus.asr import hotword_form, merge_hotword_result
    vocab = ["Kokrobitey", "CHEMSA", "Psalms"]
    assert hotword_form("CHEMSA") == "Chemsa"
    # the vocabulary fix is taken, with the hotword decode's timing
    m, n = merge_hotword_result(_cr("church meets in Kakrobiti every Sunday."),
                                _cr("church meets in Kokrobitey every Sunday."), vocab)
    assert m.text == "church meets in Kokrobitey every Sunday." and n == 1
    # a repeated boosted word is NOT taken (seen in testing)
    m, n = merge_hotword_result(_cr("will read from Psalms."),
                                _cr("will read from Psalms from the Psalms of Psalms."), vocab)
    assert m.text == "will read from Psalms." and n == 0
    # words dropped by beam search are kept from the plain decode
    m, n = merge_hotword_result(_cr("University of Canyon Comp chips in Kakrobiti today"),
                                _cr("University of Canada Kokrobitey today"), vocab)
    assert "Canyon Comp chips" in m.text and "Kokrobitey" in m.text
    # nothing gained: plain is returned unchanged
    plain = _cr("hello world")
    assert merge_hotword_result(plain, _cr("hello there"), vocab) == (plain, 0)


def test_vocab_fix_case():
    from whisperplus.vocab import fix_case, fix_text
    vocab = ["CHEMSA", "Legon", "Balme Library"]
    assert fix_text("the chemsa team at legon met at the balme library.", vocab) == \
        "the CHEMSA team at Legon met at the Balme Library."
    # never touches parts of longer words
    assert fix_text("Legonian legons", vocab) == "Legonian legons"
    seg = Segment(0, 1, "Chemsa, hi", None, [Word(0, 1, "Chemsa,"), Word(1, 2, "hi")])
    fix_case([seg], seg.words, vocab)
    assert seg.text == "CHEMSA, hi" and seg.words[0].text == "CHEMSA,"
