"""Correction log and review server (no models needed)."""
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from whisperplus.outputs import to_json
from whisperplus.review import ReviewSession, load_transcript
from whisperplus.segment import build_segments
from whisperplus.types import Segment, Transcript, Word


def make_transcript(tmp_path: Path) -> Path:
    words = [Word(0.0, 0.4, "Welcome", "Speaker 1", confidence=0.99, confidence_source="s"),
             Word(0.4, 0.6, "to", "Speaker 1", confidence=0.99, confidence_source="s"),
             Word(0.6, 1.2, "Ganya", "Speaker 1", confidence=0.32, confidence_source="s"),
             Word(1.2, 1.8, "Atlant.", "Speaker 1", confidence=0.39, confidence_source="s"),
             Word(2.0, 2.3, "We", "Speaker 2", confidence=0.98, confidence_source="s"),
             Word(2.3, 2.9, "meet", "Speaker 2", confidence=0.97, confidence_source="s"),
             Word(2.9, 3.6, "Friday.", "Speaker 2", confidence=0.95, confidence_source="s")]
    coarse = [Segment(5.0, 9.0, "this part had no word timings", approx=True)]
    t = Transcript("lecture.mp3", "parakeet-onnx", 10.0, build_segments(words, coarse), words)
    p = tmp_path / "lecture.json"
    p.write_text(to_json(t))
    return p


def test_load_links_segment_words_to_the_word_list(tmp_path):
    t = load_transcript(make_transcript(tmp_path))
    assert t.segments[0].words[0] is t.words[0]
    assert t.words[2].confidence == 0.32


def test_correction_applies_and_original_file_is_untouched(tmp_path):
    p = make_transcript(tmp_path)
    before = p.read_text()
    s = ReviewSession(p)
    s.correct({"kind": "words", "start": 2, "end": 3}, "Ghana at Legon.")
    r = s.reviewed()
    assert r.text.startswith("Welcome to Ghana at Legon.")
    new = [w for w in r.words if w.text in ("Ghana", "at", "Legon.")]
    assert all(w.approx and w.confidence is None for w in new)       # your words, not the model's
    assert 0.6 <= new[0].start and new[-1].end <= 1.8                # spread over the replaced span
    assert r.words[0].confidence == 0.99                             # untouched words keep theirs
    assert p.read_text() == before


def test_overlapping_correction_replaces_the_earlier_one(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    s.correct({"kind": "words", "start": 2, "end": 2}, "Ghana")
    res = s.correct({"kind": "words", "start": 2, "end": 3}, "Ghana at Legon.")
    assert res["replaced"] == 1 and len(s.log["corrections"]) == 1


def test_empty_correction_deletes_words(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    s.correct({"kind": "words", "start": 1, "end": 1}, "")
    assert "to" not in s.reviewed().text.split()


def test_segment_without_word_timings_is_corrected_whole(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    coarse = next(i for i, g in enumerate(s.transcript.segments) if not g.words)
    s.correct({"kind": "segment", "index": coarse}, "this part was fixed by hand")
    assert "this part was fixed by hand" in s.reviewed().text
    timed = next(i for i, g in enumerate(s.transcript.segments) if g.words)
    with pytest.raises(ValueError, match="correct its words"):
        s.correct({"kind": "segment", "index": timed}, "x")


def test_bad_targets_are_rejected(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    for t in ({"kind": "words", "start": 5, "end": 2}, {"kind": "words", "start": 0, "end": 99},
              {"kind": "nope"}, {"kind": "segment", "index": 50}):
        with pytest.raises(ValueError):
            s.correct(t, "x")


def test_glossary_only_on_explicit_request(tmp_path):
    g = tmp_path / "course.txt"
    g.write_text("Legon")  # no trailing newline
    s = ReviewSession(make_transcript(tmp_path), glossary_path=g)
    s.correct({"kind": "words", "start": 2, "end": 2}, "Kokrobitey")
    assert g.read_text() == "Legon"                                   # not asked: unchanged
    s.correct({"kind": "words", "start": 3, "end": 3}, "Kokrobitey", add_to_glossary=True)
    assert g.read_text().splitlines() == ["Legon", "Kokrobitey"]
    r = s.correct({"kind": "words", "start": 5, "end": 5}, "legon", add_to_glossary=True)
    assert r["correction"]["added_to_glossary"] is False              # already there (any case)
    s2 = ReviewSession(s.transcript_path)  # same transcript, no glossary given
    with pytest.raises(ValueError, match="no glossary"):
        s2.correct({"kind": "words", "start": 0, "end": 0}, "Hi", add_to_glossary=True)


def test_review_time_includes_time_before_first_edit(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    s.record_activity(25, listening_s=10)    # listening and reading, no edit yet
    s.record_activity(999, listening_s=999)    # a bogus report is clamped
    t = s.log["timing"]
    assert t["active_seconds"] == 55 and t["listening_seconds"] == 40
    assert t["first_edit_active_seconds"] is None
    s.correct({"kind": "words", "start": 2, "end": 2}, "Ghana")
    assert s.log["timing"]["first_edit_active_seconds"] == 55
    s.record_activity(5)
    s.correct({"kind": "words", "start": 3, "end": 3}, "Legon")
    assert s.log["timing"]["first_edit_active_seconds"] == 55       # only the first edit sets it
    assert s.log["corrections"][-1]["active_seconds_at_save"] == 60


def test_log_persists_and_counts_sittings(tmp_path):
    p = make_transcript(tmp_path)
    s = ReviewSession(p)
    s.correct({"kind": "words", "start": 2, "end": 2}, "Ghana")
    s.record_activity(12)
    s2 = ReviewSession(p)
    assert len(s2.log["corrections"]) == 1 and s2.log["timing"]["active_seconds"] == 12
    assert s2.log["timing"]["sittings"] == 2
    assert (tmp_path / "lecture.review.json").exists()


def test_revert(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    cid = s.correct({"kind": "words", "start": 2, "end": 2}, "Ghana")["correction"]["id"]
    assert s.revert(cid) and not s.log["corrections"]
    assert "Ganya" in s.reviewed().text


def test_export_writes_reviewed_files_with_the_log(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    s.correct({"kind": "words", "start": 2, "end": 3}, "Ghana at Legon.")
    paths = s.export()
    assert sorted(p.name for p in paths) == ["lecture.reviewed.json", "lecture.reviewed.srt",
                                              "lecture.reviewed.txt", "lecture.reviewed.vtt"]
    d = json.loads((tmp_path / "lecture.reviewed.json").read_text())
    assert d["review"]["corrections"][0]["original"] == "Ganya Atlant."
    assert "Ghana at Legon." in d["text"]


# --- server ------------------------------------------------------------------

@pytest.fixture
def server(tmp_path):
    from http.server import ThreadingHTTPServer
    from whisperplus.review_server import make_handler

    audio = tmp_path / "lecture.mp3"
    audio.write_bytes(bytes(range(256)) * 40)  # 10,240 bytes stand-in
    s = ReviewSession(make_transcript(tmp_path), audio, tmp_path / "course.txt")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(s, audio))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", s
    httpd.shutdown()


def _req(url, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_server_page_state_and_correction(server):
    base, s = server
    code, h, body = _req(base + "/")
    assert code == 200 and b"Review transcript" in body
    code, _, body = _req(base + "/api/state")
    st = json.loads(body)
    assert st["name"] == "lecture" and len(st["words"]) == 7 and st["has_audio"]
    assert all("confidence" not in w for w in st["words"])  # no doubtful-word display yet
    code, _, body = _req(base + "/api/correct", {"target": {"kind": "words", "start": 2, "end": 3},
                                                 "edited": "Ghana at Legon.", "add_to_glossary": False})
    assert code == 200 and json.loads(body)["state"]["corrections"][0]["edited"] == "Ghana at Legon."
    code, _, body = _req(base + "/api/correct", {"target": {"kind": "words", "start": 9, "end": 9}, "edited": "x"})
    assert code == 400 and "outside" in json.loads(body)["error"]


def test_server_audio_supports_seeking(server):
    base, _ = server
    code, h, body = _req(base + "/audio", headers={"Range": "bytes=100-199"})
    assert code == 206 and len(body) == 100 and h["Content-Range"] == "bytes 100-199/10240"
    assert body == (bytes(range(256)) * 40)[100:200]
    code, h, body = _req(base + "/audio", headers={"Range": "bytes=-10"})
    assert code == 206 and len(body) == 10
    code, _, _ = _req(base + "/audio", headers={"Range": "bytes=99999-"})
    assert code == 416


def test_server_activity_and_export(server):
    base, s = server
    code, _, body = _req(base + "/api/activity", {"active": 5, "listening": 3})
    assert code == 200 and json.loads(body)["timing"]["active_seconds"] == 5
    code, _, body = _req(base + "/api/export", {})
    assert code == 200 and len(json.loads(body)["written"]) == 4


def test_server_rejects_bad_json(server):
    base, _ = server
    req = urllib.request.Request(base + "/api/correct", data=b"{not json")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


def test_unreported_time_counts_before_the_first_edit(server):
    base, s = server
    _req(base + "/api/correct", {"target": {"kind": "words", "start": 2, "end": 2}, "edited": "Ghana",
                                 "activity": {"active": 4.5, "listening": 3}})
    assert s.log["timing"]["first_edit_active_seconds"] == 4.5
    assert s.log["corrections"][0]["active_seconds_at_save"] == 4.5
    code, _, _ = _req(base + "/favicon.ico")
    assert code == 204


# --- skipped stretches ----------------------------------------------------------

def _with_skipped(tmp_path):
    p = make_transcript(tmp_path)
    d = json.loads(p.read_text())
    d["skipped"] = [{"start": 3.8, "end": 4.9, "seconds": 1.1}, {"start": 9.2, "end": 9.9, "seconds": 0.7}]
    p.write_text(json.dumps(d))
    return p


def test_gap_can_be_filled_with_missed_words(tmp_path):
    s = ReviewSession(_with_skipped(tmp_path))
    assert s.state()["skipped"][0]["seconds"] == 1.1
    s.correct({"kind": "gap", "index": 0}, "write down that it was rounded")
    r = s.reviewed()
    assert "write down that it was rounded" in r.text
    filled = next(g for g in r.segments if "rounded" in g.text)
    assert (filled.start, filled.end, filled.approx, filled.raw_text) == (3.8, 4.9, True, "")
    assert [g["start"] for g in r.skipped] == [9.2]          # the other gap is still unchecked
    assert r.text.index("Friday") < r.text.index("rounded")  # placed in time order


def test_gap_marked_nothing_said_is_logged_and_cleared(tmp_path):
    s = ReviewSession(_with_skipped(tmp_path))
    c = s.correct({"kind": "gap", "index": 1}, "")["correction"]
    assert c["original"] == "" and c["edited"] == ""
    r = s.reviewed()
    assert [g["start"] for g in r.skipped] == [3.8] and "rounded" not in r.text


def test_bad_gap_index(tmp_path):
    s = ReviewSession(_with_skipped(tmp_path))
    with pytest.raises(ValueError, match="doesn't exist"):
        s.correct({"kind": "gap", "index": 7}, "x")


def test_gap_summary_counts_and_labelled_duration(tmp_path):
    p = make_transcript(tmp_path)
    d = json.loads(p.read_text())
    d["skipped"] = [{"start": 3.8, "end": 9.8, "seconds": 6.0}, {"start": 12.0, "end": 13.5, "seconds": 1.5},
                    {"start": 20.0, "end": 22.0, "seconds": 2.0}]
    p.write_text(json.dumps(d))
    s = ReviewSession(p)
    g = s.gap_summary()
    assert (g["speech_confirmed"], g["no_speech"], g["not_yet_reviewed"]) == (0, 0, 3)
    s.correct({"kind": "gap", "index": 0}, "two seconds of words")
    s.correct({"kind": "gap", "index": 1}, "")                    # nothing said
    g = s.gap_summary()
    assert (g["speech_confirmed"], g["no_speech"], g["not_yet_reviewed"]) == (1, 1, 1)
    assert g["total_gap_time_containing_confirmed_speech_s"] == 6.0  # whole stretch, not speech length
    s.correct({"kind": "gap", "index": 1}, "after all, a word")   # a later decision replaces the first
    g = s.gap_summary()
    assert (g["speech_confirmed"], g["no_speech"]) == (2, 0)
    assert g["total_gap_time_containing_confirmed_speech_s"] == 7.5
    s.export(["json"])
    out = json.loads((tmp_path / "lecture.reviewed.json").read_text())
    assert out["review"]["skipped_audio"]["speech_confirmed"] == 2
    assert s.state()["gap_summary"]["not_yet_reviewed"] == 1


def test_undoing_a_gap_decision_returns_it_to_not_yet_reviewed(tmp_path):
    p = make_transcript(tmp_path)
    d = json.loads(p.read_text())
    d["skipped"] = [{"start": 3.8, "end": 9.8, "seconds": 6.0}, {"start": 12.0, "end": 13.5, "seconds": 1.5}]
    p.write_text(json.dumps(d))
    s = ReviewSession(p)
    s.correct({"kind": "gap", "index": 1}, "kept")                  # stays confirmed throughout
    cid = s.correct({"kind": "gap", "index": 0}, "words that were missed")["correction"]["id"]
    g = s.gap_summary()
    assert (g["speech_confirmed"], g["not_yet_reviewed"]) == (2, 0)
    assert g["total_gap_time_containing_confirmed_speech_s"] == 7.5
    assert s.revert(cid)
    g = s.gap_summary()
    assert (g["speech_confirmed"], g["no_speech"], g["not_yet_reviewed"]) == (1, 0, 1)
    assert g["total_gap_time_containing_confirmed_speech_s"] == 1.5  # the 6 s stretch is out
    assert [x["start"] for x in s.reviewed().skipped] == [3.8]       # back on the list to review


def test_filled_gap_in_empty_recording_scores_same_from_json_and_txt(tmp_path):
    # Raw output had no words (status no_text_returned) and one skipped gap.
    # After review fills the gap, the reviewed JSON and TXT must score the same.
    from whisperplus.evaluate import load_hypothesis_text, score
    t = Transcript("rec.mp3", "parakeet-onnx", 20.0, [], [], status="no_text_returned",
                   skipped=[{"start": 4.0, "end": 9.0, "seconds": 5.0}],
                   empty_chunks=[{"start": 10.0, "end": 18.0, "seconds": 8.0}])
    p = tmp_path / "rec.json"
    p.write_text(to_json(t))
    s = ReviewSession(p)
    s.correct({"kind": "gap", "index": 0}, "write down that it was rounded")
    s.export(["json", "txt"])
    ref = "write down that it was rounded"
    j = score(ref, load_hypothesis_text(tmp_path / "rec.reviewed.json"))
    x = score(ref, load_hypothesis_text(tmp_path / "rec.reviewed.txt"))
    assert j["wer"] == x["wer"] == 0.0
    assert json.loads((tmp_path / "rec.reviewed.json").read_text())["status"] == "ok"
    # the raw transcript is untouched and still scores as no text
    assert json.loads(p.read_text())["status"] == "no_text_returned"
    assert score(ref, load_hypothesis_text(p))["wer"] == 100.0


def test_no_speech_recording_with_filled_gap_also_scores(tmp_path):
    from whisperplus.evaluate import load_hypothesis_text, score
    t = Transcript("q.mp3", "m", 10.0, [], [], status="no_speech",
                   skipped=[{"start": 1.0, "end": 3.0, "seconds": 2.0}])
    p = tmp_path / "q.json"
    p.write_text(to_json(t))
    s = ReviewSession(p)
    s.correct({"kind": "gap", "index": 0}, "hello there")
    s.export(["json", "txt"])
    for f in ("q.reviewed.json", "q.reviewed.txt"):
        assert score("hello there", load_hypothesis_text(tmp_path / f))["wer"] == 0.0


def test_rename_speaker_applies_everywhere_and_can_be_undone(tmp_path):
    p = make_transcript(tmp_path)
    s = ReviewSession(p)
    assert s.rename_speaker("Speaker 2", "  Ama   Owusu ") == {"Speaker 2": "Ama Owusu"}
    r = s.reviewed()
    assert {w.speaker for w in r.words} == {"Speaker 1", "Ama Owusu"}
    assert any(seg.speaker == "Ama Owusu" for seg in r.segments)
    assert ReviewSession(p).state()["speaker_names"] == {"Speaker 2": "Ama Owusu"}  # saved in the log
    assert s.rename_speaker("Speaker 2", "") == {}
    assert {w.speaker for w in s.reviewed().words} == {"Speaker 1", "Speaker 2"}


def test_rename_speaker_refuses_unknown_labels_and_long_names(tmp_path):
    s = ReviewSession(make_transcript(tmp_path))
    with pytest.raises(ValueError, match="no speaker"):
        s.rename_speaker("Speaker 9", "Kofi")
    with pytest.raises(ValueError, match="too long"):
        s.rename_speaker("Speaker 1", "x" * 81)
    assert s.rename_speaker("Speaker 1", "Speaker 1") == {}  # naming it its own label is no name
