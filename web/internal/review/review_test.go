package review

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func fixture(t *testing.T) (*Session, string) {
	t.Helper()
	dir := t.TempDir()
	b, err := os.ReadFile("testdata/talk.json")
	if err != nil {
		t.Fatal(err)
	}
	tp := filepath.Join(dir, "talk.json")
	if err := os.WriteFile(tp, b, 0o644); err != nil {
		t.Fatal(err)
	}
	gp := filepath.Join(dir, "course.txt")
	os.WriteFile(gp, []byte("# course terms\nLegon"), 0o644) // no trailing newline on purpose
	s, err := Open(tp, "", gp, "course")
	if err != nil {
		t.Fatal(err)
	}
	return s, dir
}

func ip(i int) *int { return &i }

func words(a, b int) Target { return Target{Kind: "words", Start: ip(a), End: ip(b)} }

func TestJoinWordsMatchesPython(t *testing.T) {
	w := func(xs ...string) []Word {
		out := []Word{}
		for _, x := range xs {
			out = append(out, Word{Text: x})
		}
		return out
	}
	cases := map[string][]Word{
		"Good morning, welcome.": w("Good", "morning", ",", "welcome", "."),
		"(yes) it's":             w("(", "yes", ")", "it", "'s"),
		"東京大学 ok":                w("東", "京", "大", "学", "ok"),
		"50% done":               w("50", "%", " ", "done"),
	}
	for want, in := range cases {
		if got := JoinWords(in); got != want {
			t.Errorf("JoinWords = %q, want %q", got, want)
		}
	}
}

func TestLinksSegmentWordsToTranscriptWords(t *testing.T) {
	s, _ := fixture(t)
	st, err := s.State()
	if err != nil {
		t.Fatal(err)
	}
	got := [][]int{st.Segments[0].WordIndices, st.Segments[1].WordIndices, st.Segments[2].WordIndices}
	b, _ := json.Marshal(got)
	if string(b) != "[[0,1,2,3,4,5,6],[7,8,9,10],[]]" {
		t.Fatalf("word links wrong: %s", b)
	}
	if st.Words[5].Confidence == nil || *st.Words[5].Confidence != 0.41 {
		t.Fatal("confidence not passed to the page")
	}
}

func TestCorrectReplacesOverlapsAndKeepsOrder(t *testing.T) {
	s, _ := fixture(t)
	if _, err := s.RecordActivity(12, 4); err != nil {
		t.Fatal(err)
	}
	r1, err := s.Correct(words(7, 9), "Thank you, Ama", false)
	if err != nil {
		t.Fatal(err)
	}
	if r1.Correction.Original != "Thank you Ama" || r1.Correction.ID != 1 {
		t.Fatalf("first correction wrong: %+v", r1.Correction)
	}
	r2, err := s.Correct(words(5, 5), "  CHEMSA  ", false)
	if err != nil {
		t.Fatal(err)
	}
	if r2.Correction.Edited != "CHEMSA" || r2.Correction.ID != 2 {
		t.Fatalf("whitespace not collapsed or id wrong: %+v", r2.Correction)
	}
	// overlaps the first one: replaces it
	r3, err := s.Correct(words(9, 10), "Ama.", false)
	if err != nil {
		t.Fatal(err)
	}
	if r3.Replaced != 1 || r3.Correction.ID != 3 {
		t.Fatalf("overlap not replaced: %+v", r3)
	}
	st, _ := s.State()
	if len(st.Corrections) != 2 || st.Corrections[0].ID != 2 || st.Corrections[1].ID != 3 {
		t.Fatalf("corrections not sorted by time: %+v", st.Corrections)
	}
	if st.Timing.FirstEditActiveSeconds == nil || *st.Timing.FirstEditActiveSeconds != 12 {
		t.Fatalf("time to first edit wrong: %+v", st.Timing)
	}
	ok, err := s.Revert(2)
	if err != nil || !ok {
		t.Fatal("revert failed")
	}
	if ok, _ := s.Revert(2); ok {
		t.Fatal("reverting twice should report nothing to revert")
	}
}

func TestValidation(t *testing.T) {
	s, _ := fixture(t)
	bad := []Target{
		words(3, 2), words(-1, 0), words(0, 11),
		{Kind: "segment", Index: ip(0)}, // has word timings
		{Kind: "segment", Index: ip(9)},
		{Kind: "gap", Index: ip(2)},
		{Kind: "sentence"},
		{Kind: "words"},
	}
	for _, target := range bad {
		if _, err := s.Correct(target, "x", false); err == nil {
			t.Errorf("accepted %+v", target)
		} else if _, ok := err.(*ValidationError); !ok {
			t.Errorf("%+v: want a ValidationError, got %v", target, err)
		}
	}
	if _, err := s.Correct(Target{Kind: "segment", Index: ip(2)}, "typed text", false); err != nil {
		t.Fatalf("segment without words should be correctable: %v", err)
	}
	if _, err := s.Correct(words(0, 0), "", true); err == nil {
		t.Fatal("empty glossary term accepted")
	}
}

func TestGlossaryOnlyWhenAskedAndNoDuplicates(t *testing.T) {
	s, dir := fixture(t)
	s.Correct(words(5, 5), "CHEMSA", false)
	b, _ := os.ReadFile(filepath.Join(dir, "course.txt"))
	if strings.Contains(string(b), "CHEMSA") {
		t.Fatal("term added without being asked")
	}
	r, err := s.Correct(words(5, 5), "CHEMSA", true)
	if err != nil || !r.Correction.AddedToGlossary {
		t.Fatalf("term not added: %v %+v", err, r)
	}
	b, _ = os.ReadFile(filepath.Join(dir, "course.txt"))
	if string(b) != "# course terms\nLegon\nCHEMSA\n" {
		t.Fatalf("glossary file wrong: %q", b)
	}
	r, _ = s.Correct(words(9, 9), "legon", true)
	if r.Correction.AddedToGlossary {
		t.Fatal("an existing term (any case) was added again")
	}
	l, _ := s.ReadLog()
	if len(l.GlossaryAdded) != 1 || l.GlossaryAdded[0].Term != "CHEMSA" {
		t.Fatalf("glossary log wrong: %+v", l.GlossaryAdded)
	}
	noGloss, _ := Open(s.TranscriptPath, "", "", "")
	if _, err := noGloss.Correct(words(0, 0), "Hi", true); err == nil {
		t.Fatal("adding to a glossary with none chosen should fail")
	}
}

func TestActivityIsClamped(t *testing.T) {
	s, _ := fixture(t)
	s.RecordActivity(500, 900) // bogus report
	tm, _ := s.RecordActivity(-3, 2)
	if tm.ActiveSeconds != 30 || tm.ListeningSeconds != 30 {
		t.Fatalf("activity not clamped: %+v", tm)
	}
}

func TestGapsAndSpeakers(t *testing.T) {
	s, _ := fixture(t)
	s.Correct(Target{Kind: "gap", Index: ip(0)}, "they said hello", false)
	s.Correct(Target{Kind: "gap", Index: ip(1)}, "", false)
	st, _ := s.State()
	g := st.GapSummary
	if g.SkippedStretches != 2 || g.SpeechConfirmed != 1 || g.NoSpeech != 1 || g.NotYetReviewed != 0 || g.ConfirmedSpeechS != 3 {
		t.Fatalf("gap summary wrong: %+v", g)
	}
	if _, err := s.RenameSpeaker("Speaker 9", "x"); err == nil {
		t.Fatal("unknown speaker renamed")
	}
	names, err := s.RenameSpeaker("Speaker 2", "  Ama   Owusu ")
	if err != nil || names["Speaker 2"] != "Ama Owusu" {
		t.Fatalf("rename failed: %v %v", err, names)
	}
	names, _ = s.RenameSpeaker("Speaker 2", "")
	if _, ok := names["Speaker 2"]; ok {
		t.Fatal("empty name should remove the name")
	}
}

func TestSittings(t *testing.T) {
	s, _ := fixture(t)
	s.BeginSitting()
	s.BeginSitting()
	l, _ := s.ReadLog()
	if l.Timing.Sittings != 2 {
		t.Fatalf("sittings = %d, want 2", l.Timing.Sittings)
	}
}

// TestPythonReadsWhatGoWrote runs a review session in Go, then lets the
// Python ReviewSession load the same log: its state() must agree with Go's,
// and its export must apply every correction and speaker name.
func TestPythonReadsWhatGoWrote(t *testing.T) {
	py := os.Getenv("WHISPERPLUS_PYTHON")
	if py == "" {
		py = "python3"
	}
	root, _ := filepath.Abs("../../..")
	check := exec.Command(py, "-c", "import whisperplus.review")
	check.Env = append(os.Environ(), "PYTHONPATH="+root)
	if err := check.Run(); err != nil {
		if os.Getenv("WHISPERPLUS_REQUIRE_PARITY") != "" {
			t.Fatalf("python with whisperplus not available: %v", err)
		}
		t.Skip("python with whisperplus not available")
	}
	// The same session, step by step, in Go here and in Python below
	// (on a separate copy). Overlapping edits, a replaced correction, a
	// revert, gaps, a glossary addition and a speaker name.
	s, dir := fixture(t)
	s.BeginSitting()
	s.RecordActivity(8, 3)
	s.Correct(words(7, 9), "Thank you, Ama", false)
	s.Correct(words(5, 5), "CHEMSA", true)
	s.Correct(words(9, 10), "Ama.", false) // replaces the first
	s.Correct(words(0, 1), "Good evening", false)
	s.Revert(4)
	s.RecordActivity(2.5, 0)
	s.Correct(Target{Kind: "segment", Index: ip(2)}, "a stretch, now typed", false)
	s.Correct(Target{Kind: "gap", Index: ip(0)}, "words the model never heard", false)
	s.Correct(Target{Kind: "gap", Index: ip(1)}, "", false)
	s.RenameSpeaker("Speaker 2", "Kofi")
	goState, _ := s.State()

	pyCopy, _ := fixture(t)
	pyGloss := filepath.Join(filepath.Dir(pyCopy.TranscriptPath), "course.txt")
	script := `
import json, sys
from whisperplus.review import ReviewSession
t, g, t2, g2 = sys.argv[1:5]
p = ReviewSession(t2, None, g2)
p.record_activity(8, 3)
p.correct({"kind": "words", "start": 7, "end": 9}, "Thank you, Ama")
p.correct({"kind": "words", "start": 5, "end": 5}, "CHEMSA", True)
p.correct({"kind": "words", "start": 9, "end": 10}, "Ama.")
p.correct({"kind": "words", "start": 0, "end": 1}, "Good evening")
p.revert(4)
p.record_activity(2.5, 0)
p.correct({"kind": "segment", "index": 2}, "a stretch, now typed")
p.correct({"kind": "gap", "index": 0}, "words the model never heard")
p.correct({"kind": "gap", "index": 1}, "")
p.rename_speaker("Speaker 2", "Kofi")
s = ReviewSession(t, None, g)  # reads the log Go wrote
r = s.reviewed()
print(json.dumps({"state": s.state(), "python_state": p.state(), "text": r.text,
                  "glossary_go": open(g).read(), "glossary_py": open(g2).read(),
                  "speakers": sorted({x.speaker for x in r.segments if x.speaker}),
                  "export": [x.name for x in s.export()]}))
`
	cmd := exec.Command(py, "-c", script, s.TranscriptPath, filepath.Join(dir, "course.txt"),
		pyCopy.TranscriptPath, pyGloss)
	cmd.Env = append(os.Environ(), "PYTHONPATH="+root)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("python failed: %v", err)
	}
	var got struct {
		State       map[string]json.RawMessage `json:"state"`
		PythonState map[string]json.RawMessage `json:"python_state"`
		GlossaryGo  string                     `json:"glossary_go"`
		GlossaryPy  string                     `json:"glossary_py"`
		Text        string                     `json:"text"`
		Speakers    []string                   `json:"speakers"`
		Export      []string                   `json:"export"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("bad python output %s: %v", out, err)
	}
	goJSON, _ := json.Marshal(goState)
	var mine map[string]json.RawMessage
	json.Unmarshal(goJSON, &mine)
	for _, key := range []string{"corrections", "segments", "skipped", "gap_summary", "speaker_names", "status", "duration"} {
		var a, b any
		json.Unmarshal(mine[key], &a)
		json.Unmarshal(got.State[key], &b)
		ab, _ := json.Marshal(a)
		bb, _ := json.Marshal(b)
		if string(ab) != string(bb) {
			t.Errorf("%s differs:\n go: %s\n py: %s", key, ab, bb)
		}
	}
	// Same steps in Python give the same result (ignoring wall-clock times).
	norm := func(raw json.RawMessage) string {
		var v any
		json.Unmarshal(raw, &v)
		if cs, ok := v.([]any); ok {
			for _, c := range cs {
				delete(c.(map[string]any), "saved_at")
			}
		}
		if m, ok := v.(map[string]any); ok {
			delete(m, "sittings")
		}
		b, _ := json.Marshal(v)
		return string(b)
	}
	for _, key := range []string{"corrections", "gap_summary", "speaker_names", "timing", "segments"} {
		if a, b := norm(mine[key]), norm(got.PythonState[key]); a != b {
			t.Errorf("same steps, different %s:\n go: %s\n py: %s", key, a, b)
		}
	}
	if got.GlossaryGo != got.GlossaryPy {
		t.Errorf("glossary files differ:\n go: %q\n py: %q", got.GlossaryGo, got.GlossaryPy)
	}
	// words: Python's state has no confidence; compare the shared fields
	var gw, pw []map[string]any
	json.Unmarshal(mine["words"], &gw)
	json.Unmarshal(got.State["words"], &pw)
	if len(gw) != len(pw) {
		t.Fatalf("word count differs: %d vs %d", len(gw), len(pw))
	}
	for i := range gw {
		delete(gw[i], "confidence")
		a, _ := json.Marshal(gw[i])
		b, _ := json.Marshal(pw[i])
		if string(a) != string(b) {
			t.Errorf("word %d differs: %s vs %s", i, a, b)
		}
	}
	for _, want := range []string{"CHEMSA", "Ama.", "a stretch, now typed", "words the model never heard"} {
		if !strings.Contains(got.Text, want) {
			t.Errorf("reviewed text lacks %q: %s", want, got.Text)
		}
	}
	if strings.Contains(got.Text, "Campsa") {
		t.Error("the corrected word survived in the export")
	}
	if strings.Join(got.Speakers, ",") != "Kofi,Speaker 1" {
		t.Errorf("speaker names not applied in export: %v", got.Speakers)
	}
	if len(got.Export) != 4 {
		t.Errorf("export wrote %v", got.Export)
	}
}
