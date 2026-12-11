// Package review is the Go side of correcting a transcript by ear.
//
// It reads and writes the same <name>.review.json log as the Python
// ReviewSession (whisperplus/review.py), with the same rules, so the Python
// export (reviewed .json/.txt/.srt/.vtt) applies exactly what was saved
// here. The interactive operations (state, correct, revert, activity time,
// speaker names) run in Go because they must answer in milliseconds; the
// export runs in Python because that is where the subtitle writers live.
// parity_test.go checks the two sides agree.
//
// The original transcript JSON is never modified.
package review

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// MaxActivityReport mirrors MAX_ACTIVITY_REPORT_S: the page reports every
// few seconds, so a larger report is bogus and is clamped.
const MaxActivityReport = 30.0

// ---------------------------------------------------------------- transcript

// Word is one recognised word.
type Word struct {
	Start            float64  `json:"start"`
	End              float64  `json:"end"`
	Text             string   `json:"text"`
	Speaker          *string  `json:"speaker"`
	Approx           bool     `json:"approx"`
	Confidence       *float64 `json:"confidence"`
	ConfidenceSource *string  `json:"confidence_source"`
}

// Segment is roughly a sentence by one speaker.
type Segment struct {
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Text    string  `json:"text"`
	Speaker *string `json:"speaker"`
	Words   []Word  `json:"words"`
	Approx  bool    `json:"approx"`
	RawText *string `json:"raw_text"`
}

// Gap is a stretch left out of the model's input that may hold speech.
type Gap struct {
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Seconds float64 `json:"seconds"`
}

// Transcript is the pipeline's JSON output, as far as review needs it.
type Transcript struct {
	Source   string    `json:"source"`
	Model    string    `json:"model"`
	Duration float64   `json:"duration"`
	Status   string    `json:"status"`
	Segments []Segment `json:"segments"`
	Words    []Word    `json:"words"`
	Skipped  []Gap     `json:"skipped"`
	Warnings []string  `json:"warnings"`

	// segWords[i] are the indices in Words of segment i's words, linked
	// the way load_transcript links them (in order, by start and text).
	segWords [][]int
}

// LoadTranscript reads a transcript and links each segment's word copies
// back to the transcript's own words.
func LoadTranscript(path string) (*Transcript, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var t Transcript
	if err := json.Unmarshal(b, &t); err != nil {
		return nil, fmt.Errorf("transcript is unreadable: %w", err)
	}
	if t.Status == "" {
		t.Status = "ok"
	}
	j := 0
	t.segWords = make([][]int, len(t.Segments))
	for i, s := range t.Segments {
		linked := []int{}
		for _, x := range s.Words {
			k := j
			for k < len(t.Words) && !(t.Words[k].Start == x.Start && t.Words[k].Text == x.Text) {
				k++
			}
			if k < len(t.Words) {
				linked = append(linked, k)
				j = k + 1
			}
		}
		t.segWords[i] = linked
	}
	return &t, nil
}

var noSpace = regexp.MustCompile(`[\x{3040}-\x{30ff}\x{3400}-\x{9fff}\x{ac00}-\x{d7af}\x{0e00}-\x{0e7f}]`)

// JoinWords mirrors segment.join_words: spaces between tokens, but none
// before punctuation, after an opening bracket or apostrophe, or between
// characters of languages written without spaces.
func JoinWords(words []Word) string {
	var out strings.Builder
	for _, w := range words {
		t := strings.TrimSpace(w.Text)
		if t == "" {
			continue
		}
		s := out.String()
		first, _ := utf8.DecodeRuneInString(t)
		last, _ := utf8.DecodeLastRuneInString(s)
		if s != "" && !strings.ContainsRune(",.?!;:%)'", first) &&
			!strings.HasSuffix(s, "(") && !strings.HasSuffix(s, "'") &&
			!(noSpace.MatchString(string(first)) && noSpace.MatchString(string(last))) {
			out.WriteByte(' ')
		}
		out.WriteString(t)
	}
	return out.String()
}

// ---------------------------------------------------------------- log

// Target is what a correction replaces: a run of words, a segment the model
// gave no word timings for, or a skipped stretch.
type Target struct {
	Kind  string `json:"kind"`
	Start *int   `json:"start,omitempty"`
	End   *int   `json:"end,omitempty"`
	Index *int   `json:"index,omitempty"`
}

// Correction is one saved change.
type Correction struct {
	ID                  int     `json:"id"`
	Target              Target  `json:"target"`
	Original            string  `json:"original"`
	Edited              string  `json:"edited"`
	SavedAt             string  `json:"saved_at"`
	ActiveSecondsAtSave float64 `json:"active_seconds_at_save"`
	AddedToGlossary     bool    `json:"added_to_glossary"`
}

// Timing is active review time.
type Timing struct {
	ActiveSeconds          float64  `json:"active_seconds"`
	ListeningSeconds       float64  `json:"listening_seconds"`
	FirstEditActiveSeconds *float64 `json:"first_edit_active_seconds"`
	Sittings               int      `json:"sittings"`
}

// GlossaryAdd records a term the reviewer chose to add.
type GlossaryAdd struct {
	Term string `json:"term"`
	At   string `json:"at"`
}

// Log is <name>.review.json.
type Log struct {
	Transcript    string            `json:"transcript"`
	Audio         *string           `json:"audio"`
	Created       string            `json:"created"`
	Updated       string            `json:"updated"`
	Corrections   []Correction      `json:"corrections"`
	GlossaryAdded []GlossaryAdd     `json:"glossary_added"`
	SpeakerNames  map[string]string `json:"speaker_names"`
	Timing        Timing            `json:"timing"`
}

func now() string { return time.Now().UTC().Format("2006-01-02T15:04:05-07:00") }

func round2(x float64) float64 { return math.Round(x*100) / 100 }

// ---------------------------------------------------------------- session

// Session is one transcript under review. It holds no state between
// requests: every operation reads the log, changes it under a file lock,
// and writes it back atomically.
type Session struct {
	TranscriptPath string
	AudioPath      string // may be ""
	GlossaryPath   string // may be ""
	GlossaryName   string
	Stem           string
	LogPath        string
	T              *Transcript
}

// Open loads a transcript for review.
func Open(transcriptPath, audioPath, glossaryPath, glossaryName string) (*Session, error) {
	if !strings.HasSuffix(transcriptPath, ".json") {
		return nil, errors.New("review needs the .json transcript (it has the word timings)")
	}
	t, err := LoadTranscript(transcriptPath)
	if err != nil {
		return nil, err
	}
	stem := strings.TrimSuffix(filepath.Base(transcriptPath), ".json")
	return &Session{
		TranscriptPath: transcriptPath, AudioPath: audioPath, GlossaryPath: glossaryPath,
		GlossaryName: glossaryName, Stem: stem, T: t,
		LogPath: filepath.Join(filepath.Dir(transcriptPath), stem+".review.json"),
	}, nil
}

func (s *Session) newLog() *Log {
	var audio *string
	if s.AudioPath != "" {
		a := s.AudioPath
		audio = &a
	}
	n := now()
	return &Log{Transcript: s.TranscriptPath, Audio: audio, Created: n, Updated: n,
		Corrections: []Correction{}, GlossaryAdded: []GlossaryAdd{}, SpeakerNames: map[string]string{},
		Timing: Timing{Sittings: 1}}
}

// ReadLog returns the saved log, or a fresh one if nothing is saved yet.
func (s *Session) ReadLog() (*Log, error) {
	b, err := os.ReadFile(s.LogPath)
	if errors.Is(err, os.ErrNotExist) {
		return s.newLog(), nil
	}
	if err != nil {
		return nil, err
	}
	var l Log
	if err := json.Unmarshal(b, &l); err != nil {
		return nil, fmt.Errorf("review log is unreadable: %w", err)
	}
	if l.Corrections == nil {
		l.Corrections = []Correction{}
	}
	if l.GlossaryAdded == nil {
		l.GlossaryAdded = []GlossaryAdd{}
	}
	if l.SpeakerNames == nil {
		l.SpeakerNames = map[string]string{}
	}
	return &l, nil
}

func (s *Session) save(l *Log) error {
	l.Updated = now()
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(l); err != nil {
		return err
	}
	return store.AtomicWrite(s.LogPath, bytes.TrimRight(buf.Bytes(), "\n"))
}

// modify runs fn on the log under the file lock and saves it if fn says so.
func (s *Session) modify(fn func(l *Log) (bool, error)) (*Log, error) {
	unlock, err := store.LockFile(s.LogPath + ".lock")
	if err != nil {
		return nil, err
	}
	defer unlock()
	l, err := s.ReadLog()
	if err != nil {
		return nil, err
	}
	changed, err := fn(l)
	if err != nil {
		return nil, err
	}
	if changed {
		if err := s.save(l); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// BeginSitting counts a new sitting (the review page was opened).
func (s *Session) BeginSitting() error {
	_, err := s.modify(func(l *Log) (bool, error) {
		if _, statErr := os.Stat(s.LogPath); statErr == nil {
			l.Timing.Sittings++
		}
		return true, nil
	})
	return err
}

// RecordActivity adds review time the page reported (clamped).
func (s *Session) RecordActivity(active, listening float64) (Timing, error) {
	if math.IsNaN(active) || math.IsInf(active, 0) {
		active = 0
	}
	if math.IsNaN(listening) || math.IsInf(listening, 0) {
		listening = 0
	}
	a := math.Min(math.Max(active, 0), MaxActivityReport)
	lsn := math.Min(math.Max(listening, 0), a)
	l, err := s.modify(func(l *Log) (bool, error) {
		l.Timing.ActiveSeconds = round2(l.Timing.ActiveSeconds + a)
		l.Timing.ListeningSeconds = round2(l.Timing.ListeningSeconds + lsn)
		return true, nil
	})
	if err != nil {
		return Timing{}, err
	}
	return l.Timing, nil
}

// ValidationError is a bad request from the page (HTTP 400).
type ValidationError struct{ Msg string }

func (e *ValidationError) Error() string { return e.Msg }

func bad(format string, a ...any) error { return &ValidationError{fmt.Sprintf(format, a...)} }

func intPtr(i int) *int { return &i }

func (s *Session) validate(t Target) (Target, error) {
	switch t.Kind {
	case "words":
		if t.Start == nil || t.End == nil {
			return t, bad("a word correction needs start and end")
		}
		st, e := *t.Start, *t.End
		if !(0 <= st && st <= e && e < len(s.T.Words)) {
			return t, bad("word range %d-%d is outside the transcript", st, e)
		}
		return Target{Kind: "words", Start: intPtr(st), End: intPtr(e)}, nil
	case "segment":
		if t.Index == nil {
			return t, bad("a segment correction needs an index")
		}
		i := *t.Index
		if !(0 <= i && i < len(s.T.Segments)) {
			return t, bad("segment %d is outside the transcript", i)
		}
		if len(s.T.Segments[i].Words) > 0 {
			return t, bad("this segment has word timings: correct its words instead")
		}
		return Target{Kind: "segment", Index: intPtr(i)}, nil
	case "gap":
		if t.Index == nil {
			return t, bad("a gap correction needs an index")
		}
		i := *t.Index
		if !(0 <= i && i < len(s.T.Skipped)) {
			return t, bad("skipped stretch %d doesn't exist", i)
		}
		return Target{Kind: "gap", Index: intPtr(i)}, nil
	}
	return t, bad("target kind must be 'words', 'segment' or 'gap'")
}

func overlaps(a, b Target) bool {
	if a.Kind != b.Kind {
		return false
	}
	if a.Kind == "segment" || a.Kind == "gap" {
		return *a.Index == *b.Index
	}
	return !(*a.End < *b.Start || *b.End < *a.Start)
}

func (s *Session) originalText(t Target) string {
	switch t.Kind {
	case "words":
		return JoinWords(s.T.Words[*t.Start : *t.End+1])
	case "gap":
		return ""
	}
	return s.T.Segments[*t.Index].Text
}

func (s *Session) when(t Target) float64 {
	switch t.Kind {
	case "words":
		return s.T.Words[*t.Start].Start
	case "gap":
		return s.T.Skipped[*t.Index].Start
	}
	return s.T.Segments[*t.Index].Start
}

// CorrectResult is what Correct returns.
type CorrectResult struct {
	Correction Correction `json:"correction"`
	Replaced   int        `json:"replaced"`
}

// Correct saves a correction, replacing any earlier one it overlaps.
// Adding to the glossary happens only when asked for, and needs a glossary.
func (s *Session) Correct(target Target, edited string, addToGlossary bool) (*CorrectResult, error) {
	t, err := s.validate(target)
	if err != nil {
		return nil, err
	}
	edited = strings.Join(strings.Fields(edited), " ")
	original := s.originalText(t)
	if addToGlossary && edited == "" {
		return nil, bad("can't add an empty correction to the glossary")
	}
	if addToGlossary && s.GlossaryPath == "" {
		return nil, bad("no glossary chosen: pick one to add terms to")
	}
	var res CorrectResult
	_, err = s.modify(func(l *Log) (bool, error) {
		maxID := 0
		kept := make([]Correction, 0, len(l.Corrections)+1)
		for _, c := range l.Corrections {
			if c.ID > maxID {
				maxID = c.ID
			}
			if !overlaps(c.Target, t) {
				kept = append(kept, c)
			}
		}
		res.Replaced = len(l.Corrections) - len(kept)
		if l.Timing.FirstEditActiveSeconds == nil {
			v := l.Timing.ActiveSeconds
			l.Timing.FirstEditActiveSeconds = &v
		}
		entry := Correction{ID: maxID + 1, Target: t, Original: original, Edited: edited,
			SavedAt: now(), ActiveSecondsAtSave: l.Timing.ActiveSeconds}
		if addToGlossary {
			added, err := s.addToGlossary(l, edited)
			if err != nil {
				return false, err
			}
			entry.AddedToGlossary = added
		}
		kept = append(kept, entry)
		sort.SliceStable(kept, func(a, b int) bool { return s.when(kept[a].Target) < s.when(kept[b].Target) })
		l.Corrections = kept
		res.Correction = entry
		return true, nil
	})
	if err != nil {
		return nil, err
	}
	return &res, nil
}

// LoadTerms mirrors vocab.load: one term per line, blanks and # comments skipped.
func LoadTerms(path string) ([]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, line := range strings.Split(strings.ReplaceAll(string(b), "\r\n", "\n"), "\n") {
		t := strings.TrimSpace(line)
		if t != "" && !strings.HasPrefix(t, "#") {
			out = append(out, t)
		}
	}
	return out, nil
}

func (s *Session) addToGlossary(l *Log, term string) (bool, error) {
	unlock, err := store.LockFile(s.GlossaryPath + ".lock")
	if err != nil {
		return false, err
	}
	defer unlock()
	existing, err := LoadTerms(s.GlossaryPath)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return false, err
	}
	for _, e := range existing {
		if strings.EqualFold(e, term) {
			return false, nil
		}
	}
	text, _ := os.ReadFile(s.GlossaryPath)
	sep := ""
	if len(text) > 0 && !bytes.HasSuffix(text, []byte("\n")) {
		sep = "\n"
	}
	data := append(append([]byte{}, text...), []byte(sep+term+"\n")...)
	if err := store.AtomicWrite(s.GlossaryPath, data); err != nil {
		return false, err
	}
	l.GlossaryAdded = append(l.GlossaryAdded, GlossaryAdd{Term: term, At: now()})
	return true, nil
}

// Revert removes a correction. ok is false if there was no such correction.
func (s *Session) Revert(id int) (bool, error) {
	ok := false
	_, err := s.modify(func(l *Log) (bool, error) {
		kept := l.Corrections[:0:0]
		for _, c := range l.Corrections {
			if c.ID != id {
				kept = append(kept, c)
			}
		}
		ok = len(kept) != len(l.Corrections)
		l.Corrections = kept
		return ok, nil
	})
	return ok, err
}

// speakers is every diarizer label in the transcript.
func (s *Session) speakers() map[string]bool {
	out := map[string]bool{}
	for _, w := range s.T.Words {
		if w.Speaker != nil {
			out[*w.Speaker] = true
		}
	}
	for _, g := range s.T.Segments {
		if g.Speaker != nil {
			out[*g.Speaker] = true
		}
	}
	return out
}

// RenameSpeaker names a diarizer label; an empty name removes the name.
func (s *Session) RenameSpeaker(label, name string) (map[string]string, error) {
	name = strings.Join(strings.Fields(name), " ")
	if label == "" || !s.speakers()[label] {
		return nil, bad("no speaker labelled '%s' in this transcript", label)
	}
	if utf8.RuneCountInString(name) > 80 {
		return nil, bad("speaker name is too long (80 characters at most)")
	}
	l, err := s.modify(func(l *Log) (bool, error) {
		if name != "" && name != label {
			l.SpeakerNames[label] = name
		} else {
			delete(l.SpeakerNames, label)
		}
		return true, nil
	})
	if err != nil {
		return nil, err
	}
	return l.SpeakerNames, nil
}

// GapSummary mirrors ReviewSession.gap_summary.
type GapSummary struct {
	SkippedStretches int     `json:"skipped_stretches"`
	SpeechConfirmed  int     `json:"speech_confirmed"`
	NoSpeech         int     `json:"no_speech"`
	NotYetReviewed   int     `json:"not_yet_reviewed"`
	ConfirmedSpeechS float64 `json:"total_gap_time_containing_confirmed_speech_s"`
}

func (s *Session) gapSummary(l *Log) GapSummary {
	decided := map[int]bool{}
	for _, c := range l.Corrections {
		if c.Target.Kind == "gap" && c.Target.Index != nil {
			decided[*c.Target.Index] = c.Edited != ""
		}
	}
	g := GapSummary{SkippedStretches: len(s.T.Skipped)}
	total := 0.0
	for i, has := range decided {
		if i >= len(s.T.Skipped) {
			continue
		}
		if has {
			g.SpeechConfirmed++
			total += s.T.Skipped[i].Seconds
		} else {
			g.NoSpeech++
		}
	}
	for i := range s.T.Skipped {
		if _, ok := decided[i]; !ok {
			g.NotYetReviewed++
		}
	}
	g.ConfirmedSpeechS = round2(total)
	return g
}

// ---------------------------------------------------------------- state

// StateWord is a word as the page needs it.
type StateWord struct {
	Start      float64  `json:"start"`
	End        float64  `json:"end"`
	Text       string   `json:"text"`
	Speaker    *string  `json:"speaker"`
	Approx     bool     `json:"approx"`
	Confidence *float64 `json:"confidence"`
}

// StateSegment is a segment as the page needs it.
type StateSegment struct {
	Index       int     `json:"index"`
	Start       float64 `json:"start"`
	End         float64 `json:"end"`
	Speaker     *string `json:"speaker"`
	Text        string  `json:"text"`
	Approx      bool    `json:"approx"`
	WordIndices []int   `json:"word_indices"`
}

// State is everything the review page shows. Its keys match
// ReviewSession.state(); confidence and warnings are additions.
type State struct {
	Name         string            `json:"name"`
	Source       string            `json:"source"`
	Status       string            `json:"status"`
	Duration     float64           `json:"duration"`
	Model        string            `json:"model"`
	HasAudio     bool              `json:"has_audio"`
	Glossary     *string           `json:"glossary"`
	Words        []StateWord       `json:"words"`
	Segments     []StateSegment    `json:"segments"`
	Skipped      []Gap             `json:"skipped"`
	GapSummary   GapSummary        `json:"gap_summary"`
	Corrections  []Correction      `json:"corrections"`
	Timing       Timing            `json:"timing"`
	SpeakerNames map[string]string `json:"speaker_names"`
	Warnings     []string          `json:"warnings"`
}

// State reads the log and builds the page state.
func (s *Session) State() (*State, error) {
	l, err := s.ReadLog()
	if err != nil {
		return nil, err
	}
	t := s.T
	st := &State{
		Name: s.Stem, Source: t.Source, Status: t.Status, Duration: t.Duration, Model: t.Model,
		HasAudio: s.AudioPath != "", Words: make([]StateWord, len(t.Words)),
		Segments: make([]StateSegment, len(t.Segments)), Skipped: t.Skipped,
		GapSummary: s.gapSummary(l), Corrections: l.Corrections, Timing: l.Timing,
		SpeakerNames: l.SpeakerNames, Warnings: t.Warnings,
	}
	if st.Skipped == nil {
		st.Skipped = []Gap{}
	}
	if st.Warnings == nil {
		st.Warnings = []string{}
	}
	if s.GlossaryName != "" {
		g := s.GlossaryName
		st.Glossary = &g
	}
	for i, w := range t.Words {
		st.Words[i] = StateWord{Start: w.Start, End: w.End, Text: w.Text, Speaker: w.Speaker,
			Approx: w.Approx, Confidence: w.Confidence}
	}
	for i, g := range t.Segments {
		st.Segments[i] = StateSegment{Index: i, Start: g.Start, End: g.End, Speaker: g.Speaker,
			Text: g.Text, Approx: g.Approx, WordIndices: s.T.segWords[i]}
	}
	return st, nil
}
