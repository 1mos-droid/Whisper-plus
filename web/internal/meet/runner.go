package meet

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/llm"
	"github.com/1mos-droid/whisper-plus/web/internal/review"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// Tunables (tests shorten them).
var (
	TickInterval = 300 * time.Millisecond
	// Live notes: written once this much new speech has been transcribed,
	// and no more often than every NotesEvery.
	NotesEvery    = 150 * time.Second
	NotesMinWords = 120
	// The live transcriber is stopped this long after the last meeting ends.
	LiveIdle = 2 * time.Minute
	// A meeting left "live" with no audio this long is ended automatically
	// (the browser tab was closed and never came back).
	Abandon = 6 * time.Hour
)

// CommandHook, when set, replaces the live transcriber's command (tests).
var CommandHook func(meetingsDir string) (string, []string, []string)

// NewLLM makes the note writer (tests replace it with a fake server's client).
var NewLLM = func(st *store.Store) (*llm.Client, string) {
	cfg := llm.Load(st)
	if p := cfg.Problem(); p != "" {
		return nil, p
	}
	return llm.New(cfg), ""
}

var (
	ensureMu sync.Mutex
	started  = map[string]*Runner{}
)

// Ensure starts this process's meeting runner for the store, once. As with
// the job runner, only the process holding meetings.lock does the work.
func Ensure(st *store.Store) {
	ensureMu.Lock()
	defer ensureMu.Unlock()
	if started[st.Root] != nil {
		return
	}
	r := &Runner{st: st, stop: make(chan struct{}), done: make(chan struct{}), busy: map[string]bool{}}
	started[st.Root] = r
	go r.loop()
}

// Shutdown stops this process's meeting runner (tests, server exit).
func Shutdown(st *store.Store, timeout time.Duration) bool {
	ensureMu.Lock()
	r := started[st.Root]
	delete(started, st.Root)
	ensureMu.Unlock()
	if r == nil {
		return true
	}
	close(r.stop)
	select {
	case <-r.done:
	case <-time.After(timeout):
		return false
	}
	r.wg.Wait()
	return true
}

// AnyLive reports whether a meeting is being recorded right now.
func AnyLive(st *store.Store) bool {
	ms, _ := List(st)
	for _, m := range ms {
		if m.Status == StatusLive && !m.Paused {
			return true
		}
	}
	return false
}

// Runner keeps the live transcriber running and finishes ended meetings.
type Runner struct {
	st   *store.Store
	stop chan struct{}
	done chan struct{}
	wg   sync.WaitGroup

	proc      *engine.Process
	procFails int
	nextStart time.Time
	idleSince time.Time
	logf      io.WriteCloser

	mu   sync.Mutex
	busy map[string]bool // meeting id + ":" + task, for work running in the background
}

func (r *Runner) stopping() bool {
	select {
	case <-r.stop:
		return true
	default:
		return false
	}
}

func (r *Runner) loop() {
	runtime.LockOSThread() // see engine.Runner.loop: Pdeathsig follows the thread
	defer close(r.done)
	lock := filepath.Join(r.st.Root, "meetings.lock")
	for {
		unlock, ok, err := store.TryLockFile(lock)
		if err == nil && ok {
			defer unlock()
			break
		}
		select {
		case <-r.stop:
			return
		case <-time.After(2 * time.Second):
		}
	}
	_ = os.MkdirAll(Root(r.st), 0o755)
	if f, err := os.OpenFile(filepath.Join(r.st.Root, "live.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
		r.logf = f
		defer f.Close()
	}
	defer func() {
		if r.proc != nil {
			r.proc.Kill()
		}
	}()
	for !r.stopping() {
		r.tick()
		select {
		case <-r.stop:
			return
		case <-time.After(TickInterval):
		}
	}
}

// claim marks background work as running; false if it already is.
func (r *Runner) claim(key string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.busy[key] {
		return false
	}
	r.busy[key] = true
	return true
}

func (r *Runner) release(key string) {
	r.mu.Lock()
	delete(r.busy, key)
	r.mu.Unlock()
}

func (r *Runner) background(key string, fn func()) {
	if !r.claim(key) {
		return
	}
	r.wg.Add(1)
	go func() {
		defer r.wg.Done()
		defer r.release(key)
		fn()
	}()
}

func (r *Runner) tick() {
	ms, err := List(r.st)
	if err != nil {
		return
	}
	needLive := false
	for _, m := range ms {
		switch m.Status {
		case StatusLive:
			needLive = true
			r.checkAbandoned(m)
			r.maybeLiveNotes(m)
		case StatusFinishing:
			// Finish once the transcriber has written the last words, or
			// when it can't (it failed on this meeting, or keeps crashing):
			// the notes are then written from the text that exists.
			if LiveDone(r.st, m.ID) || r.liveFailed(m) {
				id := m.ID
				r.background(id+":finish", func() { r.finish(id) })
			} else {
				needLive = true
			}
		case StatusDone:
			r.maybeFullSummary(m)
		}
		if s, ok := ReadStatus(r.st, m.ID); ok && s.State == "error" && m.Error != s.Error && m.Status != StatusDone {
			msg := s.Error
			_, _ = Update(r.st, m.ID, func(m *Meeting) error { m.Error = msg; return nil })
		}
	}
	r.superviseLive(needLive)
}

// ---------------------------------------------------------------- live transcriber

func (r *Runner) liveFailed(m *Meeting) bool {
	if s, ok := ReadStatus(r.st, m.ID); ok && s.State == "error" {
		return true
	}
	return r.procFails >= 3
}

func (r *Runner) superviseLive(need bool) {
	alive := r.proc != nil && r.proc.Alive()
	if !alive && r.proc != nil {
		// it exited: crashed, or stopped itself after being idle
		tail := r.proc.StderrTail(800)
		r.proc = nil
		if need {
			r.procFails++
			r.nextStart = time.Now().Add(time.Duration(min(r.procFails, 5)) * 2 * time.Second)
			if r.procFails >= 3 {
				r.flagLive("The live transcriber keeps stopping: " + lastLine(tail))
			}
		}
	}
	if need {
		r.idleSince = time.Time{}
		if r.proc == nil && time.Now().After(r.nextStart) {
			p, err := r.startLive()
			if err != nil {
				r.procFails++
				r.nextStart = time.Now().Add(time.Duration(min(r.procFails, 5)) * 3 * time.Second)
				if r.procFails >= 2 {
					r.flagLive(err.Error())
				}
				return
			}
			r.proc = p
			go func() { // drain its events so it never blocks on a full pipe
				for ev := range p.Events() {
					if ev.Event == "error" && r.logf != nil {
						fmt.Fprintf(r.logf, "live: %s\n", ev.Message)
					}
				}
			}()
		}
		return
	}
	if r.proc != nil {
		if r.idleSince.IsZero() {
			r.idleSince = time.Now()
		} else if time.Since(r.idleSince) > LiveIdle {
			r.proc.Close()
			r.proc = nil
			r.procFails = 0
		}
	}
}

func (r *Runner) startLive() (*engine.Process, error) {
	dir := Root(r.st)
	py, args, env := engine.PythonModule("whisperplus.live", "--meetings", dir)
	if CommandHook != nil {
		py, args, env = CommandHook(dir)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	var w io.Writer
	if r.logf != nil {
		w = r.logf
	}
	return engine.Start(ctx, w, py, args, env)
}

// flagLive shows a problem on every meeting waiting for live text.
func (r *Runner) flagLive(msg string) {
	ms, _ := List(r.st)
	for _, m := range ms {
		if (m.Status == StatusLive || m.Status == StatusFinishing) && m.Error != msg {
			_, _ = Update(r.st, m.ID, func(m *Meeting) error { m.Error = msg; return nil })
		}
	}
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	if len(lines) == 0 {
		return "no error message"
	}
	return lines[len(lines)-1]
}

func (r *Runner) checkAbandoned(m *Meeting) {
	fi, err := os.Stat(PCMPath(r.st, m.ID))
	if err != nil {
		return
	}
	last := fi.ModTime()
	if m.UpdatedAt.After(last) {
		last = m.UpdatedAt
	}
	if time.Since(last) > Abandon {
		_ = End(r.st, m.ID)
	}
}

// End stops recording: the transcriber finishes the last words, then the
// runner writes the audio file, the notes and the full transcript.
func End(st *store.Store, id string) error {
	_, err := Update(st, id, func(m *Meeting) error {
		if m.Status != StatusLive {
			return nil
		}
		now := time.Now().UTC()
		m.Status, m.EndedAt, m.Paused = StatusFinishing, &now, false
		m.SummaryState, m.SummaryDetail = "waiting", "Writing down the last words"
		return nil
	})
	if err != nil {
		return err
	}
	return RequestStop(st, id)
}

// ---------------------------------------------------------------- notes

// LiveNotes are the notes written while a meeting is still going.
type LiveNotes struct {
	Parts []LivePart `json:"parts"`
	Error string     `json:"error,omitempty"`
}

// LivePart covers live segments FromID..ToID (inclusive).
type LivePart struct {
	FromID  int          `json:"from_id"`
	ToID    int          `json:"to_id"`
	Summary *llm.Summary `json:"summary"`
	At      time.Time    `json:"at"`
}

func liveNotesPath(st *store.Store, id string) string {
	return filepath.Join(Dir(st, id), "live_notes.json")
}

// ReadLiveNotes reads the notes written so far.
func ReadLiveNotes(st *store.Store, id string) LiveNotes {
	var n LiveNotes
	if b, err := os.ReadFile(liveNotesPath(st, id)); err == nil {
		_ = json.Unmarshal(b, &n)
	}
	return n
}

// ReadSummary reads the final notes (nil if not written yet).
func ReadSummary(st *store.Store, id string) *llm.Summary {
	b, err := os.ReadFile(SummaryPath(st, id))
	if err != nil {
		return nil
	}
	var s llm.Summary
	if json.Unmarshal(b, &s) != nil {
		return nil
	}
	return &s
}

func linesOf(segs []Segment) []llm.Line {
	out := make([]llm.Line, 0, len(segs))
	for _, s := range segs {
		out = append(out, llm.Line{At: s.Start, Speaker: s.Speaker, Text: s.Text})
	}
	return out
}

func notesOf(m *Meeting) []llm.NoteIn {
	out := make([]llm.NoteIn, 0, len(m.Notes))
	for _, n := range m.Notes {
		out = append(out, llm.NoteIn{At: n.At, Kind: n.Kind, Text: n.Text})
	}
	return out
}

func wordCount(segs []Segment) int {
	n := 0
	for _, s := range segs {
		n += len(strings.Fields(s.Text))
	}
	return n
}

func (r *Runner) maybeLiveNotes(m *Meeting) {
	key := m.ID + ":notes"
	r.mu.Lock()
	running := r.busy[key]
	r.mu.Unlock()
	if running {
		return
	}
	notes := ReadLiveNotes(r.st, m.ID)
	last := -1
	var lastAt time.Time
	if n := len(notes.Parts); n > 0 {
		last, lastAt = notes.Parts[n-1].ToID, notes.Parts[n-1].At
	}
	if !lastAt.IsZero() && time.Since(lastAt) < NotesEvery {
		return
	}
	segs, _, err := ReadSegments(r.st, m.ID, 0)
	if err != nil {
		return
	}
	var fresh []Segment
	for _, s := range segs {
		if s.ID > last {
			fresh = append(fresh, s)
		}
	}
	if wordCount(fresh) < NotesMinWords {
		return
	}
	if lastAt.IsZero() && time.Since(m.CreatedAt) < NotesEvery && wordCount(fresh) < 3*NotesMinWords {
		return
	}
	c, problem := NewLLM(r.st)
	if c == nil || !llm.Load(r.st).LiveNotesOn() {
		_ = problem
		return
	}
	id, title := m.ID, m.Title
	meetingNotes := notesOf(m)
	r.background(key, func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		s, err := c.SummarizeWindow(ctx, title, linesOf(fresh), meetingNotes)
		cur := ReadLiveNotes(r.st, id)
		if err != nil {
			cur.Error = err.Error()
		} else {
			cur.Error = ""
			cur.Parts = append(cur.Parts, LivePart{FromID: fresh[0].ID, ToID: fresh[len(fresh)-1].ID, Summary: s, At: time.Now().UTC()})
		}
		if b, err := json.MarshalIndent(cur, "", "  "); err == nil {
			_ = store.AtomicWrite(liveNotesPath(r.st, id), b)
			r.st.Touch()
		}
		if err != nil {
			log.Printf("whisperplus: live notes for %s: %v", id, err)
			time.Sleep(min(NotesEvery, 30*time.Second)) // keep the slot busy a while before retrying
		}
	})
}

// finish runs once the live transcriber has written the last words.
func (r *Runner) finish(id string) {
	m, err := Get(r.st, id)
	if err != nil || m.Status != StatusFinishing {
		return
	}
	if !LiveDone(r.st, id) { // the transcriber gave up: mark it so it never picks this up again
		_ = store.AtomicWrite(filepath.Join(LiveDir(r.st, id), "done"), []byte("gave up"))
	}
	// 1. a playable copy of the recording
	if _, err := WriteWAV(r.st, m); err != nil {
		_, _ = Update(r.st, id, func(m *Meeting) error { m.Error = "could not save the audio file: " + err.Error(); return nil })
	}
	// 2. the full transcription with speaker labels, in the normal job queue
	if m.JobID == "" && Size(r.st, id) > 0 {
		if jid, err := r.queueFullRun(m); err == nil {
			m, _ = Update(r.st, id, func(m *Meeting) error { m.JobID = jid; return nil })
		} else {
			log.Printf("whisperplus: queueing the full transcript of %s: %v", id, err)
		}
	}
	// 3. the notes, from the live transcript (ready in seconds; the full
	//    transcript rewrites them later with speaker labels)
	r.summarize(id, "live")
	_, _ = Update(r.st, id, func(m *Meeting) error {
		m.Status = StatusDone
		return nil
	})
}

func (r *Runner) queueFullRun(m *Meeting) (string, error) {
	jid := store.NewID()
	name := store.SafeFileName(m.Title) + ".wav"
	if err := os.MkdirAll(r.st.SourceDir(jid), 0o755); err != nil {
		return "", err
	}
	dst := filepath.Join(r.st.SourceDir(jid), name)
	if err := os.Link(WAVPath(r.st, m.ID), dst); err != nil {
		if err := copyFile(WAVPath(r.st, m.ID), dst); err != nil {
			os.RemoveAll(r.st.JobDir(jid))
			return "", err
		}
	}
	fi, _ := os.Stat(dst)
	var size int64
	if fi != nil {
		size = fi.Size()
	}
	model := m.Model
	if model == "" {
		model = DefaultModel
	}
	j := &store.Job{ID: jid, Title: m.Title, FileName: name, Stem: store.Stem(name), Size: size,
		Settings: store.Settings{Model: model, Language: m.Language, Diarize: true, Glossary: m.Glossary,
			Formats: append([]string(nil), engine.Formats...)},
		Status:   store.StatusQueued,
		Progress: store.Progress{Stage: "queued", Detail: "Waiting to start"}}
	if err := r.st.Create(j); err != nil {
		os.RemoveAll(r.st.JobDir(jid))
		return "", err
	}
	if err := r.st.Enqueue(jid); err != nil {
		return "", err
	}
	engine.Ensure(r.st)
	return jid, nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// maybeFullSummary rewrites the notes from the full transcript once it is
// ready (it has speaker labels and the names you gave them).
func (r *Runner) maybeFullSummary(m *Meeting) {
	if m.JobID == "" || m.SummarySource == "full" || m.SummaryState == "running" || m.SummaryState == "off" {
		return
	}
	if m.FullTried {
		return
	}
	j, err := r.st.Get(m.JobID)
	if err != nil || j.Status != store.StatusDone {
		return
	}
	id := m.ID
	r.background(id+":summary", func() { r.summarize(id, "full") })
}

// FullSegments is the full transcript of a meeting's job as meeting
// segments, with the speaker names given in the transcript desk.
func FullSegments(st *store.Store, jobID string) ([]Segment, error) {
	j, err := st.Get(jobID)
	if err != nil {
		return nil, err
	}
	if j.Status != store.StatusDone {
		return nil, errors.New("the full transcript isn't ready")
	}
	t, err := review.LoadTranscript(st.TranscriptPath(j))
	if err != nil {
		return nil, err
	}
	names := speakerNames(st, j)
	out := make([]Segment, 0, len(t.Segments))
	for i, s := range t.Segments {
		who := ""
		if s.Speaker != nil {
			who = *s.Speaker
			if n := names[who]; n != "" {
				who = n
			}
		}
		out = append(out, Segment{ID: i, Start: s.Start, End: s.End, Text: s.Text, Speaker: who, Approx: s.Approx})
	}
	return out, nil
}

func speakerNames(st *store.Store, j *store.Job) map[string]string {
	names := map[string]string{}
	if b, err := os.ReadFile(filepath.Join(st.OutDir(j.ID), j.Stem+".review.json")); err == nil {
		var l struct {
			SpeakerNames map[string]string `json:"speaker_names"`
		}
		if json.Unmarshal(b, &l) == nil && l.SpeakerNames != nil {
			names = l.SpeakerNames
		}
	}
	return names
}

// FullLines reads the full transcript of a meeting's job, with speaker names.
func FullLines(st *store.Store, jobID string) ([]llm.Line, error) {
	j, err := st.Get(jobID)
	if err != nil {
		return nil, err
	}
	t, err := review.LoadTranscript(st.TranscriptPath(j))
	if err != nil {
		return nil, err
	}
	names := map[string]string{}
	if b, err := os.ReadFile(filepath.Join(st.OutDir(j.ID), j.Stem+".review.json")); err == nil {
		var l struct {
			SpeakerNames map[string]string `json:"speaker_names"`
		}
		if json.Unmarshal(b, &l) == nil {
			names = l.SpeakerNames
		}
	}
	out := make([]llm.Line, 0, len(t.Segments))
	for _, s := range t.Segments {
		who := ""
		if s.Speaker != nil {
			who = *s.Speaker
			if n := names[who]; n != "" {
				who = n
			}
		}
		out = append(out, llm.Line{At: s.Start, Speaker: who, Text: s.Text})
	}
	return out, nil
}

// Summarize writes the meeting's notes now (also used by "Rewrite notes").
// source is "live" (the live transcript) or "full" (the full transcript, if ready).
func (r *Runner) summarize(id, source string) {
	m, err := Get(r.st, id)
	if err != nil {
		return
	}
	c, problem := NewLLM(r.st)
	if c == nil {
		_, _ = Update(r.st, id, func(m *Meeting) error {
			m.SummaryState, m.SummaryDetail = "off", problem
			return nil
		})
		return
	}
	setDetail := func(d string) {
		_, _ = Update(r.st, id, func(m *Meeting) error { m.SummaryState, m.SummaryDetail = "running", d; return nil })
	}
	c.Wait = func(d time.Duration, _ string) {
		setDetail(fmt.Sprintf("Waiting %d s for the model's rate limit", int(d.Seconds()+0.5)))
	}
	setDetail("Starting")

	var lines []llm.Line
	var prior []*llm.Summary
	duration := Seconds(m, Size(r.st, id))
	if source == "full" && m.JobID != "" {
		lines, err = FullLines(r.st, m.JobID)
		if err != nil {
			source = "live"
		}
	} else {
		source = "live"
	}
	if source == "live" {
		segs, _, _ := ReadSegments(r.st, id, 0)
		lines = linesOf(segs)
		// A long meeting reuses the notes written while it ran, and reads
		// only what came after them.
		if len(llm.Split(lines, c.Cfg.ChunkChars)) > 1 {
			notes := ReadLiveNotes(r.st, id)
			next := 0
			for _, p := range notes.Parts {
				if p.FromID != next || p.Summary == nil {
					break
				}
				prior = append(prior, p.Summary)
				next = p.ToID + 1
			}
			var rest []Segment
			for _, s := range segs {
				if s.ID >= next {
					rest = append(rest, s)
				}
			}
			lines = linesOf(rest)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	s, err := c.SummarizeAfter(ctx, llm.Input{Title: m.Title, Lines: lines, Notes: notesOf(m), Duration: duration},
		prior, func(d string) { setDetail(d) })
	if err != nil {
		msg := err.Error()
		_, _ = Update(r.st, id, func(m *Meeting) error {
			m.SummaryState, m.SummaryDetail = "failed", msg
			if source == "full" {
				m.FullTried = true
			}
			return nil
		})
		return
	}
	s.Source = source
	b, _ := json.MarshalIndent(s, "", "  ")
	if err := store.AtomicWrite(SummaryPath(r.st, id), b); err != nil {
		_, _ = Update(r.st, id, func(m *Meeting) error { m.SummaryState, m.SummaryDetail = "failed", err.Error(); return nil })
		return
	}
	_, _ = Update(r.st, id, func(m *Meeting) error {
		m.SummaryState, m.SummaryDetail, m.SummarySource = "done", "", source
		if source == "full" {
			m.FullTried = true
		}
		if m.TitleAuto && s.Title != "" {
			m.Title = s.Title
		}
		return nil
	})
}

// Rewrite writes a meeting's notes again (the "Rewrite notes" button).
func Rewrite(st *store.Store, id string) error {
	m, err := Get(st, id)
	if err != nil {
		return err
	}
	if m.Status != StatusDone {
		return errors.New("the meeting hasn't finished yet")
	}
	Ensure(st)
	ensureMu.Lock()
	r := started[st.Root]
	ensureMu.Unlock()
	source := "live"
	if m.JobID != "" {
		if j, err := st.Get(m.JobID); err == nil && j.Status == store.StatusDone {
			source = "full"
		}
	}
	if _, err := Update(st, id, func(m *Meeting) error {
		m.SummaryState, m.SummaryDetail = "running", "Starting"
		return nil
	}); err != nil {
		return err
	}
	r.background(id+":summary", func() { r.summarize(id, source) })
	return nil
}
