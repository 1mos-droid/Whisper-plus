package meet

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/llm"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// The test binary doubles as a fake live transcriber (WP_FAKE_LIVE=1): for
// every meeting it writes one final sentence per second of audio, and marks
// the meeting done once "stop" exists and all audio is read.
func TestMain(m *testing.M) {
	if os.Getenv("WP_FAKE_LIVE") == "1" {
		fakeLive(os.Args[len(os.Args)-1])
		return
	}
	TickInterval = 20 * time.Millisecond
	CommandHook = func(dir string) (string, []string, []string) {
		return os.Args[0], []string{"-test.run=^$", dir}, append(os.Environ(), "WP_FAKE_LIVE=1")
	}
	// the job runner must never start a real Python worker in these tests
	engine.CommandHook = func() (string, []string, []string) {
		return "false", nil, os.Environ()
	}
	os.Exit(m.Run())
}

func fakeLive(dir string) {
	fmt.Println(`{"event":"ready"}`)
	go func() { // exit when Go closes our stdin, like the real one
		sc := bufio.NewScanner(os.Stdin)
		for sc.Scan() {
		}
		os.Exit(0)
	}()
	read := map[string]int64{}
	next := map[string]int{}
	for {
		entries, _ := os.ReadDir(dir)
		for _, e := range entries {
			d := filepath.Join(dir, e.Name())
			live := filepath.Join(d, "live")
			if _, err := os.Stat(filepath.Join(live, "done")); err == nil {
				continue
			}
			fi, err := os.Stat(filepath.Join(d, "audio.pcm"))
			if err != nil {
				continue
			}
			for read[e.Name()]+32000 <= fi.Size() {
				read[e.Name()] += 32000
				n := next[e.Name()]
				next[e.Name()]++
				line, _ := json.Marshal(map[string]any{"id": n, "start": float64(n), "end": float64(n) + 0.9,
					"text": fmt.Sprintf("Sentence number %d about the budget.", n), "speaker": "You"})
				f, _ := os.OpenFile(filepath.Join(live, "segments.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
				f.Write(append(line, '\n'))
				f.Close()
			}
			if _, err := os.Stat(filepath.Join(live, "stop")); err == nil && read[e.Name()]+32000 > fi.Size() {
				os.WriteFile(filepath.Join(live, "done"), []byte("1"), 0o644)
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func newStore(t *testing.T) *store.Store {
	t.Helper()
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return st
}

// stopAll stops this store's meeting runner and the job runner a finished
// meeting starts, so nothing writes to the folder while it is removed.
func stopAll(st *store.Store) {
	Shutdown(st, 5*time.Second)
	engine.Shutdown(st, 5*time.Second)
}

func newMeeting(t *testing.T, st *store.Store, channels int) *Meeting {
	t.Helper()
	m := &Meeting{ID: NewID(), Title: "Budget sync", Mode: ModeRoom, Channels: channels, Status: StatusLive, Model: DefaultModel}
	if err := Create(st, m, ""); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestAppendIsIdempotentAndRefusesGaps(t *testing.T) {
	st := newStore(t)
	m := newMeeting(t, st, 1)
	a := make([]byte, 100)
	if n, err := Append(st, m, 0, a); err != nil || n != 100 {
		t.Fatalf("append: %d %v", n, err)
	}
	// a retry of the same piece (its reply was lost): no change
	if n, err := Append(st, m, 0, a); err != nil || n != 100 {
		t.Fatalf("retry: %d %v", n, err)
	}
	// a gap: refused, with the size to continue from
	_, err := Append(st, m, 200, a)
	var off ErrOffset
	if !errorsAs(err, &off) || off.Have != 100 {
		t.Fatalf("gap: %v", err)
	}
	// odd byte counts can't be samples
	if _, err := Append(st, m, 100, []byte{1, 2, 3}); err == nil {
		t.Fatal("odd bytes accepted")
	}
	if Size(st, m.ID) != 100 {
		t.Fatalf("size %d", Size(st, m.ID))
	}
	// stereo pieces are whole frames of 4 bytes
	m2 := newMeeting(t, st, 2)
	if _, err := Append(st, m2, 0, make([]byte, 6)); err == nil {
		t.Fatal("half a stereo frame accepted")
	}
}

func errorsAs(err error, target *ErrOffset) bool {
	e, ok := err.(ErrOffset)
	if ok {
		*target = e
	}
	return ok
}

func TestWAVHeaderAndFile(t *testing.T) {
	st := newStore(t)
	m := newMeeting(t, st, 2)
	pcm := make([]byte, 64000) // one second of stereo
	if _, err := Append(st, m, 0, pcm); err != nil {
		t.Fatal(err)
	}
	p, err := WriteWAV(st, m)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(p)
	if len(b) != 44+64000 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		t.Fatalf("bad wav: %d bytes", len(b))
	}
	if ch := binary.LittleEndian.Uint16(b[22:]); ch != 2 {
		t.Fatalf("channels %d", ch)
	}
	if rate := binary.LittleEndian.Uint32(b[24:]); rate != 16000 {
		t.Fatalf("rate %d", rate)
	}
	if n := binary.LittleEndian.Uint32(b[40:]); n != 64000 {
		t.Fatalf("data size %d", n)
	}
	if s := Seconds(m, 64000); s != 1 {
		t.Fatalf("seconds %v", s)
	}
}

func TestReadSegmentsLeavesAnUnfinishedLine(t *testing.T) {
	st := newStore(t)
	m := newMeeting(t, st, 1)
	p := filepath.Join(LiveDir(st, m.ID), "segments.jsonl")
	os.WriteFile(p, []byte(`{"id":0,"start":1,"end":2,"text":"Hello."}`+"\n"+`{"id":1,"start":3,"te`), 0o644)
	segs, cur, err := ReadSegments(st, m.ID, 0)
	if err != nil || len(segs) != 1 || segs[0].Text != "Hello." {
		t.Fatalf("%v %v", segs, err)
	}
	f, _ := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0o644)
	f.WriteString(`xt":"World."}` + "\n")
	f.Close()
	segs, _, _ = ReadSegments(st, m.ID, cur)
	if len(segs) != 1 || segs[0].Text != "World." {
		t.Fatalf("continued: %v", segs)
	}
}

func TestClock(t *testing.T) {
	for in, want := range map[float64]string{0: "0:00", 61.9: "1:01", 3725: "1:02:05"} {
		if got := ClockTime(in); got != want {
			t.Errorf("%v: %s", in, got)
		}
	}
	if v, ok := ParseClock("[1:02:05]"); !ok || v != 3725 {
		t.Errorf("parse %v", v)
	}
	if _, ok := ParseClock("soon"); ok {
		t.Error("parsed junk")
	}
}

// fakeModel answers chat requests with fixed notes and counts them.
func fakeModel(t *testing.T) (*httptest.Server, *atomic.Int32) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var req struct {
			Messages []llm.Message `json:"messages"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		notes := `{"title":"Budget review","overview":"The team went through the budget.","topics":[],"decisions":[{"text":"Keep the budget","at":"0:02"}],"actions":[{"task":"Send the sheet","owner":"Ama","due":"Friday","at":"0:03"}],"key_points":[],"questions":[]}`
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"role": "assistant", "content": notes}}}})
	}))
	t.Cleanup(srv.Close)
	return srv, &calls
}

func waitFor(t *testing.T, what string, d time.Duration, ok func() bool) {
	t.Helper()
	deadline := time.Now().Add(d)
	for time.Now().Before(deadline) {
		if ok() {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func TestMeetingEndToEnd(t *testing.T) {
	st := newStore(t)
	srv, calls := fakeModel(t)
	NewLLM = func(*store.Store) (*llm.Client, string) {
		return llm.New(llm.Config{Provider: llm.ProviderCustom, URL: srv.URL, Model: "fake", ChunkChars: 24000}), ""
	}
	t.Cleanup(func() { stopAll(st) })
	m := newMeeting(t, st, 1)
	m, _ = Update(st, m.ID, func(m *Meeting) error { m.TitleAuto = true; return nil })
	Ensure(st)
	if !AnyLive(st) {
		t.Fatal("a live meeting should hold the job queue")
	}
	// four seconds of audio, sent in quarter-second pieces like the browser does
	var off int64
	for i := 0; i < 16; i++ {
		n, err := Append(st, m, off, make([]byte, 8000))
		if err != nil {
			t.Fatal(err)
		}
		off = n
	}
	waitFor(t, "live text", 5*time.Second, func() bool {
		segs, _, _ := ReadSegments(st, m.ID, 0)
		return len(segs) == 4
	})
	if err := End(st, m.ID); err != nil {
		t.Fatal(err)
	}
	if AnyLive(st) {
		t.Fatal("an ended meeting still holds the queue")
	}
	waitFor(t, "the meeting to finish", 10*time.Second, func() bool {
		got, _ := Get(st, m.ID)
		return got.Status == StatusDone && got.SummaryState == "done"
	})
	got, _ := Get(st, m.ID)
	if got.Title != "Budget review" {
		t.Errorf("an unnamed meeting takes its title from the notes, got %q", got.Title)
	}
	if got.SummarySource != "live" {
		t.Errorf("source %q", got.SummarySource)
	}
	s := ReadSummary(st, m.ID)
	if s == nil || len(s.Actions) != 1 || s.Actions[0].Owner != "Ama" || s.Actions[0].At == nil || *s.Actions[0].At != 3 {
		t.Fatalf("summary: %+v", s)
	}
	if calls.Load() != 1 {
		t.Errorf("a short meeting is read in one request, got %d", calls.Load())
	}
	if _, err := os.Stat(WAVPath(st, m.ID)); err != nil {
		t.Errorf("no wav: %v", err)
	}
	// the full run with speaker labels is queued as a normal job
	j, err := st.Get(got.JobID)
	if err != nil || !j.Settings.Diarize || j.Status != store.StatusQueued && j.Status != store.StatusRunning && j.Status != store.StatusFailed {
		t.Fatalf("job: %+v %v", j, err)
	}
	if b, _ := os.ReadFile(st.SourcePath(j)); len(b) != 44+int(off) {
		t.Errorf("job source is %d bytes", len(b))
	}
	// until that run is done, the page keeps the live transcript
	if j.Status != store.StatusDone {
		if _, err := FullSegments(st, got.JobID); err == nil {
			t.Error("full segments from an unfinished job")
		}
	}
}

func TestNotesWithoutAModelSayWhy(t *testing.T) {
	st := newStore(t)
	NewLLM = func(*store.Store) (*llm.Client, string) { return nil, "Add a Groq API key." }
	t.Cleanup(func() { stopAll(st) })
	m := newMeeting(t, st, 1)
	Ensure(st)
	Append(st, m, 0, make([]byte, 64000))
	waitFor(t, "text", 5*time.Second, func() bool {
		segs, _, _ := ReadSegments(st, m.ID, 0)
		return len(segs) == 2
	})
	End(st, m.ID)
	waitFor(t, "done", 10*time.Second, func() bool {
		got, _ := Get(st, m.ID)
		return got.Status == StatusDone
	})
	got, _ := Get(st, m.ID)
	if got.SummaryState != "off" || !strings.Contains(got.SummaryDetail, "Groq") {
		t.Fatalf("%q %q", got.SummaryState, got.SummaryDetail)
	}
}

func TestLiveNotesDuringTheMeeting(t *testing.T) {
	st := newStore(t)
	srv, calls := fakeModel(t)
	NewLLM = func(*store.Store) (*llm.Client, string) {
		return llm.New(llm.Config{Provider: llm.ProviderCustom, URL: srv.URL, Model: "fake", ChunkChars: 24000}), ""
	}
	oldEvery, oldWords := NotesEvery, NotesMinWords
	NotesEvery, NotesMinWords = 50*time.Millisecond, 10
	t.Cleanup(func() { stopAll(st); NotesEvery, NotesMinWords = oldEvery, oldWords })
	m := newMeeting(t, st, 1)
	Ensure(st)
	Append(st, m, 0, make([]byte, 32000*6)) // six sentences, 7 words each
	waitFor(t, "notes so far", 5*time.Second, func() bool { return len(ReadLiveNotes(st, m.ID).Parts) >= 1 })
	n := ReadLiveNotes(st, m.ID)
	if n.Parts[0].FromID != 0 || n.Parts[0].Summary == nil {
		t.Fatalf("%+v", n.Parts[0])
	}
	if calls.Load() < 1 {
		t.Fatal("no request")
	}
}
