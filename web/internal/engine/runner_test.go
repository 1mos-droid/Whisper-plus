package engine

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// The test binary doubles as a fake Python worker: with WP_FAKE_WORKER=1 it
// speaks the worker protocol instead of running tests. What it does depends
// on the source file's contents: FAIL -> error event, SLOW -> hangs (for
// cancelling), CRASH -> exits mid-job, anything else -> a tiny transcript.
func TestMain(m *testing.M) {
	if os.Getenv("WP_FAKE_WORKER") == "1" {
		fakeWorker()
		return
	}
	PollInterval = 20 * time.Millisecond
	CancelInterval = 20 * time.Millisecond
	ProgressEvery = 5 * time.Millisecond
	LockRetry = 50 * time.Millisecond
	CommandHook = func() (string, []string, []string) {
		return os.Args[0], []string{"-test.run=^$"}, append(os.Environ(), "WP_FAKE_WORKER=1")
	}
	os.Exit(m.Run())
}

func fakeWorker() {
	out := bufio.NewWriter(os.Stdout)
	emit := func(v map[string]any) {
		b, _ := json.Marshal(v)
		out.Write(append(b, '\n'))
		out.Flush()
	}
	emit(map[string]any{"id": "", "event": "ready", "pid": os.Getpid()})
	sc := bufio.NewScanner(os.Stdin)
	for sc.Scan() {
		var req map[string]any
		if json.Unmarshal(sc.Bytes(), &req) != nil {
			continue
		}
		id, _ := req["id"].(string)
		if req["op"] == "doctor" {
			emit(map[string]any{"id": id, "event": "result", "data": map[string]any{"ok": true, "checks": []any{}}})
			continue
		}
		src, _ := os.ReadFile(req["input"].(string))
		emit(map[string]any{"id": id, "event": "progress", "stage": "vad", "fraction": 0.1, "detail": "listening"})
		emit(map[string]any{"id": id, "event": "log", "message": "[2/8] VAD found speech"})
		switch {
		case strings.Contains(string(src), "FAIL"):
			emit(map[string]any{"id": id, "event": "error", "message": "could not read x.mp3 as audio"})
			continue
		case strings.Contains(string(src), "CRASH"):
			fmt.Fprintln(os.Stderr, "Traceback: boom")
			os.Exit(3)
		case strings.Contains(string(src), "SLOW"):
			time.Sleep(time.Minute)
		}
		outDir, mediaDir, name := req["out_dir"].(string), req["media_dir"].(string), req["name"].(string)
		os.MkdirAll(outDir, 0o755)
		os.MkdirAll(mediaDir, 0o755)
		os.WriteFile(filepath.Join(outDir, name+".json"), []byte(`{"words":[],"segments":[]}`), 0o644)
		os.WriteFile(filepath.Join(outDir, name+".txt"), []byte("hello\n"), 0o644)
		os.WriteFile(filepath.Join(mediaDir, "playback.m4a"), []byte("m4a"), 0o644)
		emit(map[string]any{"id": id, "event": "progress", "stage": "asr", "fraction": 0.5, "detail": "Recognising 1 of 2 chunks"})
		emit(map[string]any{"id": id, "event": "result", "data": map[string]any{
			"outputs": []string{filepath.Join(outDir, name+".json"), filepath.Join(outDir, name+".txt")},
			"media":   map[string]string{"playback": filepath.Join(mediaDir, "playback.m4a")},
			"summary": map[string]any{"status": "ok", "duration": 12.5, "words": 2, "segments": 1,
				"speakers": []any{}, "warnings": []any{}, "timings": map[string]any{"total": 1.0}},
		}})
	}
}

func newJob(t *testing.T, st *store.Store, content string) *store.Job {
	t.Helper()
	id := store.NewID()
	if err := os.MkdirAll(st.SourceDir(id), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(st.SourceDir(id), "talk.mp3"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	j := &store.Job{ID: id, Title: "talk", FileName: "talk.mp3", Stem: "talk", Status: store.StatusQueued,
		Settings: store.Settings{Model: "parakeet-onnx", Language: "en", Formats: []string{"txt", "json"}}}
	if err := st.Create(j); err != nil {
		t.Fatal(err)
	}
	return j
}

func waitFor(t *testing.T, st *store.Store, id string, want ...string) *store.Job {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		j, err := st.Get(id)
		if err == nil {
			for _, w := range want {
				if j.Status == w {
					return j
				}
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	j, _ := st.Get(id)
	t.Fatalf("job %s never reached %v (now %+v)", id, want, j)
	return nil
}

func openStore(t *testing.T) *store.Store {
	t.Helper()
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	// Registered after TempDir, so it runs first: the runner must stop
	// writing before the folder is removed.
	t.Cleanup(func() {
		if !Shutdown(st, 10*time.Second) {
			t.Error("runner did not stop")
		}
	})
	return st
}

func TestRunnerRunsQueueInOrderAndSurvivesFailures(t *testing.T) {
	st := openStore(t)
	ok1 := newJob(t, st, "audio")
	bad := newJob(t, st, "FAIL")
	ok2 := newJob(t, st, "audio")
	for _, j := range []*store.Job{ok1, bad, ok2} {
		if err := st.Enqueue(j.ID); err != nil {
			t.Fatal(err)
		}
	}
	Ensure(st)

	j := waitFor(t, st, ok1.ID, store.StatusDone)
	if j.Summary == nil || j.Summary.Words != 2 || j.Summary.Duration != 12.5 {
		t.Fatalf("summary not stored: %+v", j.Summary)
	}
	if !j.HasAudio || strings.Join(j.Outputs, ",") != "talk.json,talk.txt" {
		t.Fatalf("outputs/audio not recorded: %+v %v", j.Outputs, j.HasAudio)
	}
	if j.Progress.Fraction != 1 || j.Attempts != 1 || j.StartedAt == nil || j.FinishedAt == nil {
		t.Fatalf("progress/timestamps wrong: %+v", j)
	}
	if len(j.Log) == 0 || !strings.Contains(strings.Join(j.Log, "\n"), "VAD") {
		t.Fatalf("pipeline log not kept: %v", j.Log)
	}

	f := waitFor(t, st, bad.ID, store.StatusFailed)
	if !strings.Contains(f.Error, "could not read") {
		t.Fatalf("error message not passed on: %q", f.Error)
	}
	waitFor(t, st, ok2.ID, store.StatusDone) // the worker kept going
	if s, alive := ReadStatus(st); !alive || s.PID != os.Getpid() {
		t.Fatalf("runner status not reported: %+v %v", s, alive)
	}
}

func TestRunnerCancelStopsTheEngineAndMovesOn(t *testing.T) {
	st := openStore(t)
	slow := newJob(t, st, "SLOW")
	next := newJob(t, st, "audio")
	st.Enqueue(slow.ID)
	st.Enqueue(next.ID)
	Ensure(st)

	waitFor(t, st, slow.ID, store.StatusRunning)
	time.Sleep(100 * time.Millisecond)
	if err := os.WriteFile(st.CancelFile(slow.ID), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	c := waitFor(t, st, slow.ID, store.StatusCancelled)
	if c.Progress.Stage != "cancelled" {
		t.Fatalf("progress not marked cancelled: %+v", c.Progress)
	}
	if _, err := os.Stat(st.OutDir(slow.ID)); !os.IsNotExist(err) {
		t.Fatal("partial outputs of a cancelled job were left behind")
	}
	waitFor(t, st, next.ID, store.StatusDone) // a fresh worker took over
}

func TestRunnerReportsAWorkerCrash(t *testing.T) {
	st := openStore(t)
	crash := newJob(t, st, "CRASH")
	next := newJob(t, st, "audio")
	st.Enqueue(crash.ID)
	st.Enqueue(next.ID)
	Ensure(st)

	j := waitFor(t, st, crash.ID, store.StatusFailed)
	if !strings.Contains(j.Error, "stopped unexpectedly") || !strings.Contains(j.Error, "boom") {
		t.Fatalf("crash not explained: %q", j.Error)
	}
	waitFor(t, st, next.ID, store.StatusDone)
}

func TestRunnerRecoversInterruptedJobs(t *testing.T) {
	st := openStore(t)
	j := newJob(t, st, "audio")
	// A previous server died mid-job: marked running, not in the queue.
	st.Update(j.ID, func(j *store.Job) error { j.Status = store.StatusRunning; return nil })
	orphan := newJob(t, st, "audio") // queued but its queue entry was lost
	Ensure(st)
	waitFor(t, st, j.ID, store.StatusDone)
	waitFor(t, st, orphan.ID, store.StatusDone)
}

func TestDeletingARunningJobStopsIt(t *testing.T) {
	st := openStore(t)
	slow := newJob(t, st, "SLOW")
	next := newJob(t, st, "audio")
	st.Enqueue(slow.ID)
	st.Enqueue(next.ID)
	Ensure(st)
	waitFor(t, st, slow.ID, store.StatusRunning)
	if err := st.Delete(slow.ID); err != nil {
		t.Fatal(err)
	}
	waitFor(t, st, next.ID, store.StatusDone)
	if _, err := st.Get(slow.ID); err != store.ErrNotFound {
		t.Fatal("deleted job came back")
	}
}

func TestRequestMapsSettingsToPipelineConfig(t *testing.T) {
	st := openStore(t)
	two, vad := 2, 0.4
	j := &store.Job{ID: "jabcdefgh1", Stem: "talk", FileName: "talk.mp3", Settings: store.Settings{
		Model: "parakeet-onnx", Language: "", Diarize: true, NumSpeakers: &two, VADThreshold: &vad,
		Glossary: "Course", Formats: []string{"txt", "json"}}}
	os.WriteFile(filepath.Join(st.GlossaryDir(), "Course.txt"), []byte("CHEMSA\n"), 0o644)
	req := Request(st, j)
	cfg := req["config"].(map[string]any)
	if cfg["num_speakers"] != 2 || cfg["vad_threshold"] != 0.4 || cfg["language"] != "" || cfg["diarize"] != true {
		t.Fatalf("config wrong: %v", cfg)
	}
	if _, ok := cfg["vocab_boost"]; ok {
		t.Fatal("unset settings must be left to the pipeline's defaults")
	}
	if req["vocab_file"] != filepath.Join(st.GlossaryDir(), "Course.txt") {
		t.Fatalf("glossary not passed: %v", req["vocab_file"])
	}
	if req["name"] != "talk" || req["op"] != "transcribe" {
		t.Fatalf("request wrong: %v", req)
	}
}

func TestGlossaryNamesCannotBePaths(t *testing.T) {
	for _, bad := range []string{"", "../x", "a/b", ".hidden", " lead", strings.Repeat("a", 61), "x\x00"} {
		if ValidGlossaryName(bad) {
			t.Errorf("%q accepted", bad)
		}
	}
	for _, good := range []string{"Course", "CHEM 101", "names_2026-a"} {
		if !ValidGlossaryName(good) {
			t.Errorf("%q refused", good)
		}
	}
}

// snapshot lists every file under root with its size and modification time.
func snapshot(t *testing.T, root string) map[string]string {
	t.Helper()
	out := map[string]string{}
	filepath.Walk(root, func(p string, info os.FileInfo, err error) error {
		if err == nil {
			out[p] = fmt.Sprint(info.Size(), info.ModTime().UnixNano())
		}
		return nil
	})
	return out
}

func TestShutdownStopsAllWritesAndRequeuesTheJob(t *testing.T) {
	st := openStore(t)
	slow := newJob(t, st, "SLOW")
	st.Enqueue(slow.ID)
	Ensure(st)
	waitFor(t, st, slow.ID, store.StatusRunning)
	if !Shutdown(st, 10*time.Second) {
		t.Fatal("runner did not stop")
	}
	// nothing may change in the store once Shutdown has returned
	before := snapshot(t, st.Root)
	time.Sleep(20 * PollInterval)
	if after := snapshot(t, st.Root); fmt.Sprint(after) != fmt.Sprint(before) {
		t.Fatalf("store changed after shutdown:\nbefore %v\nafter  %v", before, after)
	}
	unlock, ok, err := store.TryLockFile(filepath.Join(st.Root, "runner.lock"))
	if err != nil || !ok {
		t.Fatalf("runner lock still held after shutdown (ok=%v err=%v)", ok, err)
	}
	unlock()
	// the interrupted job is still marked running; a new runner requeues it
	if j, _ := st.Get(slow.ID); j.Status != store.StatusRunning {
		t.Fatalf("interrupted job is %s, want running until recovered", j.Status)
	}
	Ensure(st)
	deadline := time.Now().Add(20 * time.Second)
	for {
		if j, _ := st.Get(slow.ID); j.Attempts >= 2 {
			break
		}
		if time.Now().After(deadline) {
			j, _ := st.Get(slow.ID)
			t.Fatalf("job was not picked up again: %+v", j)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
