package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// How often the runner looks for work and for cancel requests, and how long
// an idle worker keeps its models loaded before it is stopped to free memory.
var (
	PollInterval   = 400 * time.Millisecond
	CancelInterval = 250 * time.Millisecond
	IdleTimeout    = 15 * time.Minute
	ProgressEvery  = 200 * time.Millisecond
	LockRetry      = 2 * time.Second
)

// Status is what the runner reports about itself in runner.json.
type Status struct {
	PID        int       `json:"pid"`
	Since      time.Time `json:"since"`
	WorkerPID  int       `json:"worker_pid"`
	CurrentJob string    `json:"current_job,omitempty"`
	Heartbeat  time.Time `json:"heartbeat"`
}

// Hold, when set, is asked before each job starts: while it says true the
// queue waits. The meeting runner sets it, so a long transcription never
// takes the CPU from a meeting that is being transcribed live.
var Hold func(st *store.Store) bool

var (
	ensureMu sync.Mutex
	started  = map[string]*Runner{}
)

// Ensure starts this process's runner for the store, once. Only one process
// (the one holding runner.lock) actually runs jobs; the others wait to take
// over if it goes away. Every API request calls this, so whichever Go
// process is alive picks the queue up.
func Ensure(st *store.Store) {
	ensureMu.Lock()
	defer ensureMu.Unlock()
	if started[st.Root] != nil {
		return
	}
	r := &Runner{st: st, stop: make(chan struct{}), done: make(chan struct{})}
	started[st.Root] = r
	go r.loop()
}

// Shutdown stops this process's runner for the store and waits (up to
// timeout) until it has stopped writing there: worker stopped, lock
// released. A job it was running stays marked running, so the next runner
// requeues it, exactly as after a crash. Used by tests and on server exit.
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
		return true
	case <-time.After(timeout):
		return false
	}
}

// Runner executes queued jobs one at a time.
type Runner struct {
	st     *store.Store
	worker *Process
	status Status
	logf   io.WriteCloser
	stop   chan struct{} // closed by Shutdown
	done   chan struct{} // closed when the loop has exited
}

// sleep waits d, and reports false if the runner was told to stop meanwhile.
func (r *Runner) sleep(d time.Duration) bool {
	select {
	case <-r.stop:
		return false
	case <-time.After(d):
		return true
	}
}

func (r *Runner) stopping() bool {
	select {
	case <-r.stop:
		return true
	default:
		return false
	}
}

func (r *Runner) lockPath() string   { return filepath.Join(r.st.Root, "runner.lock") }
func (r *Runner) statusPath() string { return filepath.Join(r.st.Root, "runner.json") }

// ReadStatus returns the runner's last report, and whether it looks alive.
func ReadStatus(st *store.Store) (Status, bool) {
	var s Status
	b, err := os.ReadFile(filepath.Join(st.Root, "runner.json"))
	if err != nil || json.Unmarshal(b, &s) != nil {
		return s, false
	}
	return s, time.Since(s.Heartbeat) < 15*time.Second
}

func (r *Runner) loop() {
	// Pdeathsig is tied to the OS thread that started the worker: keep this
	// goroutine on one thread for good so the worker isn't killed early.
	runtime.LockOSThread()
	defer close(r.done)
	for {
		unlock, ok, err := store.TryLockFile(r.lockPath())
		if err == nil && ok {
			defer unlock()
			break
		}
		if !r.sleep(LockRetry) {
			return
		}
	}
	if f, err := os.OpenFile(filepath.Join(r.st.Root, "worker.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
		r.logf = f
	}
	defer func() {
		// runs before the lock is released (defers run in reverse)
		if r.worker != nil {
			r.worker.Kill()
			r.worker = nil
		}
		if r.logf != nil {
			r.logf.Close()
		}
	}()
	r.status = Status{PID: os.Getpid(), Since: time.Now().UTC()}
	r.recoverJobs()
	r.beat()

	idleSince := time.Now()
	lastBeat := time.Now()
	for !r.stopping() {
		ids := r.st.Queued()
		if len(ids) == 0 {
			if r.worker != nil && time.Since(idleSince) > IdleTimeout {
				r.worker.Close()
				r.worker = nil
				r.beat()
			}
			if time.Since(lastBeat) > 5*time.Second {
				r.beat()
				lastBeat = time.Now()
			}
			r.sleep(PollInterval)
			continue
		}
		if Hold != nil && Hold(r.st) {
			if time.Since(lastBeat) > 5*time.Second {
				r.beat()
				lastBeat = time.Now()
			}
			r.sleep(PollInterval)
			continue
		}
		id := ids[0]
		r.st.Dequeue(id)
		j, err := r.st.Get(id)
		if err != nil || j.Status != store.StatusQueued {
			continue
		}
		r.run(j)
		idleSince = time.Now()
		lastBeat = time.Now()
	}
}

func (r *Runner) beat() {
	r.status.Heartbeat = time.Now().UTC()
	r.status.WorkerPID = 0
	if r.worker != nil && r.worker.Alive() {
		r.status.WorkerPID = r.worker.PID
	}
	b, _ := json.Marshal(r.status)
	_ = store.AtomicWrite(r.statusPath(), b)
}

// recoverJobs requeues work a previous runner left unfinished. This runner
// now holds the lock, so any job still marked running was interrupted.
func (r *Runner) recoverJobs() {
	jobs, _ := r.st.List()
	queued := map[string]bool{}
	for _, id := range r.st.Queued() {
		queued[id] = true
	}
	// oldest first, so the queue keeps its order
	for i := len(jobs) - 1; i >= 0; i-- {
		j := jobs[i]
		switch {
		case j.Status == store.StatusRunning:
			_, _ = r.st.Update(j.ID, func(j *store.Job) error {
				j.Status = store.StatusQueued
				j.Progress = store.Progress{Stage: "queued", Detail: "Restarting after an interruption"}
				return nil
			})
			_ = r.st.Enqueue(j.ID)
		case j.Status == store.StatusQueued && !queued[j.ID]:
			_ = r.st.Enqueue(j.ID)
		}
	}
}

// Request builds the worker request for a job.
func Request(st *store.Store, j *store.Job) map[string]any {
	s := j.Settings
	cfg := map[string]any{"model": s.Model, "language": s.Language, "diarize": s.Diarize}
	if s.NumSpeakers != nil {
		cfg["num_speakers"] = *s.NumSpeakers
	}
	for k, v := range map[string]*float64{"vocab_boost": s.VocabBoost, "vad_threshold": s.VADThreshold,
		"max_chunk_s": s.MaxChunk, "skip_check_threshold": s.SkipCheck, "diarize_threshold": s.DiarizeThreshold} {
		if v != nil {
			cfg[k] = *v
		}
	}
	req := map[string]any{
		"id": j.ID, "op": "transcribe", "input": st.SourcePath(j), "out_dir": st.OutDir(j.ID),
		"media_dir": st.MediaDir(j.ID), "name": j.Stem, "formats": s.Formats, "config": cfg,
	}
	if s.Glossary != "" {
		if p, err := GlossaryPath(st, s.Glossary); err == nil {
			if _, err := os.Stat(p); err == nil {
				req["vocab_file"] = p
			}
		}
	}
	return req
}

// GlossaryPath maps a glossary name to its file.
func GlossaryPath(st *store.Store, name string) (string, error) {
	if !ValidGlossaryName(name) {
		return "", fmt.Errorf("invalid glossary name %q", name)
	}
	return filepath.Join(st.GlossaryDir(), name+".txt"), nil
}

// ValidGlossaryName allows letters, digits, space, dash and underscore.
func ValidGlossaryName(name string) bool {
	if name == "" || len(name) > 60 || strings.TrimSpace(name) != name {
		return false
	}
	for _, c := range name {
		ok := c == ' ' || c == '-' || c == '_' || (c >= '0' && c <= '9') ||
			(c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		if !ok {
			return false
		}
	}
	return true
}

type result struct {
	Outputs []string          `json:"outputs"`
	Media   map[string]string `json:"media"`
	Summary *store.Summary    `json:"summary"`
}

func (r *Runner) ensureWorker() error {
	if r.worker != nil && r.worker.Alive() {
		return nil
	}
	r.worker = nil
	p, err := StartWorker(context.Background(), r.logf)
	if err != nil {
		return err
	}
	r.worker = p
	return nil
}

func (r *Runner) run(j *store.Job) {
	id := j.ID
	now := time.Now().UTC()
	_ = os.Remove(r.st.CancelFile(id))
	_, err := r.st.Update(id, func(j *store.Job) error {
		j.Status = store.StatusRunning
		j.Attempts++
		j.StartedAt = &now
		j.FinishedAt = nil
		j.Error = ""
		j.Log = nil
		j.Progress = store.Progress{Stage: "load", Detail: "Starting the engine"}
		return nil
	})
	if err != nil {
		return
	}
	r.status.CurrentJob = id
	defer func() {
		r.status.CurrentJob = ""
		if !r.stopping() {
			r.beat()
		}
	}()

	if err := r.ensureWorker(); err != nil {
		r.finish(id, store.StatusFailed, err.Error(), nil)
		return
	}
	r.beat()
	if err := r.worker.Send(Request(r.st, j)); err != nil {
		r.worker.Kill()
		r.worker = nil
		r.finish(id, store.StatusFailed, "could not reach the Python engine: "+err.Error(), nil)
		return
	}

	var (
		pending  []string
		progress store.Progress
		dirty    bool
		lastSave time.Time
	)
	flush := func(force bool) {
		if !dirty && len(pending) == 0 {
			return
		}
		if !force && time.Since(lastSave) < ProgressEvery {
			return
		}
		p, lines := progress, pending
		pending, dirty, lastSave = nil, false, time.Now()
		_, _ = r.st.Update(id, func(j *store.Job) error {
			if j.Status != store.StatusRunning {
				return errors.New("no longer running")
			}
			if p.Stage != "" {
				j.Progress = p
			}
			j.Log = append(j.Log, lines...)
			if len(j.Log) > store.MaxLogLines {
				j.Log = j.Log[len(j.Log)-store.MaxLogLines:]
			}
			return nil
		})
	}

	tick := time.NewTicker(CancelInterval)
	defer tick.Stop()
	events := r.worker.Events()
	for {
		select {
		case <-r.stop:
			// leave the job marked running: the next runner requeues it
			flush(true)
			return
		case ev, ok := <-events:
			if !ok {
				tail := r.worker.StderrTail(800)
				r.worker = nil
				flush(true)
				msg := "the Python engine stopped unexpectedly"
				if tail != "" {
					msg += ": " + tail
				}
				r.finish(id, store.StatusFailed, msg, nil)
				return
			}
			if ev.ID != id {
				continue
			}
			switch ev.Event {
			case "progress":
				stageChanged := ev.Stage != progress.Stage
				progress = store.Progress{Stage: ev.Stage, Fraction: ev.Fraction, Detail: ev.Detail}
				dirty = true
				flush(stageChanged)
			case "log":
				pending = append(pending, ev.Message)
				flush(false)
			case "result":
				flush(true)
				var res result
				if err := json.Unmarshal(ev.Data, &res); err != nil {
					r.finish(id, store.StatusFailed, "unreadable result from the engine: "+err.Error(), nil)
					return
				}
				r.finish(id, store.StatusDone, "", &res)
				return
			case "error":
				flush(true)
				r.finish(id, store.StatusFailed, ev.Message, nil)
				return
			}
		case <-tick.C:
			flush(false)
			_, cancelErr := os.Stat(r.st.CancelFile(id))
			_, dirErr := os.Stat(r.st.JobDir(id))
			if cancelErr == nil || dirErr != nil {
				r.worker.Kill()
				r.worker = nil
				_ = os.RemoveAll(r.st.OutDir(id))
				_ = os.RemoveAll(r.st.MediaDir(id))
				_ = os.Remove(r.st.CancelFile(id))
				if dirErr == nil {
					r.finish(id, store.StatusCancelled, "", nil)
				}
				return
			}
			if time.Since(r.status.Heartbeat) > 5*time.Second {
				r.beat()
			}
		}
	}
}

func (r *Runner) finish(id, status, msg string, res *result) {
	now := time.Now().UTC()
	_, _ = r.st.Update(id, func(j *store.Job) error {
		j.Status = status
		j.Error = msg
		j.FinishedAt = &now
		switch status {
		case store.StatusDone:
			j.Progress = store.Progress{Stage: "done", Fraction: 1, Detail: "Done"}
		case store.StatusCancelled:
			j.Progress = store.Progress{Stage: "cancelled", Fraction: j.Progress.Fraction, Detail: "Cancelled"}
		default:
			j.Progress.Detail = "Failed"
		}
		if res != nil {
			j.Summary = res.Summary
			j.Outputs = nil
			for _, p := range res.Outputs {
				j.Outputs = append(j.Outputs, filepath.Base(p))
			}
			_, err := os.Stat(filepath.Join(r.st.MediaDir(id), "playback.m4a"))
			j.HasAudio = err == nil
			_, err = os.Stat(filepath.Join(r.st.MediaDir(id), "peaks.json"))
			j.HasPeaks = err == nil
		}
		return nil
	})
}
