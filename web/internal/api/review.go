package api

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/review"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// Transcripts are parsed once per file version and kept, so each
// correction answers in milliseconds even for long recordings.
var (
	tcacheMu sync.Mutex
	tcache   = map[string]tcacheEntry{}
)

type tcacheEntry struct {
	mod  time.Time
	size int64
	t    *review.Transcript
}

func loadTranscript(path string) (*review.Transcript, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	tcacheMu.Lock()
	e, ok := tcache[path]
	tcacheMu.Unlock()
	if ok && e.mod.Equal(fi.ModTime()) && e.size == fi.Size() {
		return e.t, nil
	}
	t, err := review.LoadTranscript(path)
	if err != nil {
		return nil, err
	}
	tcacheMu.Lock()
	if len(tcache) > 32 {
		tcache = map[string]tcacheEntry{}
	}
	tcache[path] = tcacheEntry{mod: fi.ModTime(), size: fi.Size(), t: t}
	tcacheMu.Unlock()
	return t, nil
}

func reviewGlossary(j *store.Job) string {
	if j.ReviewGlossary != "" {
		return j.ReviewGlossary
	}
	return j.Settings.Glossary
}

// session opens the review session for a finished job.
func session(w http.ResponseWriter, r *http.Request) (*store.Store, *store.Job, *review.Session, bool) {
	st, j, ok := jobFrom(w, r)
	if !ok {
		return nil, nil, nil, false
	}
	path := st.TranscriptPath(j)
	t, err := loadTranscript(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			fail(w, http.StatusConflict, "this recording has no transcript yet")
		} else {
			failErr(w, err)
		}
		return nil, nil, nil, false
	}
	audio := ""
	if j.HasAudio {
		audio = filepath.Join(st.MediaDir(j.ID), "playback.m4a")
	}
	gname := reviewGlossary(j)
	gpath := ""
	if gname != "" {
		if p, err := engine.GlossaryPath(st, gname); err == nil {
			gpath = p
		}
	}
	stem := j.Stem
	s := &review.Session{TranscriptPath: path, AudioPath: audio, GlossaryPath: gpath, GlossaryName: gname,
		Stem: stem, LogPath: filepath.Join(st.OutDir(j.ID), stem+".review.json"), T: t}
	return st, j, s, true
}

type activity struct {
	Active    float64 `json:"active"`
	Listening float64 `json:"listening"`
}

// recordPending counts review time the page hadn't reported yet BEFORE the
// action, so time-to-first-edit includes it (as review_server.py does).
func recordPending(s *review.Session, a *activity) {
	if a != nil && (a.Active > 0 || a.Listening > 0) {
		_, _ = s.RecordActivity(a.Active, a.Listening)
	}
}

func reviewFail(w http.ResponseWriter, err error) {
	var ve *review.ValidationError
	if errors.As(err, &ve) {
		fail(w, http.StatusBadRequest, ve.Msg)
		return
	}
	failErr(w, err)
}

func writeState(w http.ResponseWriter, code int, s *review.Session, extra map[string]any) {
	state, err := s.State()
	if err != nil {
		failErr(w, err)
		return
	}
	out := map[string]any{"state": state}
	for k, v := range extra {
		out[k] = v
	}
	writeJSON(w, code, out)
}

// Review handles GET /api/jobs/{id}/review (?open=1 counts a new sitting).
func Review(w http.ResponseWriter, r *http.Request) {
	_, _, s, ok := session(w, r)
	if !ok {
		return
	}
	if r.URL.Query().Get("open") == "1" {
		if err := s.BeginSitting(); err != nil {
			failErr(w, err)
			return
		}
	}
	writeState(w, http.StatusOK, s, nil)
}

// ReviewCorrect handles POST .../review/correct
// {"target": {...}, "edited": "...", "add_to_glossary": false, "activity": {...}}.
func ReviewCorrect(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	_, _, s, ok := session(w, r)
	if !ok {
		return
	}
	var body struct {
		Target        review.Target `json:"target"`
		Edited        string        `json:"edited"`
		AddToGlossary bool          `json:"add_to_glossary"`
		Activity      *activity     `json:"activity"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	recordPending(s, body.Activity)
	res, err := s.Correct(body.Target, body.Edited, body.AddToGlossary)
	if err != nil {
		reviewFail(w, err)
		return
	}
	writeState(w, http.StatusOK, s, map[string]any{"correction": res.Correction, "replaced": res.Replaced})
}

// ReviewRevert handles POST .../review/revert {"id": 3}.
func ReviewRevert(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	_, _, s, ok := session(w, r)
	if !ok {
		return
	}
	var body struct {
		ID       int       `json:"id"`
		Activity *activity `json:"activity"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	recordPending(s, body.Activity)
	done, err := s.Revert(body.ID)
	if err != nil {
		reviewFail(w, err)
		return
	}
	code := http.StatusOK
	if !done {
		code = http.StatusNotFound
	}
	writeState(w, code, s, map[string]any{"reverted": done})
}

// ReviewActivity handles POST .../review/activity {"active": 5, "listening": 2}.
// It also accepts text/plain bodies, which is what navigator.sendBeacon sends.
func ReviewActivity(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	_, _, s, ok := session(w, r)
	if !ok {
		return
	}
	var body activity
	if !readJSON(w, r, &body) {
		return
	}
	t, err := s.RecordActivity(body.Active, body.Listening)
	if err != nil {
		reviewFail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"timing": t})
}

// ReviewSpeakers handles POST .../review/speakers {"label": "Speaker 1", "name": "Ama"}.
func ReviewSpeakers(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	_, _, s, ok := session(w, r)
	if !ok {
		return
	}
	var body struct {
		Label    string    `json:"label"`
		Name     string    `json:"name"`
		Activity *activity `json:"activity"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	recordPending(s, body.Activity)
	if _, err := s.RenameSpeaker(body.Label, body.Name); err != nil {
		reviewFail(w, err)
		return
	}
	writeState(w, http.StatusOK, s, nil)
}

// ReviewExport handles POST .../review/export: the Python ReviewSession
// writes <name>.reviewed.json/.txt/.srt/.vtt from the saved log.
func ReviewExport(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	_, _, s, ok := session(w, r)
	if !ok {
		return
	}
	var body struct {
		Activity *activity `json:"activity"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	recordPending(s, body.Activity)
	// Make sure a log exists, even with no corrections, so the export has one.
	if _, err := os.Stat(s.LogPath); err != nil {
		if err := s.BeginSitting(); err != nil {
			failErr(w, err)
			return
		}
	}
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Minute)
	defer cancel()
	req := map[string]any{"op": "export", "transcript": s.TranscriptPath}
	if s.GlossaryPath != "" {
		req["glossary"] = s.GlossaryPath
	}
	raw, err := engine.OneShot(ctx, req)
	if err != nil {
		fail(w, http.StatusInternalServerError, "export failed: "+err.Error())
		return
	}
	var res struct {
		Written    []string          `json:"written"`
		GapSummary review.GapSummary `json:"gap_summary"`
		Timing     review.Timing     `json:"timing"`
	}
	if err := json.Unmarshal(raw, &res); err != nil {
		failErr(w, err)
		return
	}
	files := make([]string, 0, len(res.Written))
	for _, p := range res.Written {
		files = append(files, filepath.Base(p))
	}
	writeJSON(w, http.StatusOK, map[string]any{"written": files, "gap_summary": res.GapSummary, "timing": res.Timing})
}
