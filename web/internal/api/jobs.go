package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// AudioExt are the uploads accepted: what ffmpeg reads, as in cli.AUDIO_EXT,
// plus .weba for recordings made in the browser.
var AudioExt = map[string]bool{".wav": true, ".mp3": true, ".m4a": true, ".ogg": true, ".opus": true,
	".flac": true, ".aac": true, ".wma": true, ".amr": true, ".mp4": true, ".mkv": true,
	".webm": true, ".mov": true, ".weba": true}

// MaxUploadBytes per file (WHISPERPLUS_MAX_UPLOAD_MB, default 4096).
func MaxUploadBytes() int64 {
	if v, err := strconv.ParseInt(os.Getenv("WHISPERPLUS_MAX_UPLOAD_MB"), 10, 64); err == nil && v > 0 {
		return v << 20
	}
	return 4096 << 20
}

// JobView is a job plus where it stands in the queue.
type JobView struct {
	*store.Job
	QueuePosition int `json:"queue_position"`
}

func view(st *store.Store, j *store.Job, queue []string) JobView {
	v := JobView{Job: j}
	if j.Status == store.StatusQueued {
		for i, id := range queue {
			if id == j.ID {
				v.QueuePosition = i + 1
				break
			}
		}
	}
	return v
}

// DefaultSettings are used for anything the upload leaves out.
func DefaultSettings() store.Settings {
	return store.Settings{Model: "parakeet-onnx", Language: "en", Formats: []string{"txt", "srt", "vtt", "json"}}
}

func checkRange(name string, v *float64, lo, hi float64, loOpen bool) error {
	if v == nil {
		return nil
	}
	x := *v
	if math.IsNaN(x) || math.IsInf(x, 0) || x > hi || x < lo || (loOpen && x == lo) {
		return fmt.Errorf("%s must be between %g and %g", name, lo, hi)
	}
	return nil
}

// ValidateSettings checks settings before anything is queued, with the
// same limits as pipeline.Config.validate, so a bad value is refused at
// upload instead of failing minutes later.
func ValidateSettings(st *store.Store, s *store.Settings) error {
	if s.Model == "" {
		s.Model = "parakeet-onnx"
	}
	if _, ok := engine.FindModel(s.Model); !ok {
		return fmt.Errorf("unknown model %q", s.Model)
	}
	known := false
	for _, l := range engine.Languages {
		if l.Code == s.Language {
			known = true
		}
	}
	if !known {
		return fmt.Errorf("unknown language %q", s.Language)
	}
	if len(s.Formats) == 0 {
		s.Formats = DefaultSettings().Formats
	}
	seen := map[string]bool{}
	var formats []string
	for _, f := range s.Formats {
		f = strings.ToLower(strings.TrimSpace(f))
		ok := false
		for _, k := range engine.Formats {
			ok = ok || k == f
		}
		if !ok {
			return fmt.Errorf("unknown format %q", f)
		}
		if !seen[f] {
			seen[f] = true
			formats = append(formats, f)
		}
	}
	if !seen["json"] { // review and the transcript view need the JSON
		formats = append(formats, "json")
	}
	s.Formats = formats
	if s.NumSpeakers != nil && (*s.NumSpeakers < 1 || *s.NumSpeakers > 32) {
		return errors.New("number of speakers must be between 1 and 32")
	}
	if s.NumSpeakers != nil && !s.Diarize {
		s.NumSpeakers = nil
	}
	for _, c := range []error{
		checkRange("vocabulary boost", s.VocabBoost, 0, 20, false),
		checkRange("speech threshold", s.VADThreshold, 0, 1, true),
		checkRange("maximum chunk length", s.MaxChunk, 1, 30, false),
		checkRange("skip check threshold", s.SkipCheck, 0, 0.99, false),
		checkRange("speaker threshold", s.DiarizeThreshold, 0, 2, true),
	} {
		if c != nil {
			return c
		}
	}
	if s.VADThreshold != nil && *s.VADThreshold >= 1 {
		return errors.New("speech threshold must be below 1")
	}
	if s.SkipCheck != nil && *s.SkipCheck > 0 {
		vad := 0.5
		if s.VADThreshold != nil {
			vad = *s.VADThreshold
		}
		if *s.SkipCheck >= vad {
			return errors.New("the skip check threshold must be lower than the speech threshold (or 0 for off)")
		}
	}
	if s.Glossary != "" {
		p, err := engine.GlossaryPath(st, s.Glossary)
		if err != nil {
			return err
		}
		if _, err := os.Stat(p); err != nil {
			return fmt.Errorf("glossary %q doesn't exist", s.Glossary)
		}
	}
	return nil
}

// Jobs handles /api/jobs.
func Jobs(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet, http.MethodHead:
		listJobs(w, r)
	case http.MethodPost:
		createJobs(w, r)
	default:
		methodNotAllowed(w)
	}
}

func listJobs(w http.ResponseWriter, r *http.Request) {
	st, ok := getStore(w)
	if !ok {
		return
	}
	jobs, err := st.List()
	if err != nil {
		failErr(w, err)
		return
	}
	q := st.Queued()
	out := make([]JobView, 0, len(jobs))
	for _, j := range jobs {
		out = append(out, view(st, j, q))
	}
	writeJSON(w, http.StatusOK, map[string]any{"jobs": out, "version": st.Version()})
}

// createJobs accepts multipart/form-data: an optional "settings" part (JSON)
// and one or more "file" parts. Each file becomes its own job. Files are
// streamed to disk, never held in memory. Put "settings" first; if it comes
// after the files it still applies.
func createJobs(w http.ResponseWriter, r *http.Request) {
	st, ok := getStore(w)
	if !ok {
		return
	}
	mr, err := r.MultipartReader()
	if err != nil {
		fail(w, http.StatusBadRequest, "send the recording as multipart/form-data")
		return
	}
	settings := DefaultSettings()
	title := ""
	type upload struct {
		id, name string
		size     int64
	}
	var ups []upload
	cleanup := func() {
		for _, u := range ups {
			os.RemoveAll(st.JobDir(u.id))
		}
	}
	limit := MaxUploadBytes()
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			cleanup()
			fail(w, http.StatusBadRequest, "upload interrupted: "+err.Error())
			return
		}
		switch part.FormName() {
		case "settings":
			b, err := io.ReadAll(io.LimitReader(part, 64<<10))
			if err == nil {
				settings = DefaultSettings()
				err = json.Unmarshal(b, &settings)
			}
			if err != nil {
				cleanup()
				fail(w, http.StatusBadRequest, "settings are not valid JSON: "+err.Error())
				return
			}
		case "title":
			b, _ := io.ReadAll(io.LimitReader(part, 4<<10))
			title = cleanTitle(string(b))
		case "file":
			name := store.SafeFileName(part.FileName())
			ext := strings.ToLower(filepath.Ext(name))
			if !AudioExt[ext] {
				cleanup()
				fail(w, http.StatusUnsupportedMediaType,
					fmt.Sprintf("%s isn't an audio or video file this app reads (try mp3, m4a, wav, ogg, opus, flac or mp4)", name))
				return
			}
			id := store.NewID()
			dir := st.SourceDir(id)
			if err := os.MkdirAll(dir, 0o755); err != nil {
				cleanup()
				failErr(w, err)
				return
			}
			ups = append(ups, upload{id: id, name: name})
			f, err := os.Create(filepath.Join(dir, name))
			if err != nil {
				cleanup()
				failErr(w, err)
				return
			}
			n, err := io.Copy(f, io.LimitReader(part, limit+1))
			cerr := f.Close()
			if err == nil {
				err = cerr
			}
			if err != nil {
				cleanup()
				fail(w, http.StatusBadRequest, "upload interrupted: "+err.Error())
				return
			}
			if n > limit {
				cleanup()
				fail(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("%s is larger than the %d MB limit", name, limit>>20))
				return
			}
			if n == 0 {
				cleanup()
				fail(w, http.StatusBadRequest, name+" is empty")
				return
			}
			ups[len(ups)-1].size = n
		default:
			_, _ = io.Copy(io.Discard, part)
		}
	}
	if len(ups) == 0 {
		fail(w, http.StatusBadRequest, "no file in the upload")
		return
	}
	if err := ValidateSettings(st, &settings); err != nil {
		cleanup()
		fail(w, http.StatusBadRequest, err.Error())
		return
	}
	created := make([]JobView, 0, len(ups))
	for _, u := range ups {
		t := title
		if t == "" || len(ups) > 1 {
			t = cleanTitle(strings.TrimSuffix(u.name, filepath.Ext(u.name)))
		}
		j := &store.Job{ID: u.id, Title: t, FileName: u.name, Stem: store.Stem(u.name), Size: u.size,
			Settings: settings, Status: store.StatusQueued,
			Progress: store.Progress{Stage: "queued", Detail: "Waiting to start"}}
		if err := st.Create(j); err != nil {
			cleanup()
			failErr(w, err)
			return
		}
		if err := st.Enqueue(j.ID); err != nil {
			failErr(w, err)
			return
		}
		created = append(created, JobView{Job: j})
	}
	q := st.Queued()
	for i := range created {
		created[i] = view(st, created[i].Job, q)
	}
	writeJSON(w, http.StatusCreated, map[string]any{"jobs": created})
}

func cleanTitle(s string) string {
	s = strings.Join(strings.Fields(strings.ReplaceAll(s, "_", " ")), " ")
	if utf8.RuneCountInString(s) > 120 {
		s = string([]rune(s)[:120])
	}
	if s == "" {
		s = "Untitled recording"
	}
	return s
}

func jobFrom(w http.ResponseWriter, r *http.Request) (*store.Store, *store.Job, bool) {
	st, ok := getStore(w)
	if !ok {
		return nil, nil, false
	}
	j, err := st.Get(r.PathValue("id"))
	if err != nil {
		failErr(w, err)
		return nil, nil, false
	}
	return st, j, true
}

// Job handles /api/jobs/{id}: GET, PATCH {title, review_glossary}, DELETE.
func Job(w http.ResponseWriter, r *http.Request) {
	st, j, ok := jobFrom(w, r)
	if !ok {
		return
	}
	switch r.Method {
	case http.MethodGet, http.MethodHead:
		writeJSON(w, http.StatusOK, view(st, j, st.Queued()))
	case http.MethodPatch:
		var body struct {
			Title          *string `json:"title"`
			ReviewGlossary *string `json:"review_glossary"`
		}
		if !readJSON(w, r, &body) {
			return
		}
		if body.ReviewGlossary != nil && *body.ReviewGlossary != "" {
			p, err := engine.GlossaryPath(st, *body.ReviewGlossary)
			if err != nil {
				fail(w, http.StatusBadRequest, err.Error())
				return
			}
			if _, err := os.Stat(p); err != nil {
				fail(w, http.StatusBadRequest, "no such glossary")
				return
			}
		}
		j, err := st.Update(j.ID, func(j *store.Job) error {
			if body.Title != nil {
				j.Title = cleanTitle(*body.Title)
			}
			if body.ReviewGlossary != nil {
				j.ReviewGlossary = *body.ReviewGlossary
			}
			return nil
		})
		if err != nil {
			failErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, view(st, j, st.Queued()))
	case http.MethodDelete:
		if j.Status == store.StatusRunning {
			// the runner sees the folder vanish and stops the engine
			_ = os.WriteFile(st.CancelFile(j.ID), nil, 0o644)
		}
		if err := st.Delete(j.ID); err != nil {
			failErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"deleted": j.ID})
	default:
		methodNotAllowed(w)
	}
}

// Cancel handles POST /api/jobs/{id}/cancel.
func Cancel(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	st, j, ok := jobFrom(w, r)
	if !ok {
		return
	}
	switch j.Status {
	case store.StatusQueued:
		st.Dequeue(j.ID)
		now := time.Now().UTC()
		j, err := st.Update(j.ID, func(j *store.Job) error {
			if j.Status != store.StatusQueued {
				return errors.New("the job has already started")
			}
			j.Status = store.StatusCancelled
			j.FinishedAt = &now
			j.Progress = store.Progress{Stage: "cancelled", Detail: "Cancelled before it started"}
			return nil
		})
		if err != nil {
			fail(w, http.StatusConflict, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, view(st, j, st.Queued()))
	case store.StatusRunning:
		if err := os.WriteFile(st.CancelFile(j.ID), nil, 0o644); err != nil {
			failErr(w, err)
			return
		}
		j, err := st.Update(j.ID, func(j *store.Job) error {
			j.Progress.Detail = "Stopping…"
			return nil
		})
		if err != nil {
			failErr(w, err)
			return
		}
		writeJSON(w, http.StatusAccepted, view(st, j, st.Queued()))
	default:
		fail(w, http.StatusConflict, "only a queued or running job can be cancelled")
	}
}

// Retry handles POST /api/jobs/{id}/retry: run a finished, failed or
// cancelled job again, optionally with new settings. The old transcript
// and its review are replaced.
func Retry(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	st, j, ok := jobFrom(w, r)
	if !ok {
		return
	}
	var body struct {
		Settings *store.Settings `json:"settings"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if j.Status == store.StatusQueued || j.Status == store.StatusRunning {
		fail(w, http.StatusConflict, "this job is already queued or running")
		return
	}
	settings := j.Settings
	if body.Settings != nil {
		settings = *body.Settings
	}
	if err := ValidateSettings(st, &settings); err != nil {
		fail(w, http.StatusBadRequest, err.Error())
		return
	}
	j, err := st.Update(j.ID, func(j *store.Job) error {
		if j.Status == store.StatusQueued || j.Status == store.StatusRunning {
			return errors.New("this job is already queued or running")
		}
		j.Settings = settings
		j.Status = store.StatusQueued
		j.Error, j.Log, j.Summary, j.Outputs = "", nil, nil, nil
		j.HasAudio, j.HasPeaks = false, false
		j.StartedAt, j.FinishedAt = nil, nil
		j.Progress = store.Progress{Stage: "queued", Detail: "Waiting to start"}
		return nil
	})
	if err != nil {
		fail(w, http.StatusConflict, err.Error())
		return
	}
	os.RemoveAll(st.OutDir(j.ID))
	os.RemoveAll(st.MediaDir(j.ID))
	if err := st.Enqueue(j.ID); err != nil {
		failErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, view(st, j, st.Queued()))
}

func serveFile(w http.ResponseWriter, r *http.Request, path, ctype, downloadName string) {
	f, err := os.Open(path)
	if err != nil {
		fail(w, http.StatusNotFound, "not available yet")
		return
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil || fi.IsDir() {
		fail(w, http.StatusNotFound, "not available")
		return
	}
	if ctype != "" {
		w.Header().Set("Content-Type", ctype)
	}
	if downloadName != "" {
		w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": downloadName}))
	}
	w.Header().Set("Cache-Control", "private, no-cache")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	http.ServeContent(w, r, filepath.Base(path), fi.ModTime(), f)
}

// Audio streams the playback copy, with Range support for seeking.
func Audio(w http.ResponseWriter, r *http.Request) {
	st, j, ok := jobFrom(w, r)
	if !ok {
		return
	}
	serveFile(w, r, filepath.Join(st.MediaDir(j.ID), "playback.m4a"), "audio/mp4", "")
}

// Peaks serves the waveform envelope.
func Peaks(w http.ResponseWriter, r *http.Request) {
	st, j, ok := jobFrom(w, r)
	if !ok {
		return
	}
	serveFile(w, r, filepath.Join(st.MediaDir(j.ID), "peaks.json"), "application/json", "")
}

// Transcript serves the pipeline's JSON transcript.
func Transcript(w http.ResponseWriter, r *http.Request) {
	st, j, ok := jobFrom(w, r)
	if !ok {
		return
	}
	serveFile(w, r, st.TranscriptPath(j), "application/json; charset=utf-8", "")
}

var fileTypes = map[string]string{
	"txt": "text/plain; charset=utf-8", "srt": "application/x-subrip; charset=utf-8",
	"vtt": "text/vtt; charset=utf-8", "json": "application/json; charset=utf-8",
}

// File downloads one output: /api/jobs/{id}/files/{name} where name is
// "txt", "srt", "vtt" or "json", optionally prefixed "reviewed." for the
// corrected export, or "source" for the original upload.
func File(w http.ResponseWriter, r *http.Request) {
	st, j, ok := jobFrom(w, r)
	if !ok {
		return
	}
	name := r.PathValue("name")
	if name == "source" {
		serveFile(w, r, st.SourcePath(j), "application/octet-stream", j.FileName)
		return
	}
	reviewed := strings.HasPrefix(name, "reviewed.")
	ext := strings.TrimPrefix(name, "reviewed.")
	ctype, known := fileTypes[ext]
	if !known {
		fail(w, http.StatusNotFound, "unknown file")
		return
	}
	file := j.Stem + "." + ext
	nice := downloadBase(j.Title)
	if reviewed {
		file = j.Stem + ".reviewed." + ext
		nice += " (reviewed)"
	}
	inline := r.URL.Query().Get("inline") == "1"
	dl := nice + "." + ext
	if inline {
		dl = ""
	}
	serveFile(w, r, filepath.Join(st.OutDir(j.ID), file), ctype, dl)
}

func downloadBase(title string) string {
	s := store.SafeFileName(title)
	if s == "" {
		s = "transcript"
	}
	return s
}
