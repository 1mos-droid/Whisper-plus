package api

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// DoctorTTL is how long a health check result is reused.
var DoctorTTL = 10 * time.Minute

type doctorCache struct {
	At     time.Time       `json:"at"`
	Report json.RawMessage `json:"report"`
	Error  string          `json:"error,omitempty"`
}

func runDoctor(ctx context.Context, st *store.Store, refresh bool) doctorCache {
	path := filepath.Join(st.Root, "doctor.json")
	var c doctorCache
	if !refresh {
		if b, err := os.ReadFile(path); err == nil && json.Unmarshal(b, &c) == nil &&
			time.Since(c.At) < DoctorTTL && c.Error == "" {
			return c
		}
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	raw, err := engine.OneShot(ctx, map[string]any{"op": "doctor"})
	c = doctorCache{At: time.Now().UTC(), Report: raw}
	if err != nil {
		c.Error = err.Error()
		c.Report = nil
	}
	if b, err := json.Marshal(c); err == nil {
		_ = store.AtomicWrite(path, b)
	}
	return c
}

// System handles GET /api/system: models, languages, the engine's health
// (python, ffmpeg, packages, downloaded models) and the runner's state.
// ?refresh=1 re-runs the health check.
func System(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		methodNotAllowed(w)
		return
	}
	st, ok := getStore(w)
	if !ok {
		return
	}
	status, alive := engine.ReadStatus(st)
	doc := runDoctor(r.Context(), st, r.URL.Query().Get("refresh") == "1")
	jobs, _ := st.List()
	counts := map[string]int{}
	var audioSeconds float64
	for _, j := range jobs {
		counts[j.Status]++
		if j.Summary != nil {
			audioSeconds += j.Summary.Duration
		}
	}
	py, _, _ := engine.PythonCommand()
	writeJSON(w, http.StatusOK, map[string]any{
		"models":    engine.Models,
		"languages": engine.Languages,
		"formats":   engine.Formats,
		"engine": map[string]any{
			"alive": alive, "pid": status.PID, "since": status.Since, "worker_pid": status.WorkerPID,
			"current_job": status.CurrentJob, "python": py, "go": runtime.Version(),
			"os": runtime.GOOS + "/" + runtime.GOARCH,
		},
		"doctor":            doc,
		"jobs":              counts,
		"audio_seconds":     audioSeconds,
		"queue":             st.Queued(),
		"max_upload_mb":     MaxUploadBytes() >> 20,
		"data_dir":          st.Root,
		"accepted_suffixes": acceptedSuffixes(),
	})
}

func acceptedSuffixes() []string {
	out := make([]string, 0, len(AudioExt))
	for k := range AudioExt {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
