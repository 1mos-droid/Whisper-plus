// Package api holds every HTTP handler. The app/api/**/route.go files are
// one-line adapters onto these functions, so the handlers can be tested
// with net/http/httptest without running Next.js.
package api

import (
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// Store opens the data folder and makes sure a job runner exists. Tests
// replace it with SetStore.
var (
	storeMu   sync.Mutex
	testStore *store.Store
	noRunner  bool
)

// SetStore makes every handler use st; withRunner=false never starts the
// job runner (tests drive the queue themselves).
func SetStore(st *store.Store, withRunner bool) {
	storeMu.Lock()
	defer storeMu.Unlock()
	testStore, noRunner = st, !withRunner
}

func getStore(w http.ResponseWriter) (*store.Store, bool) {
	storeMu.Lock()
	st, skip := testStore, noRunner
	storeMu.Unlock()
	if st == nil {
		var err error
		st, err = store.Default()
		if err != nil {
			fail(w, http.StatusInternalServerError, "data folder unavailable: "+err.Error())
			return nil, false
		}
	}
	if !skip {
		engine.Ensure(st)
	}
	return st, true
}

// ---------------------------------------------------------------- replies

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(code)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		log.Printf("whisperplus: writing response: %v", err)
	}
}

func fail(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}

func failErr(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, store.ErrNotFound):
		fail(w, http.StatusNotFound, "not found")
	default:
		fail(w, http.StatusInternalServerError, err.Error())
	}
}

// readJSON decodes a small JSON object body into v.
func readJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
	b, err := io.ReadAll(r.Body)
	if err != nil {
		fail(w, http.StatusRequestEntityTooLarge, "request too large")
		return false
	}
	if strings.TrimSpace(string(b)) == "" {
		b = []byte("{}")
	}
	if err := json.Unmarshal(b, v); err != nil {
		fail(w, http.StatusBadRequest, "expected a JSON object: "+err.Error())
		return false
	}
	return true
}

func methodNotAllowed(w http.ResponseWriter) {
	fail(w, http.StatusMethodNotAllowed, "method not allowed")
}
