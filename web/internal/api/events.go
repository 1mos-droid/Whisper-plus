package api

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// EventPoll is how often the stream checks the version file. Changes may
// come from another process (in `next dev` the runner can live in a
// different route's process), so it watches the disk, not a channel.
var EventPoll = 250 * time.Millisecond

// Events streams job changes as Server-Sent Events:
//
//	event: snapshot  data: {"jobs": [...], "queue": [...]}   (once, on connect)
//	event: job       data: {job}                              (created or changed)
//	event: delete    data: {"id": "..."}
//	event: queue     data: {"queue": ["id", ...]}             (order changed)
//	event: library   data: {}                                 (glossaries changed)
//	event: engine    data: {"alive": true, ...}               (runner status)
func Events(w http.ResponseWriter, r *http.Request) {
	st, ok := getStore(w)
	if !ok {
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		fail(w, http.StatusInternalServerError, "streaming unsupported")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache, no-transform")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	send := func(event string, v any) bool {
		b, err := json.Marshal(v)
		if err != nil {
			return false
		}
		if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b); err != nil {
			return false
		}
		flusher.Flush()
		return true
	}
	streamEvents(r.Context(), st, send)
}

func streamEvents(ctx context.Context, st *store.Store, send func(string, any) bool) {
	// retry hint for EventSource reconnects
	seen := map[string]string{}
	jobs, _ := st.List()
	queue := st.Queued()
	views := make([]JobView, 0, len(jobs))
	for _, j := range jobs {
		views = append(views, view(st, j, queue))
		if fp, ok := st.Stat(j.ID); ok {
			seen[j.ID] = fp
		}
	}
	engineStatus := func() map[string]any {
		s, alive := engine.ReadStatus(st)
		return map[string]any{"alive": alive, "worker": s.WorkerPID != 0, "current_job": s.CurrentJob}
	}
	if !send("snapshot", map[string]any{"jobs": views, "queue": queue, "engine": engineStatus()}) {
		return
	}
	version := st.Version()
	lastQueue := strings.Join(queue, ",")
	lastGloss := glossStamp(st)
	lastEngine, _ := json.Marshal(engineStatus())

	tick := time.NewTicker(EventPoll)
	defer tick.Stop()
	ping := time.NewTicker(15 * time.Second)
	defer ping.Stop()
	slow := time.NewTicker(3 * time.Second)
	defer slow.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ping.C:
			if !send("ping", map[string]int64{"t": time.Now().Unix()}) {
				return
			}
		case <-slow.C:
			es := engineStatus()
			if b, _ := json.Marshal(es); string(b) != string(lastEngine) {
				lastEngine = b
				if !send("engine", es) {
					return
				}
			}
		case <-tick.C:
			v := st.Version()
			if v == version {
				continue
			}
			version = v
			queue := st.Queued()
			present := map[string]bool{}
			for _, id := range st.IDs() {
				present[id] = true
				fp, ok := st.Stat(id)
				if !ok || seen[id] == fp {
					continue
				}
				j, err := st.Get(id)
				if err != nil {
					continue
				}
				seen[id] = fp
				if !send("job", view(st, j, queue)) {
					return
				}
			}
			for id := range seen {
				if !present[id] {
					delete(seen, id)
					if !send("delete", map[string]string{"id": id}) {
						return
					}
				}
			}
			if q := strings.Join(queue, ","); q != lastQueue {
				lastQueue = q
				if !send("queue", map[string]any{"queue": queue}) {
					return
				}
			}
			if g := glossStamp(st); g != lastGloss {
				lastGloss = g
				if !send("library", map[string]any{}) {
					return
				}
			}
		}
	}
}

func glossStamp(st *store.Store) string {
	entries, _ := os.ReadDir(st.GlossaryDir())
	var b strings.Builder
	for _, e := range entries {
		if fi, err := os.Stat(filepath.Join(st.GlossaryDir(), e.Name())); err == nil {
			fmt.Fprintf(&b, "%s:%d:%d;", e.Name(), fi.Size(), fi.ModTime().UnixNano())
		}
	}
	return b.String()
}
