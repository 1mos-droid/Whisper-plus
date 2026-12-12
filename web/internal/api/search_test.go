package api

import (
	"net/http"
	"net/url"
	"strings"
	"testing"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

func TestSearchAcrossTranscripts(t *testing.T) {
	srv, st := testServer(t)
	id := finished(t, srv, st)
	search := func(q string) map[string]any {
		t.Helper()
		code, r := call(t, "GET", srv.URL+"/api/search?q="+url.QueryEscape(q), nil)
		if code != 200 {
			t.Fatalf("search %q: %d %v", q, code, r)
		}
		return r
	}
	hits := func(r map[string]any) []map[string]any {
		var out []map[string]any
		for _, h := range r["hits"].([]any) {
			out = append(out, h.(map[string]any))
		}
		return out
	}

	// every word must be in the sentence, in any order and any case
	r := search("WELCOME morning")
	h := hits(r)
	if len(h) != 1 || h[0]["job_id"] != id || h[0]["title"] != "Week 3: lecture" || h[0]["start"] != 0.5 || h[0]["speaker"] != "Speaker 1" {
		t.Fatalf("hits: %v", h)
	}
	if m := h[0]["marks"].([]any); len(m) != 2 || m[0].([]any)[0] != 5.0 || m[1].([]any)[0] != 14.0 {
		t.Fatalf("marks: %v", m)
	}
	if r["searched"] != 1.0 {
		t.Fatalf("searched: %v", r["searched"])
	}
	if len(hits(search("welcome Ama"))) != 0 {
		t.Fatal("words from two different sentences matched one")
	}
	if len(hits(search("   "))) != 0 {
		t.Fatal("blank search matched")
	}

	// corrections and speaker names are searched and shown
	base := srv.URL + "/api/jobs/" + id + "/review"
	call(t, "POST", base+"/correct", map[string]any{"target": map[string]any{"kind": "words", "start": 5, "end": 5}, "edited": "CHEMSA"})
	call(t, "POST", base+"/speakers", map[string]string{"label": "Speaker 2", "name": "Ama Owusu"})
	h = hits(search("chemsa"))
	if len(h) != 1 || h[0]["fix"] != true || h[0]["original"] != "Campsa" || h[0]["start"] != 2.0 {
		t.Fatalf("correction hit: %v", h)
	}
	if h = hits(search("thank")); len(h) != 1 || h[0]["speaker"] != "Ama Owusu" {
		t.Fatalf("speaker name: %v", h)
	}

	// unfinished recordings aren't searched; deleted ones disappear
	other := createJob(t, srv)
	if r := search("morning"); r["searched"] != 1.0 {
		t.Fatalf("queued job searched: %v", r)
	}
	st.Delete(other)
	st.Update(id, func(j *store.Job) error { j.Status = store.StatusFailed; return nil })
	if len(hits(search("morning"))) != 0 {
		t.Fatal("a failed job's old transcript was searched")
	}

	code, r := call(t, "GET", srv.URL+"/api/search?q="+strings.Repeat("a", 201), nil)
	if code != http.StatusBadRequest {
		t.Fatalf("long query: %d %v", code, r)
	}
	code, _ = call(t, "POST", srv.URL+"/api/search?q=x", nil)
	if code != http.StatusMethodNotAllowed {
		t.Fatalf("POST: %d", code)
	}
}

func TestMatchAll(t *testing.T) {
	marks, ok := matchAll("Schrödinger's equation, Schrödinger again", []string{"schrödinger", "equation"})
	if !ok || len(marks) != 3 || marks[0] != [2]int{0, 11} || marks[1] != [2]int{14, 22} || marks[2] != [2]int{24, 35} {
		t.Fatalf("marks %v %v", marks, ok)
	}
	// overlapping terms highlight once
	if m, _ := matchAll("eigenvalue", []string{"eigen", "value", "genva"}); len(m) != 1 || m[0] != [2]int{0, 10} {
		t.Fatalf("merge: %v", m)
	}
	if got := searchTerms(`"Second law", 1.5 x-ray don't`); strings.Join(got, "|") != "second|law|1.5|x-ray|don't" {
		t.Fatalf("terms: %v", got)
	}
}
