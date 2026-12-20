package api

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/meet"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

func meetServer(t *testing.T) (*httptest.Server, *store.Store) {
	t.Helper()
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	SetStore(st, false)
	SetMeetRunner(false)
	t.Cleanup(func() { SetStore(nil, true); SetMeetRunner(true) })
	mux := http.NewServeMux()
	mux.HandleFunc("/api/meetings", Meetings)
	mux.HandleFunc("/api/meetings/{id}", Meeting)
	mux.HandleFunc("/api/meetings/{id}/audio", MeetingAudio)
	mux.HandleFunc("/api/meetings/{id}/end", MeetingEnd)
	mux.HandleFunc("/api/meetings/{id}/notes", MeetingNotes)
	mux.HandleFunc("/api/meetings/{id}/export", MeetingExport)
	mux.HandleFunc("/api/meetings/{id}/events", MeetingEvents)
	mux.HandleFunc("/api/settings/notes", NoteSettings)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, st
}

func mcall(t *testing.T, method, url string, body any) (*http.Response, map[string]any) {
	t.Helper()
	var r io.Reader
	switch b := body.(type) {
	case nil:
	case []byte:
		r = bytes.NewReader(b)
	default:
		js, _ := json.Marshal(b)
		r = bytes.NewReader(js)
	}
	req, _ := http.NewRequest(method, url, r)
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	var out map[string]any
	_ = json.NewDecoder(res.Body).Decode(&out)
	return res, out
}

func TestCreateMeetingChecksItsSettings(t *testing.T) {
	srv, st := meetServer(t)
	for _, bad := range []map[string]any{
		{"mode": "phone"},
		{"mode": "room", "channels": 2},
		{"mode": "call", "channels": 3},
		{"mode": "room", "model": "whisper-large-v3-onnx"},
		{"mode": "room", "glossary": "Nope"},
	} {
		res, out := mcall(t, "POST", srv.URL+"/api/meetings", bad)
		if res.StatusCode != 400 {
			t.Errorf("%v: %d %v", bad, res.StatusCode, out)
		}
	}
	res, out := mcall(t, "POST", srv.URL+"/api/meetings", map[string]any{"mode": "call", "channels": 2})
	if res.StatusCode != 201 {
		t.Fatalf("%d %v", res.StatusCode, out)
	}
	id := out["id"].(string)
	if out["title_auto"] != true || !strings.HasPrefix(out["title"].(string), "Meeting, ") {
		t.Errorf("default title: %v", out["title"])
	}
	labels := out["channel_labels"].([]any)
	if len(labels) != 2 || labels[0] != "You" || labels[1] != "Others" {
		t.Errorf("labels %v", labels)
	}
	var cfg meet.LiveConfig
	b, _ := os.ReadFile(filepath.Join(meet.LiveDir(st, id), "config.json"))
	if json.Unmarshal(b, &cfg) != nil || cfg.Channels != 2 || cfg.Model != "parakeet-onnx" || cfg.Language != "en" {
		t.Errorf("live config %s", b)
	}
}

func TestMeetingAudioOffsets(t *testing.T) {
	srv, st := meetServer(t)
	_, out := mcall(t, "POST", srv.URL+"/api/meetings", map[string]any{"mode": "room", "title": "Standup"})
	id := out["id"].(string)
	base := srv.URL + "/api/meetings/" + id + "/audio?offset="
	res, out := mcall(t, "POST", base+"0", make([]byte, 3200))
	if res.StatusCode != 200 || out["bytes"].(float64) != 3200 {
		t.Fatalf("%d %v", res.StatusCode, out)
	}
	res, out = mcall(t, "POST", base+"0", make([]byte, 3200)) // a retry
	if res.StatusCode != 200 || out["bytes"].(float64) != 3200 {
		t.Fatalf("retry: %d %v", res.StatusCode, out)
	}
	res, out = mcall(t, "POST", base+"9600", make([]byte, 3200)) // a gap
	if res.StatusCode != 409 || out["bytes"].(float64) != 3200 {
		t.Fatalf("gap: %d %v", res.StatusCode, out)
	}
	res, _ = mcall(t, "POST", base+"x", make([]byte, 2))
	if res.StatusCode != 400 {
		t.Errorf("bad offset: %d", res.StatusCode)
	}
	// the growing recording plays as WAV, Range included
	req, _ := http.NewRequest("GET", srv.URL+"/api/meetings/"+id+"/audio", nil)
	req.Header.Set("Range", "bytes=0-43")
	r2, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	head, _ := io.ReadAll(r2.Body)
	r2.Body.Close()
	if r2.StatusCode != 206 || string(head[:4]) != "RIFF" || len(head) != 44 {
		t.Errorf("wav head: %d %q", r2.StatusCode, head[:4])
	}
	// after the end, no more audio is accepted
	mcall(t, "POST", srv.URL+"/api/meetings/"+id+"/end", nil)
	res, _ = mcall(t, "POST", base+"3200", make([]byte, 3200))
	if res.StatusCode != 409 {
		t.Errorf("audio after end: %d", res.StatusCode)
	}
	m, _ := meet.Get(st, id)
	if m.Status != meet.StatusFinishing || !fileExists(filepath.Join(meet.LiveDir(st, id), "stop")) {
		t.Errorf("end: %s", m.Status)
	}
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

func TestNotesAndExport(t *testing.T) {
	srv, st := meetServer(t)
	_, out := mcall(t, "POST", srv.URL+"/api/meetings", map[string]any{"mode": "room", "title": "Planning"})
	id := out["id"].(string)
	res, out := mcall(t, "POST", srv.URL+"/api/meetings/"+id+"/notes", map[string]any{"kind": "note", "text": "Ask about rent", "at": 65.2})
	if res.StatusCode != 201 {
		t.Fatalf("%d %v", res.StatusCode, out)
	}
	mcall(t, "POST", srv.URL+"/api/meetings/"+id+"/notes", map[string]any{"kind": "mark", "at": 70})
	res, _ = mcall(t, "POST", srv.URL+"/api/meetings/"+id+"/notes", map[string]any{"kind": "note", "text": "  "})
	if res.StatusCode != 400 {
		t.Errorf("empty note: %d", res.StatusCode)
	}
	os.WriteFile(filepath.Join(meet.LiveDir(st, id), "segments.jsonl"),
		[]byte(`{"id":0,"start":1,"end":3,"text":"We need a new venue."}`+"\n"), 0o644)
	r, err := http.Get(srv.URL + "/api/meetings/" + id + "/export?format=md")
	if err != nil {
		t.Fatal(err)
	}
	md, _ := io.ReadAll(r.Body)
	r.Body.Close()
	for _, want := range []string{"# Planning", "(1:05) Ask about rent", "(1:10) Marked as important", "[0:01] We need a new venue."} {
		if !strings.Contains(string(md), want) {
			t.Errorf("export lacks %q:\n%s", want, md)
		}
	}
	res, out = mcall(t, "DELETE", srv.URL+"/api/meetings/"+id+"/notes?id=1", nil)
	if res.StatusCode != 200 || len(out["notes"].([]any)) != 1 {
		t.Errorf("delete note: %v", out)
	}
}

func TestMeetingEventsStreamNewText(t *testing.T) {
	old := MeetingPoll
	MeetingPoll = 10 * time.Millisecond
	t.Cleanup(func() { MeetingPoll = old })
	srv, st := meetServer(t)
	_, out := mcall(t, "POST", srv.URL+"/api/meetings", map[string]any{"mode": "room"})
	id := out["id"].(string)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", srv.URL+"/api/meetings/"+id+"/events", nil)
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	sc := bufio.NewScanner(res.Body)
	sc.Buffer(make([]byte, 1<<16), 1<<20)
	next := func() (string, map[string]any) {
		var ev string
		for sc.Scan() {
			line := sc.Text()
			if strings.HasPrefix(line, "event: ") {
				ev = line[7:]
			} else if strings.HasPrefix(line, "data: ") {
				var d map[string]any
				json.Unmarshal([]byte(line[6:]), &d)
				return ev, d
			}
		}
		t.Fatal("stream ended")
		return "", nil
	}
	if ev, d := next(); ev != "snapshot" || d["status"] != "live" {
		t.Fatalf("%s %v", ev, d)
	}
	live := meet.LiveDir(st, id)
	os.WriteFile(filepath.Join(live, "partial.json"), []byte(`{"text":"So the","start":0.5}`), 0o644)
	if ev, d := next(); ev != "partial" || d["text"] != "So the" {
		t.Fatalf("%s %v", ev, d)
	}
	os.WriteFile(filepath.Join(live, "segments.jsonl"), []byte(`{"id":0,"start":0.5,"end":2,"text":"So the plan works."}`+"\n"), 0o644)
	ev, d := next()
	for ev != "segments" {
		ev, d = next()
	}
	segs := d["segments"].([]any)
	if len(segs) != 1 || segs[0].(map[string]any)["text"] != "So the plan works." {
		t.Fatalf("%v", d)
	}
}

func TestNoteSettingsHideTheKey(t *testing.T) {
	srv, _ := meetServer(t)
	t.Setenv("GROQ_API_KEY", "")
	res, out := mcall(t, "PUT", srv.URL+"/api/settings/notes", map[string]any{"provider": "groq", "api_key": "gsk_123"})
	if res.StatusCode != 200 || out["key_set"] != true || out["ready"] != true {
		t.Fatalf("%v", out)
	}
	b, _ := json.Marshal(out)
	if strings.Contains(string(b), "gsk_123") {
		t.Fatal("key returned to the browser")
	}
	res, _ = mcall(t, "PUT", srv.URL+"/api/settings/notes", map[string]any{"provider": "bard"})
	if res.StatusCode != 400 {
		t.Errorf("unknown provider: %d", res.StatusCode)
	}
}
