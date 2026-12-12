package api

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// testServer routes like app/api/**/route.go does.
func testServer(t *testing.T) (*httptest.Server, *store.Store) {
	t.Helper()
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	SetStore(st, false) // no runner: tests drive job states themselves
	t.Cleanup(func() { SetStore(nil, true) })
	mux := http.NewServeMux()
	mux.HandleFunc("/api/jobs", Jobs)
	mux.HandleFunc("/api/jobs/{id}", Job)
	mux.HandleFunc("/api/jobs/{id}/cancel", Cancel)
	mux.HandleFunc("/api/jobs/{id}/retry", Retry)
	mux.HandleFunc("/api/jobs/{id}/audio", Audio)
	mux.HandleFunc("/api/jobs/{id}/peaks", Peaks)
	mux.HandleFunc("/api/jobs/{id}/transcript", Transcript)
	mux.HandleFunc("/api/jobs/{id}/files/{name}", File)
	mux.HandleFunc("/api/jobs/{id}/review", Review)
	mux.HandleFunc("/api/jobs/{id}/review/correct", ReviewCorrect)
	mux.HandleFunc("/api/jobs/{id}/review/revert", ReviewRevert)
	mux.HandleFunc("/api/jobs/{id}/review/activity", ReviewActivity)
	mux.HandleFunc("/api/jobs/{id}/review/speakers", ReviewSpeakers)
	mux.HandleFunc("/api/events", Events)
	mux.HandleFunc("/api/glossaries", Glossaries)
	mux.HandleFunc("/api/glossaries/{name}", GlossaryItem)
	mux.HandleFunc("/api/search", Search)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, st
}

func upload(t *testing.T, url string, settings string, files map[string]string) (*http.Response, map[string]any) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	if settings != "" {
		mw.WriteField("settings", settings)
	}
	for name, content := range files {
		fw, _ := mw.CreateFormFile("file", name)
		fw.Write([]byte(content))
	}
	mw.Close()
	resp, err := http.Post(url+"/api/jobs", mw.FormDataContentType(), &buf)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var body map[string]any
	json.NewDecoder(resp.Body).Decode(&body)
	return resp, body
}

func call(t *testing.T, method, url string, body any) (int, map[string]any) {
	t.Helper()
	var r io.Reader
	if body != nil {
		b, _ := json.Marshal(body)
		r = bytes.NewReader(b)
	}
	req, _ := http.NewRequest(method, url, r)
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out map[string]any
	json.NewDecoder(resp.Body).Decode(&out)
	return resp.StatusCode, out
}

func TestUploadCreatesQueuedJobs(t *testing.T) {
	srv, st := testServer(t)
	resp, body := upload(t, srv.URL, `{"model":"parakeet-onnx","language":"en","diarize":true,"num_speakers":2,"formats":["srt"]}`,
		map[string]string{"../../evil lecture.mp3": "ID3audio", "memo.m4a": "audio"})
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("status %d: %v", resp.StatusCode, body)
	}
	jobs := body["jobs"].([]any)
	if len(jobs) != 2 {
		t.Fatalf("want 2 jobs, got %d", len(jobs))
	}
	var lecture map[string]any
	for _, j := range jobs {
		if m := j.(map[string]any); m["file_name"] == "evil lecture.mp3" {
			lecture = m
		}
	}
	if lecture == nil {
		t.Fatalf("path in upload name not stripped: %v", jobs)
	}
	if lecture["title"] != "evil lecture" || lecture["stem"] != "evil_lecture" || lecture["status"] != "queued" {
		t.Fatalf("job fields wrong: %v", lecture)
	}
	set := lecture["settings"].(map[string]any)
	if f := set["formats"].([]any); len(f) != 2 || f[1] != "json" {
		t.Fatalf("json must always be written (review needs it): %v", f)
	}
	if lecture["queue_position"].(float64) < 1 {
		t.Fatalf("queue position missing: %v", lecture)
	}
	id := lecture["id"].(string)
	b, err := os.ReadFile(filepath.Join(st.SourceDir(id), "evil lecture.mp3"))
	if err != nil || string(b) != "ID3audio" {
		t.Fatalf("source not stored where expected: %v", err)
	}
	if len(st.Queued()) != 2 {
		t.Fatal("jobs not queued")
	}
	code, list := call(t, "GET", srv.URL+"/api/jobs", nil)
	if code != 200 || len(list["jobs"].([]any)) != 2 {
		t.Fatalf("list wrong: %d %v", code, list)
	}
}

func TestUploadRefusesBadInput(t *testing.T) {
	srv, st := testServer(t)
	cases := []struct {
		settings string
		files    map[string]string
		code     int
		msg      string
	}{
		{"", map[string]string{"notes.pdf": "x"}, 415, "isn't an audio"},
		{`{"model":"gpt-9"}`, map[string]string{"a.mp3": "x"}, 400, "unknown model"},
		{`{"vad_threshold": 1.5}`, map[string]string{"a.mp3": "x"}, 400, "speech threshold"},
		{`{"vad_threshold": 0.4, "skip_check_threshold": 0.4}`, map[string]string{"a.mp3": "x"}, 400, "lower than"},
		{`{"diarize": true, "num_speakers": 0}`, map[string]string{"a.mp3": "x"}, 400, "speakers"},
		{`{"glossary": "Nope"}`, map[string]string{"a.mp3": "x"}, 400, "doesn't exist"},
		{`{"glossary": "../x"}`, map[string]string{"a.mp3": "x"}, 400, "invalid glossary"},
		{`{"formats": ["docx"]}`, map[string]string{"a.mp3": "x"}, 400, "unknown format"},
		{`{not json`, map[string]string{"a.mp3": "x"}, 400, "not valid JSON"},
		{"", map[string]string{"a.mp3": ""}, 400, "empty"},
		{"", map[string]string{}, 400, "no file"},
	}
	for _, c := range cases {
		resp, body := upload(t, srv.URL, c.settings, c.files)
		if resp.StatusCode != c.code || !strings.Contains(body["error"].(string), c.msg) {
			t.Errorf("%s %v: got %d %v", c.settings, c.files, resp.StatusCode, body)
		}
	}
	if ids := st.IDs(); len(ids) != 0 {
		t.Fatalf("refused uploads left %d job folders behind", len(ids))
	}
	if len(st.Queued()) != 0 {
		t.Fatal("refused upload was queued")
	}
}

func TestUploadSizeLimit(t *testing.T) {
	srv, st := testServer(t)
	t.Setenv("WHISPERPLUS_MAX_UPLOAD_MB", "1")
	resp, body := upload(t, srv.URL, "", map[string]string{"big.wav": strings.Repeat("x", 1<<20+10)})
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("got %d %v", resp.StatusCode, body)
	}
	if len(st.IDs()) != 0 {
		t.Fatal("oversized upload left a folder")
	}
}

func createJob(t *testing.T, srv *httptest.Server) string {
	t.Helper()
	_, body := upload(t, srv.URL, "", map[string]string{"talk.mp3": "audio"})
	return body["jobs"].([]any)[0].(map[string]any)["id"].(string)
}

func TestJobLifecycle(t *testing.T) {
	srv, st := testServer(t)
	id := createJob(t, srv)

	code, j := call(t, "PATCH", srv.URL+"/api/jobs/"+id, map[string]string{"title": "  Week 3   lecture "})
	if code != 200 || j["title"] != "Week 3 lecture" {
		t.Fatalf("rename: %d %v", code, j)
	}
	code, _ = call(t, "POST", srv.URL+"/api/jobs/"+id+"/retry", nil)
	if code != http.StatusConflict {
		t.Fatalf("retrying a queued job should conflict, got %d", code)
	}
	code, j = call(t, "POST", srv.URL+"/api/jobs/"+id+"/cancel", nil)
	if code != 200 || j["status"] != "cancelled" || len(st.Queued()) != 0 {
		t.Fatalf("cancel queued: %d %v", code, j)
	}
	code, _ = call(t, "POST", srv.URL+"/api/jobs/"+id+"/cancel", nil)
	if code != http.StatusConflict {
		t.Fatalf("cancelling twice should conflict, got %d", code)
	}
	code, j = call(t, "POST", srv.URL+"/api/jobs/"+id+"/retry",
		map[string]any{"settings": map[string]any{"model": "whisper-large-v3-onnx", "language": ""}})
	if code != 200 || j["status"] != "queued" || j["settings"].(map[string]any)["model"] != "whisper-large-v3-onnx" {
		t.Fatalf("retry with new settings: %d %v", code, j)
	}

	// running: cancel asks the runner, through a marker file
	st.Dequeue(id)
	st.Update(id, func(j *store.Job) error { j.Status = store.StatusRunning; return nil })
	code, _ = call(t, "POST", srv.URL+"/api/jobs/"+id+"/cancel", nil)
	if _, err := os.Stat(st.CancelFile(id)); code != http.StatusAccepted || err != nil {
		t.Fatalf("cancel running: %d, marker %v", code, err)
	}

	code, _ = call(t, "DELETE", srv.URL+"/api/jobs/"+id, nil)
	if code != 200 {
		t.Fatalf("delete: %d", code)
	}
	code, _ = call(t, "GET", srv.URL+"/api/jobs/"+id, nil)
	if code != 404 {
		t.Fatalf("deleted job still served: %d", code)
	}
	for _, bad := range []string{"..", "j..%2f..%2fetc", "notanid", "j" + strings.Repeat("a", 60)} {
		if code, _ := call(t, "GET", srv.URL+"/api/jobs/"+bad, nil); code != 404 {
			t.Errorf("id %q: want 404, got %d", bad, code)
		}
	}
}

// finished makes a job look transcribed, with the review fixture.
func finished(t *testing.T, srv *httptest.Server, st *store.Store) string {
	t.Helper()
	id := createJob(t, srv)
	st.Dequeue(id)
	b, err := os.ReadFile("../review/testdata/talk.json")
	if err != nil {
		t.Fatal(err)
	}
	os.MkdirAll(st.OutDir(id), 0o755)
	os.WriteFile(filepath.Join(st.OutDir(id), "talk.json"), b, 0o644)
	os.WriteFile(filepath.Join(st.OutDir(id), "talk.srt"), []byte("1\n00:00:00,500 --> 00:00:02,700\nGood morning\n"), 0o644)
	os.MkdirAll(st.MediaDir(id), 0o755)
	os.WriteFile(filepath.Join(st.MediaDir(id), "playback.m4a"), bytes.Repeat([]byte("a"), 1000), 0o644)
	st.Update(id, func(j *store.Job) error {
		j.Status, j.HasAudio, j.Title = store.StatusDone, true, "Week 3: lecture"
		return nil
	})
	return id
}

func TestFilesAndAudio(t *testing.T) {
	srv, st := testServer(t)
	id := finished(t, srv, st)

	resp, _ := http.Get(srv.URL + "/api/jobs/" + id + "/files/srt")
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 || !strings.Contains(string(b), "Good morning") {
		t.Fatalf("srt download: %d %s", resp.StatusCode, b)
	}
	if cd := resp.Header.Get("Content-Disposition"); !strings.Contains(cd, `Week 3_ lecture.srt`) {
		t.Fatalf("download name not from the title: %q", cd)
	}
	for _, bad := range []string{"..%2Fjob.json", "exe", "reviewed.docx", "talk.json"} {
		resp, _ := http.Get(srv.URL + "/api/jobs/" + id + "/files/" + bad)
		resp.Body.Close()
		if resp.StatusCode != 404 {
			t.Errorf("file %q: want 404, got %d", bad, resp.StatusCode)
		}
	}
	req, _ := http.NewRequest("GET", srv.URL+"/api/jobs/"+id+"/audio", nil)
	req.Header.Set("Range", "bytes=100-199")
	resp, _ = http.DefaultClient.Do(req)
	b, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusPartialContent || len(b) != 100 || resp.Header.Get("Content-Type") != "audio/mp4" {
		t.Fatalf("range request: %d len %d %q", resp.StatusCode, len(b), resp.Header.Get("Content-Type"))
	}
	resp, _ = http.Get(srv.URL + "/api/jobs/" + id + "/peaks")
	resp.Body.Close()
	if resp.StatusCode != 404 {
		t.Fatalf("missing peaks should be 404, got %d", resp.StatusCode)
	}
}

func TestReviewOverHTTP(t *testing.T) {
	srv, st := testServer(t)
	id := finished(t, srv, st)
	base := srv.URL + "/api/jobs/" + id + "/review"

	code, r := call(t, "GET", base+"?open=1", nil)
	if code != 200 {
		t.Fatalf("state: %d %v", code, r)
	}
	state := r["state"].(map[string]any)
	if len(state["words"].([]any)) != 11 || state["has_audio"] != true {
		t.Fatalf("state wrong: %v", state)
	}
	code, r = call(t, "POST", base+"/correct", map[string]any{
		"target": map[string]any{"kind": "words", "start": 5, "end": 5}, "edited": "CHEMSA",
		"activity": map[string]any{"active": 4, "listening": 1}})
	if code != 200 || r["correction"].(map[string]any)["original"] != "Campsa" {
		t.Fatalf("correct: %d %v", code, r)
	}
	timing := r["state"].(map[string]any)["timing"].(map[string]any)
	if timing["first_edit_active_seconds"] != 4.0 {
		t.Fatalf("pending activity must count before the first edit: %v", timing)
	}
	code, r = call(t, "POST", base+"/correct", map[string]any{
		"target": map[string]any{"kind": "words", "start": 9, "end": 99}, "edited": "x"})
	if code != 400 || !strings.Contains(r["error"].(string), "outside") {
		t.Fatalf("bad range: %d %v", code, r)
	}
	code, r = call(t, "POST", base+"/correct", map[string]any{
		"target": map[string]any{"kind": "words", "start": 5, "end": 5}, "edited": "CHEMSA", "add_to_glossary": true})
	if code != 400 || !strings.Contains(r["error"].(string), "glossary") {
		t.Fatalf("glossary without one chosen: %d %v", code, r)
	}
	code, r = call(t, "POST", base+"/speakers", map[string]string{"label": "Speaker 1", "name": "Dr Mensah"})
	if code != 200 || r["state"].(map[string]any)["speaker_names"].(map[string]any)["Speaker 1"] != "Dr Mensah" {
		t.Fatalf("rename speaker: %d %v", code, r)
	}
	code, r = call(t, "POST", base+"/activity", map[string]any{"active": 5, "listening": 2})
	if code != 200 || r["timing"].(map[string]any)["active_seconds"] != 9.0 {
		t.Fatalf("activity: %d %v", code, r)
	}
	code, r = call(t, "POST", base+"/revert", map[string]any{"id": 1})
	if code != 200 || len(r["state"].(map[string]any)["corrections"].([]any)) != 0 {
		t.Fatalf("revert: %d %v", code, r)
	}
	code, _ = call(t, "POST", base+"/revert", map[string]any{"id": 1})
	if code != 404 {
		t.Fatalf("revert missing: %d", code)
	}
	// with a review glossary chosen, the term goes in
	call(t, "POST", srv.URL+"/api/glossaries", map[string]any{"name": "Course", "terms": []string{"Legon"}})
	code, _ = call(t, "PATCH", srv.URL+"/api/jobs/"+id, map[string]string{"review_glossary": "Course"})
	if code != 200 {
		t.Fatalf("set review glossary: %d", code)
	}
	code, r = call(t, "POST", base+"/correct", map[string]any{
		"target": map[string]any{"kind": "words", "start": 5, "end": 5}, "edited": "CHEMSA", "add_to_glossary": true})
	if code != 200 || r["correction"].(map[string]any)["added_to_glossary"] != true {
		t.Fatalf("add to glossary: %d %v", code, r)
	}
	_, g := call(t, "GET", srv.URL+"/api/glossaries/Course", nil)
	if terms := g["terms"].([]any); len(terms) != 2 || terms[1] != "CHEMSA" {
		t.Fatalf("glossary not updated: %v", g)
	}

	// a job without a transcript can't be reviewed
	other := createJob(t, srv)
	code, _ = call(t, "GET", srv.URL+"/api/jobs/"+other+"/review", nil)
	if code != http.StatusConflict {
		t.Fatalf("review before transcript: %d", code)
	}
}

func TestGlossaries(t *testing.T) {
	srv, _ := testServer(t)
	code, g := call(t, "POST", srv.URL+"/api/glossaries", map[string]any{
		"name": "CHEM 101", "terms": []string{" CHEMSA ", "chemsa", "", "# comment", "Kwame  Nkrumah"}})
	if code != 201 {
		t.Fatalf("create: %d %v", code, g)
	}
	if terms := g["terms"].([]any); len(terms) != 2 || terms[1] != "Kwame Nkrumah" {
		t.Fatalf("terms not cleaned: %v", terms)
	}
	code, _ = call(t, "POST", srv.URL+"/api/glossaries", map[string]any{"name": "CHEM 101"})
	if code != http.StatusConflict {
		t.Fatalf("duplicate: %d", code)
	}
	for _, bad := range []string{"../etc", "a/b", ""} {
		if code, _ := call(t, "POST", srv.URL+"/api/glossaries", map[string]any{"name": bad}); code != 400 {
			t.Errorf("name %q accepted (%d)", bad, code)
		}
	}
	code, g = call(t, "PUT", srv.URL+"/api/glossaries/CHEM%20101", map[string]any{"terms": []string{"Legon"}})
	if code != 200 || len(g["terms"].([]any)) != 1 {
		t.Fatalf("update: %d %v", code, g)
	}
	_, list := call(t, "GET", srv.URL+"/api/glossaries", nil)
	if len(list["glossaries"].([]any)) != 1 {
		t.Fatalf("list: %v", list)
	}
	code, _ = call(t, "DELETE", srv.URL+"/api/glossaries/CHEM%20101", nil)
	if code != 200 {
		t.Fatalf("delete: %d", code)
	}
	code, _ = call(t, "GET", srv.URL+"/api/glossaries/CHEM%20101", nil)
	if code != 404 {
		t.Fatalf("deleted glossary served: %d", code)
	}
}

func TestEventsStreamSnapshotAndChanges(t *testing.T) {
	EventPoll = 20 * time.Millisecond
	srv, st := testServer(t)
	first := createJob(t, srv)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "GET", srv.URL+"/api/events", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content type %q", ct)
	}
	rd := bufio.NewReader(resp.Body)
	next := func() (string, map[string]any) {
		var event string
		for {
			line, err := rd.ReadString('\n')
			if err != nil {
				t.Fatalf("stream ended: %v", err)
			}
			line = strings.TrimRight(line, "\n")
			switch {
			case strings.HasPrefix(line, "event: "):
				event = line[7:]
			case strings.HasPrefix(line, "data: "):
				var d map[string]any
				json.Unmarshal([]byte(line[6:]), &d)
				return event, d
			}
		}
	}
	ev, d := next()
	if ev != "snapshot" || len(d["jobs"].([]any)) != 1 {
		t.Fatalf("first event %s %v", ev, d)
	}
	st.Update(first, func(j *store.Job) error {
		j.Status = store.StatusRunning
		j.Progress = store.Progress{Stage: "asr", Fraction: 0.5}
		return nil
	})
	seen := map[string]bool{}
	for i := 0; i < 6 && !(seen["job"] && seen["delete"]); i++ {
		ev, d = next()
		seen[ev] = true
		switch ev {
		case "job":
			if d["id"] != first || d["status"] != "running" {
				t.Fatalf("job event wrong: %v", d)
			}
			st.Delete(first)
		case "delete":
			if d["id"] != first {
				t.Fatalf("delete event wrong: %v", d)
			}
		}
	}
	if !seen["job"] || !seen["delete"] {
		t.Fatalf("events seen: %v", seen)
	}
}
