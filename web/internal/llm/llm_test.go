package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

func TestParseSummaryToleratesWhatModelsWrite(t *testing.T) {
	text := "<think>hmm</think>\n```json\n" + `{"title":"Budget","overview":"  We met.  ","topics":[{"title":"Costs","summary":"Up 5%","at":"[1:05]"}],
	"decisions":[{"text":"Ship it","at":"2:00"},{"text":"ship it","at":"2:01"}],
	"actions":[{"task":"Email Kofi","owner":"N/A","due":"none","at":75},{"task":"","owner":"x"}],
	"key_points":[{"text":"GH₵ 1,500 a month","at":"1:02:03"}],"questions":[]}` + "\n```"
	s, err := ParseSummary(text)
	if err != nil {
		t.Fatal(err)
	}
	if s.Overview != "We met." || s.Title != "Budget" {
		t.Errorf("%q %q", s.Title, s.Overview)
	}
	if len(s.Decisions) != 1 {
		t.Errorf("duplicates kept: %v", s.Decisions)
	}
	if len(s.Actions) != 1 || s.Actions[0].Owner != "" || s.Actions[0].Due != "" || *s.Actions[0].At != 75 {
		t.Errorf("actions %+v", s.Actions)
	}
	if *s.Topics[0].At != 65 || *s.KeyPoints[0].At != 3723 || s.KeyPoints[0].Text != "GH₵ 1,500 a month" {
		t.Errorf("times %v %v", *s.Topics[0].At, *s.KeyPoints[0].At)
	}
	if _, err := ParseSummary("sorry, I can't"); err == nil {
		t.Error("junk parsed")
	}
}

func TestSplitKeepsLinesWhole(t *testing.T) {
	var lines []Line
	for i := 0; i < 100; i++ {
		lines = append(lines, Line{At: float64(i), Text: strings.Repeat("word ", 20)})
	}
	parts := Split(lines, 1000)
	n := 0
	for _, p := range parts {
		n += len(p)
		if len(FormatLines(p)) > 1200 {
			t.Errorf("part too long: %d", len(FormatLines(p)))
		}
	}
	if n != 100 || len(parts) < 8 {
		t.Errorf("%d lines in %d parts", n, len(parts))
	}
}

func TestFormatLinesMergesTurns(t *testing.T) {
	got := FormatLines([]Line{{0, "You", "Hi."}, {2, "You", "Shall we?"}, {30, "You", "Later."}, {65, "Others", "Yes."}, {70, "", "ok"}, {71, "", "fine"}})
	want := "[0:00] You: Hi. Shall we?\n[0:30] You: Later.\n[1:05] Others: Yes.\n[1:10] ok\n[1:11] fine\n"
	if got != want {
		t.Errorf("%q", got)
	}
}

type fake struct {
	calls   atomic.Int32
	handler func(n int32, body map[string]any, w http.ResponseWriter)
}

func (f *fake) server(t *testing.T) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := f.calls.Add(1)
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		f.handler(n, body, w)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func reply(w http.ResponseWriter, content string) {
	json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"role": "assistant", "content": content}}}})
}

const notes = `{"title":"T","overview":"O","topics":[],"decisions":[],"actions":[],"key_points":[{"text":"k","at":"0:01"}],"questions":[]}`

func instant(c *Client) *Client {
	c.Sleep = func(context.Context, time.Duration) error { return nil }
	return c
}

func TestChatWaitsOutRateLimits(t *testing.T) {
	f := &fake{handler: func(n int32, body map[string]any, w http.ResponseWriter) {
		if n < 3 {
			w.Header().Set("retry-after", "2")
			w.WriteHeader(429)
			w.Write([]byte(`{"error":{"message":"Rate limit reached"}}`))
			return
		}
		reply(w, notes)
	}}
	srv := f.server(t)
	var waits []time.Duration
	c := instant(New(Config{Provider: ProviderCustom, URL: srv.URL, Model: "m"}))
	c.Wait = func(d time.Duration, _ string) { waits = append(waits, d) }
	if _, err := c.Chat(context.Background(), []Message{{"user", "hi"}}, true, 10); err != nil {
		t.Fatal(err)
	}
	if len(waits) != 2 || waits[0] != 2*time.Second {
		t.Errorf("waits %v", waits)
	}
}

func TestBadKeyIsNotRetried(t *testing.T) {
	f := &fake{handler: func(n int32, body map[string]any, w http.ResponseWriter) {
		w.WriteHeader(401)
		w.Write([]byte(`{"error":{"message":"Invalid API Key"}}`))
	}}
	srv := f.server(t)
	c := instant(New(Config{Provider: ProviderGroq, URL: srv.URL, Model: "m", APIKey: "x"}))
	_, err := c.Chat(context.Background(), []Message{{"user", "hi"}}, false, 0)
	if err == nil || !strings.Contains(err.Error(), "API key") || f.calls.Load() != 1 {
		t.Fatalf("%v after %d calls", err, f.calls.Load())
	}
}

func lines(n int) []Line {
	var out []Line
	for i := 0; i < n; i++ {
		out = append(out, Line{At: float64(i * 10), Speaker: "You", Text: fmt.Sprintf("Line %d says something useful about the plan.", i)})
	}
	return out
}

func TestShortMeetingIsReadWhole(t *testing.T) {
	f := &fake{handler: func(n int32, body map[string]any, w http.ResponseWriter) {
		if body["response_format"] == nil {
			t.Error("JSON not requested")
		}
		reply(w, notes)
	}}
	srv := f.server(t)
	c := instant(New(Config{Provider: ProviderCustom, URL: srv.URL, Model: "m", ChunkChars: 24000}))
	s, err := c.Summarize(context.Background(), Input{Lines: lines(10), Duration: 100}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if f.calls.Load() != 1 || s.Parts != 0 || s.Words == 0 || s.Model != "m" {
		t.Errorf("calls %d parts %d", f.calls.Load(), s.Parts)
	}
}

func TestLongMeetingIsReadInPartsAndMerged(t *testing.T) {
	var merged atomic.Bool
	f := &fake{handler: func(n int32, body map[string]any, w http.ResponseWriter) {
		msgs := body["messages"].([]any)
		sys := msgs[0].(map[string]any)["content"].(string)
		if strings.Contains(sys, "Merge them") {
			merged.Store(true)
		}
		reply(w, notes)
	}}
	srv := f.server(t)
	c := instant(New(Config{Provider: ProviderCustom, URL: srv.URL, Model: "m", ChunkChars: 1000}))
	var steps []string
	s, err := c.Summarize(context.Background(), Input{Lines: lines(60), Duration: 600}, func(d string) { steps = append(steps, d) })
	if err != nil {
		t.Fatal(err)
	}
	if !merged.Load() || s.Parts < 3 {
		t.Errorf("parts %d merged %v", s.Parts, merged.Load())
	}
	if !strings.HasPrefix(steps[0], "Reading part 1 of") || steps[len(steps)-1] != "Putting the parts together" {
		t.Errorf("steps %v", steps)
	}
}

func TestTooLargeSplitsSmaller(t *testing.T) {
	f := &fake{handler: func(n int32, body map[string]any, w http.ResponseWriter) {
		msgs := body["messages"].([]any)
		user := msgs[len(msgs)-1].(map[string]any)["content"].(string)
		if len(user) > 3000 {
			w.WriteHeader(413)
			w.Write([]byte(`{"error":{"message":"Request too large for model"}}`))
			return
		}
		reply(w, notes)
	}}
	srv := f.server(t)
	c := instant(New(Config{Provider: ProviderCustom, URL: srv.URL, Model: "m", ChunkChars: 5000}))
	s, err := c.Summarize(context.Background(), Input{Lines: lines(80), Duration: 800}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if s.Parts < 2 {
		t.Errorf("parts %d", s.Parts)
	}
}

func TestPriorNotesAreReused(t *testing.T) {
	f := &fake{handler: func(n int32, body map[string]any, w http.ResponseWriter) { reply(w, notes) }}
	srv := f.server(t)
	c := instant(New(Config{Provider: ProviderCustom, URL: srv.URL, Model: "m", ChunkChars: 24000}))
	prior := []*Summary{{Overview: "first half"}, {Overview: "second half"}}
	s, err := c.SummarizeAfter(context.Background(), Input{Lines: lines(3)}, prior, nil)
	if err != nil {
		t.Fatal(err)
	}
	// one request for the new lines, one to merge: the prior parts aren't read again
	if f.calls.Load() != 2 || s.Parts != 3 {
		t.Errorf("calls %d parts %d", f.calls.Load(), s.Parts)
	}
}

func TestOllamaUsesItsOwnAPI(t *testing.T) {
	var path string
	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.Path
		json.NewDecoder(r.Body).Decode(&body)
		json.NewEncoder(w).Encode(map[string]any{"message": map[string]string{"role": "assistant", "content": notes}})
	}))
	defer srv.Close()
	c := New(Config{Provider: ProviderOllama, URL: srv.URL, Model: "qwen3:8b", ChunkChars: 24000})
	if _, err := c.Summarize(context.Background(), Input{Lines: lines(3)}, nil); err != nil {
		t.Fatal(err)
	}
	opts, _ := body["options"].(map[string]any)
	if path != "/api/chat" || body["format"] != "json" || opts["num_ctx"] == nil {
		t.Errorf("path %s body %v", path, body)
	}
}

func TestSettingsKeepTheKeyPrivate(t *testing.T) {
	st, _ := store.Open(t.TempDir())
	t.Setenv("GROQ_API_KEY", "")
	t.Setenv("WHISPERPLUS_LLM_URL", "")
	if c := Load(st); c.Provider != "" || c.Problem() == "" {
		t.Errorf("nothing chosen yet, but provider %q", c.Provider)
	}
	if err := Save(st, Config{Provider: ProviderGroq, APIKey: "gsk_secret"}, false); err != nil {
		t.Fatal(err)
	}
	p := PublicView(st)
	if !p.KeySet || !p.Ready || p.Model != "openai/gpt-oss-120b" {
		t.Errorf("%+v", p)
	}
	b, _ := json.Marshal(p)
	if strings.Contains(string(b), "gsk_secret") {
		t.Fatal("the key reached the public view")
	}
	// saving again without a key keeps it
	Save(st, Config{Provider: ProviderGroq, Model: "llama-3.3-70b-versatile"}, false)
	if c := Load(st); c.APIKey != "gsk_secret" || c.Model != "llama-3.3-70b-versatile" {
		t.Errorf("%+v", c)
	}
	fi, _ := os.Stat(settingsPath(st))
	if fi.Mode().Perm() != 0o600 {
		t.Errorf("settings file mode %v", fi.Mode().Perm())
	}
	Save(st, Config{Provider: ProviderGroq}, true)
	if p := PublicView(st); p.KeySet || p.Ready {
		t.Errorf("key not cleared: %+v", p)
	}
	t.Setenv("GROQ_API_KEY", "gsk_env")
	os.Remove(settingsPath(st))
	if c := Load(st); c.Provider != ProviderGroq || c.APIKey != "gsk_env" {
		t.Errorf("env: %+v", c)
	}
}
