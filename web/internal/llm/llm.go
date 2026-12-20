// Package llm writes meeting notes with a language model.
//
// It speaks two dialects, so it works with free and local models alike:
//
//   - OpenAI-compatible chat completions: Groq (free tier, open-weight models
//     such as gpt-oss-120b), OpenRouter, LM Studio, vLLM and others.
//   - Ollama's own /api/chat, for a model on this computer. Its native API
//     lets us ask for a context window big enough for a meeting; Ollama's
//     OpenAI-compatible endpoint silently cuts long input to 2-4k tokens.
//
// The settings live in <data>/settings.json (written with mode 0600; the
// key is never sent back to the browser). Environment variables fill in
// anything not set there: GROQ_API_KEY, WHISPERPLUS_LLM_URL,
// WHISPERPLUS_LLM_MODEL and WHISPERPLUS_LLM_KEY.
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// Providers.
const (
	ProviderGroq   = "groq"
	ProviderOllama = "ollama"
	ProviderCustom = "openai" // any OpenAI-compatible server
	ProviderOff    = "off"
)

// Defaults per provider. ChunkChars is how much transcript goes into one
// request: Groq's free tier allows about 8,000 tokens a minute for
// gpt-oss-120b, so a request must stay well under that.
var Defaults = map[string]struct {
	URL, Model string
	ChunkChars int
}{
	ProviderGroq:   {"https://api.groq.com/openai/v1", "openai/gpt-oss-120b", 14000},
	ProviderOllama: {"http://127.0.0.1:11434", "qwen3:8b", 24000},
	ProviderCustom: {"", "", 24000},
}

// Config says which model writes the notes.
type Config struct {
	Provider   string `json:"provider"`
	URL        string `json:"url,omitempty"`
	Model      string `json:"model,omitempty"`
	APIKey     string `json:"api_key,omitempty"`
	ChunkChars int    `json:"chunk_chars,omitempty"`
	// LiveNotes: write "notes so far" every few minutes during a meeting.
	LiveNotes *bool `json:"live_notes,omitempty"`
}

// Public is the config as the browser may see it: the key only as "set".
type Public struct {
	Provider   string `json:"provider"`
	URL        string `json:"url"`
	Model      string `json:"model"`
	KeySet     bool   `json:"key_set"`
	KeyFromEnv bool   `json:"key_from_env"`
	ChunkChars int    `json:"chunk_chars"`
	LiveNotes  bool   `json:"live_notes"`
	Ready      bool   `json:"ready"`
	Problem    string `json:"problem,omitempty"`
}

type settingsFile struct {
	LLM *Config `json:"llm,omitempty"`
}

func settingsPath(st *store.Store) string { return filepath.Join(st.Root, "settings.json") }

// Stored is what settings.json holds (nil if nothing saved yet).
func Stored(st *store.Store) *Config {
	b, err := os.ReadFile(settingsPath(st))
	if err != nil {
		return nil
	}
	var f settingsFile
	if json.Unmarshal(b, &f) != nil {
		return nil
	}
	return f.LLM
}

// Load is the effective config: saved settings, then the environment, then defaults.
func Load(st *store.Store) Config {
	c := Config{}
	if s := Stored(st); s != nil {
		c = *s
	}
	envKey := os.Getenv("WHISPERPLUS_LLM_KEY")
	groqKey := os.Getenv("GROQ_API_KEY")
	if c.Provider == "" {
		switch {
		case os.Getenv("WHISPERPLUS_LLM_URL") != "":
			c.Provider = ProviderCustom
			if strings.Contains(os.Getenv("WHISPERPLUS_LLM_URL"), "11434") {
				c.Provider = ProviderOllama
			}
		case groqKey != "":
			c.Provider = ProviderGroq
		}
		// otherwise nothing is chosen yet: Problem() asks for a choice
	}
	d := Defaults[c.Provider]
	if c.URL == "" {
		c.URL = os.Getenv("WHISPERPLUS_LLM_URL")
		if c.URL == "" {
			c.URL = d.URL
		}
	}
	if c.Model == "" {
		c.Model = os.Getenv("WHISPERPLUS_LLM_MODEL")
		if c.Model == "" {
			c.Model = d.Model
		}
	}
	if c.APIKey == "" {
		c.APIKey = envKey
		if c.APIKey == "" && c.Provider == ProviderGroq {
			c.APIKey = groqKey
		}
	}
	if c.ChunkChars <= 0 {
		c.ChunkChars = d.ChunkChars
		if c.ChunkChars <= 0 {
			c.ChunkChars = 24000
		}
	}
	return c
}

// LiveNotesOn reports whether notes are written while the meeting runs.
func (c Config) LiveNotesOn() bool { return c.LiveNotes == nil || *c.LiveNotes }

// Problem says why the config can't be used yet ("" if it can be tried).
func (c Config) Problem() string {
	switch c.Provider {
	case "":
		return "Choose who writes the meeting notes."
	case ProviderOff:
		return "Meeting summaries are turned off."
	case ProviderGroq, ProviderCustom:
		if c.URL == "" {
			return "Add the server's address."
		}
		if c.Provider == ProviderGroq && c.APIKey == "" {
			return "Add a Groq API key (free at console.groq.com)."
		}
	case ProviderOllama:
	default:
		return "Unknown provider " + strconv.Quote(c.Provider) + "."
	}
	if c.Model == "" {
		return "Choose a model."
	}
	return ""
}

// PublicView hides the key.
func PublicView(st *store.Store) Public {
	c := Load(st)
	s := Stored(st)
	fromEnv := c.APIKey != "" && (s == nil || s.APIKey == "")
	return Public{Provider: c.Provider, URL: c.URL, Model: c.Model, KeySet: c.APIKey != "",
		KeyFromEnv: fromEnv, ChunkChars: c.ChunkChars, LiveNotes: c.LiveNotesOn(),
		Ready: c.Problem() == "", Problem: c.Problem()}
}

// Save stores settings. An empty APIKey keeps the saved one unless clearKey.
func Save(st *store.Store, c Config, clearKey bool) error {
	old := Stored(st)
	if c.APIKey == "" && !clearKey && old != nil {
		c.APIKey = old.APIKey
	}
	if _, ok := Defaults[c.Provider]; !ok && c.Provider != ProviderOff {
		return fmt.Errorf("unknown provider %q", c.Provider)
	}
	c.URL = strings.TrimRight(strings.TrimSpace(c.URL), "/")
	c.Model = strings.TrimSpace(c.Model)
	c.APIKey = strings.TrimSpace(c.APIKey)
	var f settingsFile
	if b, err := os.ReadFile(settingsPath(st)); err == nil {
		_ = json.Unmarshal(b, &f)
	}
	f.LLM = &c
	b, err := json.MarshalIndent(f, "", "  ")
	if err != nil {
		return err
	}
	if err := store.AtomicWrite(settingsPath(st), b); err != nil {
		return err
	}
	return os.Chmod(settingsPath(st), 0o600)
}

// ---------------------------------------------------------------- client

// Message is one chat turn.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Client sends chat requests. Wait reports rate-limit pauses to the caller.
type Client struct {
	Cfg   Config
	HTTP  *http.Client
	Wait  func(d time.Duration, why string)
	Sleep func(ctx context.Context, d time.Duration) error // tests make this instant
}

// New makes a client for cfg.
func New(cfg Config) *Client {
	return &Client{Cfg: cfg, HTTP: &http.Client{Timeout: 4 * time.Minute}}
}

// ErrTooLarge means the request was bigger than the provider allows.
var ErrTooLarge = errors.New("request too large for this model or plan")

// StatusError is a refusal from the provider.
type StatusError struct {
	Code int
	Body string
}

func (e *StatusError) Error() string {
	msg := e.Body
	var parsed struct {
		Error any `json:"error"`
	}
	if json.Unmarshal([]byte(e.Body), &parsed) == nil && parsed.Error != nil {
		switch v := parsed.Error.(type) {
		case string:
			msg = v
		case map[string]any:
			if m, ok := v["message"].(string); ok {
				msg = m
			}
		}
	}
	if len(msg) > 300 {
		msg = msg[:300] + "…"
	}
	switch e.Code {
	case 401, 403:
		return "the model server refused the API key (" + strings.TrimSpace(msg) + ")"
	case 404:
		return "the model server doesn't know this model (" + strings.TrimSpace(msg) + ")"
	}
	return fmt.Sprintf("the model server answered %d: %s", e.Code, strings.TrimSpace(msg))
}

func (c *Client) sleep(ctx context.Context, d time.Duration) error {
	if c.Sleep != nil {
		return c.Sleep(ctx, d)
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// retryAfter reads how long a 429 asks us to wait.
func retryAfter(h http.Header) time.Duration {
	if v := h.Get("retry-after-ms"); v != "" {
		if ms, err := strconv.ParseFloat(v, 64); err == nil {
			return time.Duration(ms * float64(time.Millisecond))
		}
	}
	if v := h.Get("Retry-After"); v != "" {
		if s, err := strconv.ParseFloat(v, 64); err == nil {
			return time.Duration(s * float64(time.Second))
		}
	}
	for _, k := range []string{"x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"} {
		if v := h.Get(k); v != "" {
			if d, err := time.ParseDuration(v); err == nil {
				return d
			}
		}
	}
	return 0
}

// Chat sends one conversation and returns the reply text. wantJSON asks
// for a JSON object. Rate limits and passing server errors are waited out
// (up to a few times); a request that is too big returns ErrTooLarge so the
// caller can split it.
func (c *Client) Chat(ctx context.Context, msgs []Message, wantJSON bool, maxTokens int) (string, error) {
	var lastErr error
	for attempt := 0; attempt < 6; attempt++ {
		text, wait, err := c.once(ctx, msgs, wantJSON, maxTokens)
		if err == nil {
			return text, nil
		}
		lastErr = err
		if errors.Is(err, ErrTooLarge) || ctx.Err() != nil || wait < 0 {
			return "", err
		}
		if wait == 0 {
			wait = time.Duration(1<<attempt) * time.Second
		}
		if wait > 90*time.Second {
			wait = 90 * time.Second
		}
		if c.Wait != nil {
			c.Wait(wait, err.Error())
		}
		if err := c.sleep(ctx, wait); err != nil {
			return "", err
		}
	}
	return "", lastErr
}

// once makes one request. wait: how long to wait before retrying, or -1
// for "don't retry".
func (c *Client) once(ctx context.Context, msgs []Message, wantJSON bool, maxTokens int) (string, time.Duration, error) {
	cfg := c.Cfg
	var url string
	var body map[string]any
	if cfg.Provider == ProviderOllama {
		url = strings.TrimRight(cfg.URL, "/") + "/api/chat"
		opts := map[string]any{"temperature": 0.2, "num_ctx": 32768}
		if maxTokens > 0 {
			opts["num_predict"] = maxTokens
		}
		body = map[string]any{"model": cfg.Model, "messages": msgs, "stream": false, "options": opts, "think": false}
		if wantJSON {
			body["format"] = "json"
		}
	} else {
		url = strings.TrimRight(cfg.URL, "/") + "/chat/completions"
		body = map[string]any{"model": cfg.Model, "messages": msgs, "temperature": 0.2}
		if maxTokens > 0 {
			body["max_tokens"] = maxTokens
		}
		if wantJSON {
			body["response_format"] = map[string]string{"type": "json_object"}
		}
		if strings.Contains(cfg.Model, "gpt-oss") {
			// gpt-oss thinks before it answers; low effort keeps a summary
			// inside free-tier token limits without hurting it much.
			body["reasoning_effort"] = "low"
		}
	}
	b, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(b))
	if err != nil {
		return "", -1, err
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}
	hc := c.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	res, err := hc.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return "", -1, ctx.Err()
		}
		if cfg.Provider == ProviderOllama {
			return "", -1, fmt.Errorf("can't reach Ollama at %s: is it running? (%v)", cfg.URL, err)
		}
		return "", 0, fmt.Errorf("can't reach the model server: %v", err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(res.Body, 8<<20))
	if res.StatusCode == http.StatusRequestEntityTooLarge ||
		(res.StatusCode == http.StatusBadRequest && looksTooLarge(raw)) ||
		(res.StatusCode == http.StatusTooManyRequests && looksTooLarge(raw)) {
		return "", -1, ErrTooLarge
	}
	if res.StatusCode == http.StatusTooManyRequests || res.StatusCode >= 500 {
		return "", retryAfter(res.Header), &StatusError{res.StatusCode, string(raw)}
	}
	if res.StatusCode >= 300 {
		return "", -1, &StatusError{res.StatusCode, string(raw)}
	}
	if cfg.Provider == ProviderOllama {
		var out struct {
			Message Message `json:"message"`
			Error   string  `json:"error"`
		}
		if err := json.Unmarshal(raw, &out); err != nil {
			return "", -1, fmt.Errorf("unreadable reply from Ollama: %v", err)
		}
		if out.Error != "" {
			return "", -1, errors.New(out.Error)
		}
		return out.Message.Content, 0, nil
	}
	var out struct {
		Choices []struct {
			Message Message `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &out); err != nil || len(out.Choices) == 0 {
		return "", -1, fmt.Errorf("unreadable reply from the model server")
	}
	return out.Choices[0].Message.Content, 0, nil
}

func looksTooLarge(body []byte) bool {
	s := strings.ToLower(string(body))
	return strings.Contains(s, "request too large") || strings.Contains(s, "context length") ||
		strings.Contains(s, "context_length") || strings.Contains(s, "maximum context") ||
		strings.Contains(s, "too many tokens") || strings.Contains(s, "reduce the length")
}

// Models lists the models the server offers (for the settings picker).
func (c *Client) Models(ctx context.Context) ([]string, error) {
	cfg := c.Cfg
	url := strings.TrimRight(cfg.URL, "/") + "/models"
	if cfg.Provider == ProviderOllama {
		url = strings.TrimRight(cfg.URL, "/") + "/api/tags"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}
	hc := c.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	res, err := hc.Do(req)
	if err != nil {
		return nil, fmt.Errorf("can't reach %s: %v", cfg.URL, err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(res.Body, 4<<20))
	if res.StatusCode >= 300 {
		return nil, &StatusError{res.StatusCode, string(raw)}
	}
	var names []string
	if cfg.Provider == ProviderOllama {
		var out struct {
			Models []struct {
				Name string `json:"name"`
			} `json:"models"`
		}
		_ = json.Unmarshal(raw, &out)
		for _, m := range out.Models {
			names = append(names, m.Name)
		}
	} else {
		var out struct {
			Data []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		_ = json.Unmarshal(raw, &out)
		for _, m := range out.Data {
			names = append(names, m.ID)
		}
	}
	return names, nil
}
