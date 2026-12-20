package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Line is one sentence of the transcript as the model reads it.
type Line struct {
	At      float64 // seconds into the meeting
	Speaker string
	Text    string
}

// Item is one point, with the moment it was said (nil if unknown).
type Item struct {
	Text string   `json:"text"`
	At   *float64 `json:"at,omitempty"`
}

// Action is a task someone agreed to do.
type Action struct {
	Task  string   `json:"task"`
	Owner string   `json:"owner,omitempty"`
	Due   string   `json:"due,omitempty"`
	At    *float64 `json:"at,omitempty"`
}

// Topic is a stretch of the meeting about one thing.
type Topic struct {
	Title   string   `json:"title"`
	Summary string   `json:"summary"`
	At      *float64 `json:"at,omitempty"`
}

// Summary is the written notes of a meeting.
type Summary struct {
	Title     string   `json:"title"`
	Overview  string   `json:"overview"`
	Topics    []Topic  `json:"topics"`
	Decisions []Item   `json:"decisions"`
	Actions   []Action `json:"actions"`
	KeyPoints []Item   `json:"key_points"`
	Questions []Item   `json:"questions"`

	Model       string    `json:"model,omitempty"`
	Provider    string    `json:"provider,omitempty"`
	Source      string    `json:"source,omitempty"` // "live" or "full"
	Parts       int       `json:"parts,omitempty"`  // how many pieces a long meeting was read in
	Words       int       `json:"words,omitempty"`
	GeneratedAt time.Time `json:"generated_at"`
}

// Empty reports whether the model found nothing at all to write.
func (s *Summary) Empty() bool {
	return s.Overview == "" && len(s.Topics)+len(s.Decisions)+len(s.Actions)+len(s.KeyPoints)+len(s.Questions) == 0
}

// Input is everything the summary is written from.
type Input struct {
	Title string
	Lines []Line
	// Notes typed by the person and moments they marked as important.
	Notes    []NoteIn
	Duration float64
}

// NoteIn is a note or mark from the person taking notes.
type NoteIn struct {
	At   float64
	Kind string // "note" or "mark"
	Text string
}

// Progress reports what the summariser is doing, for the meeting page.
type Progress func(detail string)

func clock(s float64) string {
	t := int(s)
	if t >= 3600 {
		return fmt.Sprintf("%d:%02d:%02d", t/3600, t/60%60, t%60)
	}
	return fmt.Sprintf("%d:%02d", t/60, t%60)
}

// FormatLines turns transcript lines into "[m:ss] Speaker: text" lines. A
// speaker's sentences that follow on closely are joined into one turn; every
// other sentence keeps its own line, so the model can cite its moment.
func FormatLines(lines []Line) string {
	var b strings.Builder
	var cur *Line
	var curEnd float64
	flush := func() {
		if cur == nil {
			return
		}
		if cur.Speaker != "" {
			fmt.Fprintf(&b, "[%s] %s: %s\n", clock(cur.At), cur.Speaker, cur.Text)
		} else {
			fmt.Fprintf(&b, "[%s] %s\n", clock(cur.At), cur.Text)
		}
		cur = nil
	}
	for _, l := range lines {
		t := strings.TrimSpace(l.Text)
		if t == "" {
			continue
		}
		if cur != nil && l.Speaker != "" && cur.Speaker == l.Speaker && l.At-curEnd < 2.5 && len(cur.Text) < 300 {
			cur.Text += " " + t
			curEnd = l.At
			continue
		}
		flush()
		c := l
		c.Text = t
		cur = &c
		curEnd = l.At
	}
	flush()
	return b.String()
}

// Split cuts lines into parts of at most maxChars of formatted text, at
// line boundaries, so no sentence is ever cut in half.
func Split(lines []Line, maxChars int) [][]Line {
	if maxChars < 500 {
		maxChars = 500
	}
	var parts [][]Line
	var cur []Line
	size := 0
	for _, l := range lines {
		n := len(l.Text) + len(l.Speaker) + 12
		if len(cur) > 0 && size+n > maxChars {
			parts = append(parts, cur)
			cur, size = nil, 0
		}
		cur = append(cur, l)
		size += n
	}
	if len(cur) > 0 {
		parts = append(parts, cur)
	}
	return parts
}

const schema = `{
  "title": "a short, specific title for the meeting (max 8 words)",
  "overview": "2-4 sentences: what the meeting was for and what came of it",
  "topics": [{"title": "...", "summary": "1-2 sentences", "at": "m:ss"}],
  "decisions": [{"text": "what was decided", "at": "m:ss"}],
  "actions": [{"task": "what will be done", "owner": "who, as named in the meeting, or empty", "due": "when, as said, or empty", "at": "m:ss"}],
  "key_points": [{"text": "an important fact, number, risk or idea", "at": "m:ss"}],
  "questions": [{"text": "a question left open or a thing to follow up", "at": "m:ss"}]
}`

const rules = `You write meeting notes from a transcript made by speech recognition.

Rules:
- Use only what the transcript says. Never invent names, numbers, dates, owners or decisions. If something is unclear, leave it out or put it under questions.
- Keep names, numbers, amounts and dates exactly as spoken. The transcript may misspell an unusual name: keep its spelling unless the same name is spelled differently elsewhere in it.
- "at" is the [m:ss] time of the line where the point is said, copied from the transcript.
- A decision is something the group agreed or settled. An action is a task someone will do; put the person in "owner" only if the transcript says who.
- Write plainly and briefly, in the language the meeting was held in. No filler, no praise, no markdown.
- Leave a list empty when there is nothing for it. A short or casual meeting may only need an overview and a few key points.
- Speaker labels like "You", "Call" or "Speaker 2" name who was talking only roughly; use real names when the transcript gives them.
- Answer with one JSON object in exactly this shape and nothing else:
` + schema

func notesBlock(notes []NoteIn) string {
	if len(notes) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\nThe note-taker added these during the meeting. Treat marked moments as important, and include their typed notes where they fit:\n")
	for _, n := range notes {
		if n.Kind == "mark" {
			fmt.Fprintf(&b, "- [%s] marked as important%s\n", clock(n.At), suffix(n.Text))
		} else {
			fmt.Fprintf(&b, "- [%s] note: %s\n", clock(n.At), n.Text)
		}
	}
	return b.String()
}

func suffix(s string) string {
	if strings.TrimSpace(s) == "" {
		return ""
	}
	return ": " + s
}

// Summarize writes the notes for a meeting. A meeting that fits in one
// request is read whole (the best result). A longer one is read in parts,
// each part is summarised, and the part notes are merged by the model.
func (c *Client) Summarize(ctx context.Context, in Input, progress Progress) (*Summary, error) {
	return c.SummarizeAfter(ctx, in, nil, progress)
}

// SummarizeAfter is Summarize for a meeting whose first part already has
// notes (`prior`, written live while it ran): only in.Lines, the rest of the
// meeting, is read, and then everything is merged. With no prior notes and
// a short meeting it reads the meeting whole.
func (c *Client) SummarizeAfter(ctx context.Context, in Input, prior []*Summary, progress Progress) (*Summary, error) {
	if progress == nil {
		progress = func(string) {}
	}
	words := 0
	for _, l := range in.Lines {
		words += len(strings.Fields(l.Text))
	}
	if words == 0 && len(prior) == 0 {
		return nil, errors.New("nothing was said that could be summarised")
	}
	chunk := c.Cfg.ChunkChars
	for tries := 0; tries < 4; tries++ {
		parts := Split(in.Lines, chunk)
		var s *Summary
		var err error
		if len(parts) == 1 && len(prior) == 0 {
			progress("Reading the whole meeting")
			s, err = c.summarizePart(ctx, in.Title, parts[0], in.Notes, "the whole meeting")
		} else {
			s, err = c.mapReduce(ctx, in, parts, prior, progress)
		}
		if errors.Is(err, ErrTooLarge) {
			chunk = chunk * 6 / 10
			progress("That was too much for the model at once; reading it in smaller parts")
			continue
		}
		if err != nil {
			return nil, err
		}
		s.Words = words
		s.Model, s.Provider = c.Cfg.Model, c.Cfg.Provider
		s.GeneratedAt = time.Now().UTC()
		if n := len(parts) + len(prior); n > 1 {
			s.Parts = n
		}
		clampTimes(s, in.Duration)
		return s, nil
	}
	return nil, ErrTooLarge
}

func (c *Client) mapReduce(ctx context.Context, in Input, parts [][]Line, prior []*Summary, progress Progress) (*Summary, error) {
	partials := append(make([]*Summary, 0, len(parts)+len(prior)), prior...)
	for i, p := range parts {
		progress(fmt.Sprintf("Reading part %d of %d", len(prior)+i+1, len(prior)+len(parts)))
		var notes []NoteIn
		lo, hi := p[0].At, p[len(p)-1].At+30
		for _, n := range in.Notes {
			if n.At >= lo && n.At < hi {
				notes = append(notes, n)
			}
		}
		where := fmt.Sprintf("part %d of %d of a longer meeting (%s to %s)", len(prior)+i+1, len(prior)+len(parts), clock(lo), clock(p[len(p)-1].At))
		s, err := c.summarizePart(ctx, in.Title, p, notes, where)
		if err != nil {
			return nil, err
		}
		partials = append(partials, s)
	}
	progress("Putting the parts together")
	return c.Merge(ctx, in.Title, partials)
}

// Merge combines notes written for consecutive parts of one meeting.
func (c *Client) Merge(ctx context.Context, title string, parts []*Summary) (*Summary, error) {
	if len(parts) == 1 {
		return parts[0], nil
	}
	// Keep the merge request itself under the size limit: merge in groups.
	const group = 6
	for len(parts) > group {
		var next []*Summary
		for i := 0; i < len(parts); i += group {
			end := min(i+group, len(parts))
			m, err := c.mergeOnce(ctx, title, parts[i:end])
			if err != nil {
				return nil, err
			}
			next = append(next, m)
		}
		parts = next
	}
	return c.mergeOnce(ctx, title, parts)
}

func (c *Client) mergeOnce(ctx context.Context, title string, parts []*Summary) (*Summary, error) {
	if len(parts) == 1 {
		return parts[0], nil
	}
	var b strings.Builder
	for i, p := range parts {
		js, _ := json.Marshal(toWire(p))
		fmt.Fprintf(&b, "Part %d:\n%s\n\n", i+1, js)
	}
	sys := rules + "\n\nYou are given notes already written for consecutive parts of ONE meeting, in order. Merge them into the notes for the whole meeting: one overview for all of it, topics in order, and every decision, action, key point and open question kept once (merge duplicates; drop a question that a later part answers). Keep the \"at\" times."
	user := ""
	if title != "" {
		user = "Meeting title given by the note-taker: " + title + "\n\n"
	}
	user += b.String()
	return c.ask(ctx, sys, user)
}

// SummarizeWindow writes notes for one stretch of a meeting that is still
// going ("notes so far"). They can later be passed to SummarizeAfter.
func (c *Client) SummarizeWindow(ctx context.Context, title string, lines []Line, notes []NoteIn) (*Summary, error) {
	if len(lines) == 0 {
		return nil, errors.New("nothing to read")
	}
	where := fmt.Sprintf("one stretch (%s to %s) of a meeting that is still going on", clock(lines[0].At), clock(lines[len(lines)-1].At))
	s, err := c.summarizePart(ctx, title, lines, notes, where)
	if err != nil {
		return nil, err
	}
	s.Model, s.Provider, s.GeneratedAt = c.Cfg.Model, c.Cfg.Provider, time.Now().UTC()
	return s, nil
}

func (c *Client) summarizePart(ctx context.Context, title string, lines []Line, notes []NoteIn, where string) (*Summary, error) {
	user := ""
	if title != "" {
		user += "Meeting title given by the note-taker: " + title + "\n"
	}
	user += "This transcript is " + where + ".\n" + notesBlock(notes) + "\nTranscript:\n" + FormatLines(lines)
	return c.ask(ctx, rules, user)
}

func (c *Client) ask(ctx context.Context, sys, user string) (*Summary, error) {
	msgs := []Message{{Role: "system", Content: sys}, {Role: "user", Content: user}}
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		text, err := c.Chat(ctx, msgs, true, 4096)
		if err != nil {
			return nil, err
		}
		s, err := ParseSummary(text)
		if err == nil {
			return s, nil
		}
		lastErr = err
		msgs = append(msgs, Message{Role: "assistant", Content: text},
			Message{Role: "user", Content: "That was not one valid JSON object in the shape asked for. Answer again with only the JSON object."})
	}
	return nil, fmt.Errorf("the model's notes couldn't be read: %v", lastErr)
}

// ---------------------------------------------------------------- parsing

// wire is the JSON the model writes: times as "m:ss" strings.
type wire struct {
	Title    string `json:"title"`
	Overview string `json:"overview"`
	Topics   []struct {
		Title   string `json:"title"`
		Summary string `json:"summary"`
		At      any    `json:"at"`
	} `json:"topics"`
	Decisions []wireItem `json:"decisions"`
	Actions   []struct {
		Task  string `json:"task"`
		Owner string `json:"owner"`
		Due   string `json:"due"`
		At    any    `json:"at"`
	} `json:"actions"`
	KeyPoints []wireItem `json:"key_points"`
	Questions []wireItem `json:"questions"`
}

type wireItem struct {
	Text string `json:"text"`
	At   any    `json:"at"`
}

func toWire(s *Summary) map[string]any {
	at := func(p *float64) string {
		if p == nil {
			return ""
		}
		return clock(*p)
	}
	items := func(xs []Item) []map[string]string {
		out := []map[string]string{}
		for _, x := range xs {
			out = append(out, map[string]string{"text": x.Text, "at": at(x.At)})
		}
		return out
	}
	topics := []map[string]string{}
	for _, t := range s.Topics {
		topics = append(topics, map[string]string{"title": t.Title, "summary": t.Summary, "at": at(t.At)})
	}
	actions := []map[string]string{}
	for _, a := range s.Actions {
		actions = append(actions, map[string]string{"task": a.Task, "owner": a.Owner, "due": a.Due, "at": at(a.At)})
	}
	return map[string]any{"title": s.Title, "overview": s.Overview, "topics": topics,
		"decisions": items(s.Decisions), "actions": actions, "key_points": items(s.KeyPoints),
		"questions": items(s.Questions)}
}

var fence = regexp.MustCompile("(?s)^```(?:json)?\\s*(.*?)\\s*```$")

// ParseSummary reads the model's JSON, tolerating code fences, text around
// the object and times written as "m:ss", "[m:ss]" or seconds.
func ParseSummary(text string) (*Summary, error) {
	t := strings.TrimSpace(text)
	// Some models think out loud first: <think>...</think>
	if i := strings.LastIndex(t, "</think>"); i >= 0 {
		t = strings.TrimSpace(t[i+len("</think>"):])
	}
	if m := fence.FindStringSubmatch(t); m != nil {
		t = m[1]
	}
	if i, j := strings.Index(t, "{"), strings.LastIndex(t, "}"); i >= 0 && j > i {
		t = t[i : j+1]
	}
	var w wire
	if err := json.Unmarshal([]byte(t), &w); err != nil {
		return nil, err
	}
	s := &Summary{Title: clean(w.Title), Overview: clean(w.Overview), Topics: []Topic{}, Decisions: []Item{},
		Actions: []Action{}, KeyPoints: []Item{}, Questions: []Item{}}
	for _, x := range w.Topics {
		if clean(x.Title) == "" && clean(x.Summary) == "" {
			continue
		}
		s.Topics = append(s.Topics, Topic{Title: clean(x.Title), Summary: clean(x.Summary), At: parseAt(x.At)})
	}
	for _, x := range w.Actions {
		if clean(x.Task) == "" {
			continue
		}
		s.Actions = append(s.Actions, Action{Task: clean(x.Task), Owner: cleanOwner(x.Owner), Due: cleanOwner(x.Due), At: parseAt(x.At)})
	}
	conv := func(xs []wireItem) []Item {
		out := []Item{}
		seen := map[string]bool{}
		for _, x := range xs {
			k := strings.ToLower(clean(x.Text))
			if k == "" || seen[k] {
				continue
			}
			seen[k] = true
			out = append(out, Item{Text: clean(x.Text), At: parseAt(x.At)})
		}
		return out
	}
	s.Decisions, s.KeyPoints, s.Questions = conv(w.Decisions), conv(w.KeyPoints), conv(w.Questions)
	return s, nil
}

func clean(s string) string { return strings.Join(strings.Fields(s), " ") }

// cleanOwner drops the placeholders models write for "nobody said".
func cleanOwner(s string) string {
	s = clean(s)
	switch strings.ToLower(strings.Trim(s, ".")) {
	case "", "n/a", "na", "none", "unknown", "unassigned", "unspecified", "not specified", "tbd", "-", "null":
		return ""
	}
	return s
}

func parseAt(v any) *float64 {
	switch x := v.(type) {
	case float64:
		if x >= 0 {
			return &x
		}
	case string:
		s := strings.Trim(strings.TrimSpace(x), "[]()")
		if s == "" {
			return nil
		}
		parts := strings.Split(s, ":")
		if len(parts) > 3 {
			return nil
		}
		total := 0.0
		for _, p := range parts {
			f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
			if err != nil || f < 0 {
				return nil
			}
			total = total*60 + f
		}
		return &total
	}
	return nil
}

// clampTimes drops times past the end of the meeting (a model's mistake).
func clampTimes(s *Summary, duration float64) {
	if duration <= 0 {
		return
	}
	fix := func(p **float64) {
		if *p != nil && (**p > duration+5) {
			*p = nil
		}
	}
	for i := range s.Topics {
		fix(&s.Topics[i].At)
	}
	for i := range s.Actions {
		fix(&s.Actions[i].At)
	}
	for _, xs := range [][]Item{s.Decisions, s.KeyPoints, s.Questions} {
		for i := range xs {
			fix(&xs[i].At)
		}
	}
}

// Markdown renders notes for copying into a doc or an email.
func Markdown(s *Summary, title string, when time.Time, duration float64) string {
	var b strings.Builder
	if s.Title != "" && title == "" {
		title = s.Title
	}
	fmt.Fprintf(&b, "# %s\n\n", title)
	if !when.IsZero() {
		fmt.Fprintf(&b, "_%s · %s_\n\n", when.Local().Format("Mon 2 Jan 2006, 15:04"), clock(duration))
	}
	if s.Overview != "" {
		fmt.Fprintf(&b, "%s\n\n", s.Overview)
	}
	at := func(p *float64) string {
		if p == nil {
			return ""
		}
		return " (" + clock(*p) + ")"
	}
	if len(s.Decisions) > 0 {
		b.WriteString("## Decisions\n\n")
		for _, d := range s.Decisions {
			fmt.Fprintf(&b, "- %s%s\n", d.Text, at(d.At))
		}
		b.WriteString("\n")
	}
	if len(s.Actions) > 0 {
		b.WriteString("## Action items\n\n")
		for _, a := range s.Actions {
			who := ""
			if a.Owner != "" {
				who = " **" + a.Owner + "**:"
			}
			due := ""
			if a.Due != "" {
				due = " _(due " + a.Due + ")_"
			}
			fmt.Fprintf(&b, "- [ ]%s %s%s%s\n", who, a.Task, due, at(a.At))
		}
		b.WriteString("\n")
	}
	if len(s.KeyPoints) > 0 {
		b.WriteString("## Key points\n\n")
		for _, k := range s.KeyPoints {
			fmt.Fprintf(&b, "- %s%s\n", k.Text, at(k.At))
		}
		b.WriteString("\n")
	}
	if len(s.Topics) > 0 {
		b.WriteString("## Topics\n\n")
		for _, t := range s.Topics {
			fmt.Fprintf(&b, "- **%s**%s: %s\n", t.Title, at(t.At), t.Summary)
		}
		b.WriteString("\n")
	}
	if len(s.Questions) > 0 {
		b.WriteString("## Open questions\n\n")
		for _, q := range s.Questions {
			fmt.Fprintf(&b, "- %s%s\n", q.Text, at(q.At))
		}
		b.WriteString("\n")
	}
	return b.String()
}
