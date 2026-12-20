package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/llm"
	"github.com/1mos-droid/whisper-plus/web/internal/meet"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// While a meeting is recorded live, queued transcriptions wait: the job
// runner may be in any process, so this is set wherever the api is used.
func init() { engine.Hold = meet.AnyLive }

// noMeetRunner: tests drive meetings themselves.
var noMeetRunner bool

// SetMeetRunner turns the meeting runner on or off for tests.
func SetMeetRunner(on bool) { noMeetRunner = !on }

func meetStore(w http.ResponseWriter) (*store.Store, bool) {
	st, ok := getStore(w)
	if !ok {
		return nil, false
	}
	if !noMeetRunner {
		meet.Ensure(st)
	}
	return st, true
}

// MaxAudioPiece is the largest piece of audio one request may carry
// (the browser sends about half a second at a time).
const MaxAudioPiece = 4 << 20

// MeetingView is a meeting as the list and the page see it.
type MeetingView struct {
	*meet.Meeting
	Seconds float64 `json:"seconds"`
	Bytes   int64   `json:"bytes"`
	// What the after-meeting run (speaker labels) is doing.
	Job *JobBrief `json:"job,omitempty"`
}

// JobBrief is the part of a job a meeting page needs.
type JobBrief struct {
	ID       string         `json:"id"`
	Status   string         `json:"status"`
	Progress store.Progress `json:"progress"`
	Error    string         `json:"error,omitempty"`
}

func meetingView(st *store.Store, m *meet.Meeting) MeetingView {
	size := meet.Size(st, m.ID)
	v := MeetingView{Meeting: m, Seconds: meet.Seconds(m, size), Bytes: size}
	if m.JobID != "" {
		if j, err := st.Get(m.JobID); err == nil {
			v.Job = &JobBrief{ID: j.ID, Status: j.Status, Progress: j.Progress, Error: j.Error}
		}
	}
	return v
}

// Meetings handles /api/meetings: GET lists them, POST starts one.
func Meetings(w http.ResponseWriter, r *http.Request) {
	st, ok := meetStore(w)
	if !ok {
		return
	}
	switch r.Method {
	case http.MethodGet:
		ms, err := meet.List(st)
		if err != nil {
			failErr(w, err)
			return
		}
		out := make([]MeetingView, 0, len(ms))
		for _, m := range ms {
			out = append(out, meetingView(st, m))
		}
		writeJSON(w, http.StatusOK, map[string]any{"meetings": out})
	case http.MethodPost:
		createMeeting(w, r, st)
	default:
		methodNotAllowed(w)
	}
}

type createReq struct {
	Title    string `json:"title"`
	Mode     string `json:"mode"`
	Channels int    `json:"channels"` // 2 = microphone + call audio
	Language string `json:"language"`
	Glossary string `json:"glossary"`
	Model    string `json:"model"`
}

// LiveModels can keep up with speech on a laptop CPU.
var LiveModels = map[string]bool{"parakeet-onnx": true, "parakeet-v3-onnx": true}

func createMeeting(w http.ResponseWriter, r *http.Request, st *store.Store) {
	var req createReq
	if !readJSON(w, r, &req) {
		return
	}
	if req.Mode != meet.ModeRoom && req.Mode != meet.ModeCall {
		fail(w, http.StatusBadRequest, `mode must be "room" or "call"`)
		return
	}
	if req.Channels == 0 {
		req.Channels = 1
	}
	if req.Channels != 1 && req.Channels != 2 {
		fail(w, http.StatusBadRequest, "channels must be 1 or 2")
		return
	}
	if req.Channels == 2 && req.Mode != meet.ModeCall {
		fail(w, http.StatusBadRequest, "two channels are for calls (your microphone and the call)")
		return
	}
	if req.Model == "" {
		req.Model = meet.DefaultModel
	}
	if !LiveModels[req.Model] {
		fail(w, http.StatusBadRequest, fmt.Sprintf("%q can't keep up live; use parakeet-onnx or parakeet-v3-onnx", req.Model))
		return
	}
	if req.Language == "" && req.Model == "parakeet-onnx" {
		req.Language = "en"
	}
	settings := store.Settings{Model: req.Model, Language: req.Language, Glossary: req.Glossary}
	if err := ValidateSettings(st, &settings); err != nil {
		fail(w, http.StatusBadRequest, err.Error())
		return
	}
	vocab := ""
	if req.Glossary != "" {
		vocab, _ = engine.GlossaryPath(st, req.Glossary)
	}
	title := cleanMeetingTitle(req.Title)
	auto := title == ""
	if auto {
		title = "Meeting, " + time.Now().Local().Format("Mon 2 Jan, 15:04")
	}
	labels := []string{}
	switch {
	case req.Channels == 2:
		labels = []string{"You", "Others"}
	case req.Mode == meet.ModeCall:
		labels = []string{"Others"}
	}
	m := &meet.Meeting{ID: meet.NewID(), Title: title, TitleAuto: auto, Mode: req.Mode, Channels: req.Channels,
		ChannelLabels: labels, Language: settings.Language, Glossary: req.Glossary, Model: req.Model,
		Status: meet.StatusLive}
	if err := meet.Create(st, m, vocab); err != nil {
		failErr(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, meetingView(st, m))
}

func cleanMeetingTitle(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if utf8.RuneCountInString(s) > 120 {
		s = string([]rune(s)[:120])
	}
	return s
}

func meetingFrom(w http.ResponseWriter, r *http.Request) (*store.Store, *meet.Meeting, bool) {
	st, ok := meetStore(w)
	if !ok {
		return nil, nil, false
	}
	m, err := meet.Get(st, r.PathValue("id"))
	if err != nil {
		failErr(w, err)
		return nil, nil, false
	}
	return st, m, true
}

// MeetingDetail is everything the meeting page shows.
type MeetingDetail struct {
	MeetingView
	Segments  []meet.Segment   `json:"segments"`
	Partial   meet.Partial     `json:"partial"`
	Live      *meet.LiveStatus `json:"live,omitempty"`
	LiveNotes meet.LiveNotes   `json:"live_notes"`
	Summary   *llm.Summary     `json:"summary"`
	Cursor    int64            `json:"cursor"` // where the event stream continues the transcript
	// FullSegments: the full transcript with speaker labels, once its job is done.
	FullSegments []meet.Segment `json:"full_segments,omitempty"`
}

func detail(st *store.Store, m *meet.Meeting) MeetingDetail {
	segs, cur, _ := meet.ReadSegments(st, m.ID, 0)
	if segs == nil {
		segs = []meet.Segment{}
	}
	d := MeetingDetail{MeetingView: meetingView(st, m), Segments: segs, Partial: meet.ReadPartial(st, m.ID),
		LiveNotes: meet.ReadLiveNotes(st, m.ID), Summary: meet.ReadSummary(st, m.ID), Cursor: cur}
	if s, ok := meet.ReadStatus(st, m.ID); ok {
		d.Live = &s
	}
	if d.LiveNotes.Parts == nil {
		d.LiveNotes.Parts = []meet.LivePart{}
	}
	if m.JobID != "" {
		if full, err := meet.FullSegments(st, m.JobID); err == nil {
			d.FullSegments = full
		}
	}
	return d
}

// Meeting handles /api/meetings/{id}: GET, PATCH {title, paused}, DELETE.
func Meeting(w http.ResponseWriter, r *http.Request) {
	st, m, ok := meetingFrom(w, r)
	if !ok {
		return
	}
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, detail(st, m))
	case http.MethodPatch:
		var req struct {
			Title  *string `json:"title"`
			Paused *bool   `json:"paused"`
		}
		if !readJSON(w, r, &req) {
			return
		}
		if req.Title != nil && cleanMeetingTitle(*req.Title) == "" {
			fail(w, http.StatusBadRequest, "the title can't be empty")
			return
		}
		m, err := meet.Update(st, m.ID, func(m *meet.Meeting) error {
			if req.Title != nil {
				m.Title, m.TitleAuto = cleanMeetingTitle(*req.Title), false
			}
			if req.Paused != nil && m.Status == meet.StatusLive {
				m.Paused = *req.Paused
			}
			return nil
		})
		if err != nil {
			failErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, meetingView(st, m))
	case http.MethodDelete:
		if m.Status == meet.StatusLive {
			_ = meet.End(st, m.ID)
		}
		if err := meet.Delete(st, m.ID); err != nil {
			failErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"deleted": m.ID})
	default:
		methodNotAllowed(w)
	}
}

// MeetingAudio handles /api/meetings/{id}/audio.
//
//	POST ?offset=N   raw little-endian int16 samples (interleaved if two
//	                 channels) that start at byte N of the recording.
//	                 Replies {"bytes": size}. A mismatch replies 409 with the
//	                 size the server has, so the browser can continue from it.
//	GET              the recording as WAV, playable while it is still growing.
func MeetingAudio(w http.ResponseWriter, r *http.Request) {
	st, m, ok := meetingFrom(w, r)
	if !ok {
		return
	}
	switch r.Method {
	case http.MethodPost:
		if m.Status != meet.StatusLive {
			fail(w, http.StatusConflict, "this meeting has ended")
			return
		}
		offset, err := strconv.ParseInt(r.URL.Query().Get("offset"), 10, 64)
		if err != nil || offset < 0 {
			fail(w, http.StatusBadRequest, "offset must be a byte position")
			return
		}
		data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, MaxAudioPiece))
		if err != nil {
			fail(w, http.StatusRequestEntityTooLarge, "audio piece too large")
			return
		}
		size, err := meet.Append(st, m, offset, data)
		var off meet.ErrOffset
		if errors.As(err, &off) {
			writeJSON(w, http.StatusConflict, map[string]any{"error": "offset mismatch", "bytes": off.Have})
			return
		}
		if err != nil {
			fail(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"bytes": size})
	case http.MethodGet:
		if meet.LiveDone(st, m.ID) {
			if _, err := os.Stat(meet.WAVPath(st, m.ID)); err == nil {
				serveFile(w, r, meet.WAVPath(st, m.ID), "audio/wav", downloadName(r, m.Title, ".wav"))
				return
			}
		}
		serveGrowingWAV(w, r, st, m)
	default:
		methodNotAllowed(w)
	}
}

func downloadName(r *http.Request, title, ext string) string {
	if r.URL.Query().Get("download") == "" {
		return ""
	}
	return downloadBase(title) + ext
}

// wavReader is a WAV header followed by the PCM file, seekable for Range.
type wavReader struct {
	head []byte
	f    *os.File
	size int64
	pos  int64
}

func (w *wavReader) Read(p []byte) (int, error) {
	total := int64(len(w.head)) + w.size
	if w.pos >= total {
		return 0, io.EOF
	}
	if w.pos < int64(len(w.head)) {
		n := copy(p, w.head[w.pos:])
		w.pos += int64(n)
		return n, nil
	}
	off := w.pos - int64(len(w.head))
	if max := w.size - off; int64(len(p)) > max {
		p = p[:max]
	}
	n, err := w.f.ReadAt(p, off)
	w.pos += int64(n)
	if err == io.EOF && n > 0 {
		err = nil
	}
	return n, err
}

func (w *wavReader) Seek(offset int64, whence int) (int64, error) {
	total := int64(len(w.head)) + w.size
	switch whence {
	case io.SeekStart:
	case io.SeekCurrent:
		offset += w.pos
	case io.SeekEnd:
		offset += total
	}
	if offset < 0 {
		return 0, errors.New("negative position")
	}
	w.pos = offset
	return offset, nil
}

func serveGrowingWAV(w http.ResponseWriter, r *http.Request, st *store.Store, m *meet.Meeting) {
	f, err := os.Open(meet.PCMPath(st, m.ID))
	if err != nil {
		fail(w, http.StatusNotFound, "no audio yet")
		return
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		failErr(w, err)
		return
	}
	frame := int64(2 * max(m.Channels, 1))
	size := fi.Size() / frame * frame // a snapshot: what has arrived so far
	w.Header().Set("Content-Type", "audio/wav")
	w.Header().Set("Cache-Control", "no-store")
	if name := downloadName(r, m.Title, ".wav"); name != "" {
		w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": name}))
	}
	http.ServeContent(w, r, "audio.wav", fi.ModTime(), &wavReader{head: meet.WAVHeader(m.Channels, size), f: f, size: size})
}

// MeetingEnd handles POST /api/meetings/{id}/end.
func MeetingEnd(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	st, m, ok := meetingFrom(w, r)
	if !ok {
		return
	}
	if err := meet.End(st, m.ID); err != nil {
		failErr(w, err)
		return
	}
	m, _ = meet.Get(st, m.ID)
	writeJSON(w, http.StatusOK, meetingView(st, m))
}

// MeetingNotes handles /api/meetings/{id}/notes:
// POST {kind: "note"|"mark", text, at} adds one; DELETE ?id=N removes one.
func MeetingNotes(w http.ResponseWriter, r *http.Request) {
	st, m, ok := meetingFrom(w, r)
	if !ok {
		return
	}
	switch r.Method {
	case http.MethodPost:
		var req meet.Note
		if !readJSON(w, r, &req) {
			return
		}
		req.Text = strings.TrimSpace(req.Text)
		if req.Kind != "note" && req.Kind != "mark" {
			fail(w, http.StatusBadRequest, `kind must be "note" or "mark"`)
			return
		}
		if req.Kind == "note" && req.Text == "" {
			fail(w, http.StatusBadRequest, "the note is empty")
			return
		}
		if utf8.RuneCountInString(req.Text) > 2000 {
			fail(w, http.StatusBadRequest, "notes are limited to 2,000 characters")
			return
		}
		if req.At < 0 {
			req.At = 0
		}
		var added meet.Note
		m, err := meet.Update(st, m.ID, func(m *meet.Meeting) error {
			if len(m.Notes) >= 500 {
				return errors.New("this meeting already has 500 notes")
			}
			next := 1
			for _, n := range m.Notes {
				next = max(next, n.ID+1)
			}
			added = meet.Note{ID: next, Kind: req.Kind, At: req.At, Text: req.Text}
			m.Notes = append(m.Notes, added)
			return nil
		})
		if err != nil {
			fail(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusCreated, map[string]any{"note": added, "notes": m.Notes})
	case http.MethodDelete:
		id, _ := strconv.Atoi(r.URL.Query().Get("id"))
		m, err := meet.Update(st, m.ID, func(m *meet.Meeting) error {
			out := m.Notes[:0]
			for _, n := range m.Notes {
				if n.ID != id {
					out = append(out, n)
				}
			}
			m.Notes = out
			return nil
		})
		if err != nil {
			failErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"notes": m.Notes})
	default:
		methodNotAllowed(w)
	}
}

// MeetingRewrite handles POST /api/meetings/{id}/rewrite: write the notes again.
func MeetingRewrite(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	st, m, ok := meetingFrom(w, r)
	if !ok {
		return
	}
	if err := meet.Rewrite(st, m.ID); err != nil {
		fail(w, http.StatusConflict, err.Error())
		return
	}
	m, _ = meet.Get(st, m.ID)
	writeJSON(w, http.StatusAccepted, meetingView(st, m))
}

// MeetingExport handles GET /api/meetings/{id}/export?format=md|txt.
func MeetingExport(w http.ResponseWriter, r *http.Request) {
	st, m, ok := meetingFrom(w, r)
	if !ok {
		return
	}
	format := r.URL.Query().Get("format")
	var body, ctype, ext string
	switch format {
	case "", "md":
		s := meet.ReadSummary(st, m.ID)
		var b strings.Builder
		if s != nil {
			b.WriteString(llm.Markdown(s, m.Title, m.CreatedAt, meet.Seconds(m, meet.Size(st, m.ID))))
		} else {
			fmt.Fprintf(&b, "# %s\n\n", m.Title)
		}
		if len(m.Notes) > 0 {
			b.WriteString("## Your notes\n\n")
			for _, n := range m.Notes {
				if n.Kind == "mark" {
					fmt.Fprintf(&b, "- (%s) Marked as important%s\n", meet.ClockTime(n.At), prefixColon(n.Text))
				} else {
					fmt.Fprintf(&b, "- (%s) %s\n", meet.ClockTime(n.At), n.Text)
				}
			}
			b.WriteString("\n")
		}
		b.WriteString("## Transcript\n\n")
		b.WriteString(transcriptText(st, m))
		body, ctype, ext = b.String(), "text/markdown; charset=utf-8", ".md"
	case "txt":
		body, ctype, ext = transcriptText(st, m), "text/plain; charset=utf-8", ".txt"
	default:
		fail(w, http.StatusBadRequest, "format must be md or txt")
		return
	}
	w.Header().Set("Content-Type", ctype)
	w.Header().Set("Cache-Control", "no-store")
	if r.URL.Query().Get("download") != "" {
		w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": downloadBase(m.Title) + ext}))
	}
	_, _ = io.WriteString(w, body)
}

func prefixColon(s string) string {
	if s == "" {
		return ""
	}
	return ": " + s
}

// transcriptText is the best transcript there is: the full one (with
// speaker names) once it's ready, else the live one.
func transcriptText(st *store.Store, m *meet.Meeting) string {
	var lines []llm.Line
	if m.JobID != "" {
		if l, err := meet.FullLines(st, m.JobID); err == nil {
			lines = l
		}
	}
	if lines == nil {
		segs, _, _ := meet.ReadSegments(st, m.ID, 0)
		for _, s := range segs {
			lines = append(lines, llm.Line{At: s.Start, Speaker: s.Speaker, Text: s.Text})
		}
	}
	return llm.FormatLines(lines)
}

// ---------------------------------------------------------------- live stream

// MeetingPoll is how often the meeting stream looks for new text.
var MeetingPoll = 120 * time.Millisecond

// MeetingEvents streams one meeting as Server-Sent Events:
//
//	event: snapshot  data: MeetingDetail                   (once, on connect)
//	event: segments  data: {"segments": [...], "cursor": N} (new final text)
//	event: partial   data: {"text": "...", "start": s}     (the sentence being spoken)
//	event: live      data: LiveStatus                      (transcriber heartbeat)
//	event: meeting   data: MeetingView                     (status, notes, summary state changed)
//	event: summary   data: Summary                         (notes written or rewritten)
//	event: notes     data: LiveNotes                       (notes so far, during the meeting)
//
// ?cursor=N resumes the transcript after a reconnect without resending it.
func MeetingEvents(w http.ResponseWriter, r *http.Request) {
	st, m, ok := meetingFrom(w, r)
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
	var cursor int64 = -1
	if c := r.URL.Query().Get("cursor"); c != "" {
		if v, err := strconv.ParseInt(c, 10, 64); err == nil && v >= 0 {
			cursor = v
		}
	}
	streamMeeting(r.Context(), st, m.ID, cursor, send)
}

func fileStamp(path string) string {
	fi, err := os.Stat(path)
	if err != nil {
		return ""
	}
	return fmt.Sprintf("%d:%d", fi.Size(), fi.ModTime().UnixNano())
}

func streamMeeting(ctx context.Context, st *store.Store, id string, cursor int64, send func(string, any) bool) {
	m, err := meet.Get(st, id)
	if err != nil {
		return
	}
	if cursor < 0 {
		d := detail(st, m)
		if !send("snapshot", d) {
			return
		}
		cursor = d.Cursor
	} else if !send("meeting", meetingView(st, m)) {
		return
	}
	dir := meet.Dir(st, id)
	live := meet.LiveDir(st, id)
	stamps := map[string]string{
		"partial": fileStamp(live + "/partial.json"),
		"status":  fileStamp(live + "/status.json"),
		"meeting": fileStamp(dir + "/meeting.json"),
		"summary": fileStamp(dir + "/summary.json"),
		"notes":   fileStamp(dir + "/live_notes.json"),
		"job":     "",
	}
	if v := meetingView(st, m); v.Job != nil {
		b, _ := json.Marshal(v.Job)
		stamps["job"] = string(b)
	}
	tick := time.NewTicker(MeetingPoll)
	defer tick.Stop()
	ping := time.NewTicker(15 * time.Second)
	defer ping.Stop()
	changed := func(key, path string) bool {
		s := fileStamp(path)
		if s == stamps[key] {
			return false
		}
		stamps[key] = s
		return s != ""
	}
	for {
		select {
		case <-ctx.Done():
			return
		case <-ping.C:
			if !send("ping", map[string]int64{"t": time.Now().Unix()}) {
				return
			}
		case <-tick.C:
			if _, err := os.Stat(dir); err != nil {
				send("deleted", map[string]string{"id": id})
				return
			}
			segs, next, err := meet.ReadSegments(st, id, cursor)
			if err == nil && next < cursor { // rewritten after a transcriber restart
				all, n2, _ := meet.ReadSegments(st, id, 0)
				segs, next = all, n2
				if !send("reset", map[string]any{"segments": all, "cursor": n2}) {
					return
				}
				segs = nil
			}
			if len(segs) > 0 {
				if !send("segments", map[string]any{"segments": segs, "cursor": next}) {
					return
				}
			}
			if err == nil {
				cursor = next
			}
			if changed("partial", live+"/partial.json") {
				if !send("partial", meet.ReadPartial(st, id)) {
					return
				}
			}
			if changed("status", live+"/status.json") {
				if s, ok := meet.ReadStatus(st, id); ok && !send("live", s) {
					return
				}
			}
			metaChanged := changed("meeting", dir+"/meeting.json")
			m, err := meet.Get(st, id)
			if err != nil {
				continue
			}
			v := meetingView(st, m)
			if v.Job != nil {
				b, _ := json.Marshal(v.Job)
				if string(b) != stamps["job"] {
					stamps["job"] = string(b)
					metaChanged = true
				}
			}
			if metaChanged && !send("meeting", v) {
				return
			}
			if changed("summary", dir+"/summary.json") {
				if s := meet.ReadSummary(st, id); s != nil && !send("summary", s) {
					return
				}
			}
			if changed("notes", dir+"/live_notes.json") {
				if !send("notes", meet.ReadLiveNotes(st, id)) {
					return
				}
			}
		}
	}
}

// ---------------------------------------------------------------- note writer settings

// NoteSettings handles /api/settings/notes: GET (key hidden), PUT to save.
func NoteSettings(w http.ResponseWriter, r *http.Request) {
	st, ok := getStore(w)
	if !ok {
		return
	}
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, llm.PublicView(st))
	case http.MethodPut:
		var req struct {
			llm.Config
			ClearKey bool `json:"clear_key"`
		}
		if !readJSON(w, r, &req) {
			return
		}
		if err := llm.Save(st, req.Config, req.ClearKey); err != nil {
			fail(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, llm.PublicView(st))
	default:
		methodNotAllowed(w)
	}
}

// NoteSettingsTest handles POST /api/settings/notes/test: lists the
// server's models and asks the chosen one for a two-word reply, so the
// person knows notes will work before a meeting depends on it.
func NoteSettingsTest(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		methodNotAllowed(w)
		return
	}
	st, ok := getStore(w)
	if !ok {
		return
	}
	cfg := llm.Load(st)
	if p := cfg.Problem(); p != "" {
		writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": p})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
	defer cancel()
	c := llm.New(cfg)
	models, mErr := c.Models(ctx)
	start := time.Now()
	reply, err := c.Chat(ctx, []llm.Message{{Role: "user", Content: `Reply with exactly: {"ok": true}`}}, true, 200)
	out := map[string]any{"ok": err == nil, "models": models, "seconds": time.Since(start).Seconds()}
	if err != nil {
		out["error"] = err.Error()
	} else {
		out["reply"] = strings.TrimSpace(reply)
	}
	if mErr != nil {
		out["models_error"] = mErr.Error()
	}
	writeJSON(w, http.StatusOK, out)
}
