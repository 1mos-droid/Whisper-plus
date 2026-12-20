// Package meet keeps live meetings on disk and drives their transcription.
//
// A meeting is a folder, like a job, so every process agrees on it:
//
//	<data>/meetings/<id>/meeting.json      title, mode, status, notes, summary state
//	<data>/meetings/<id>/audio.pcm         the recording, 16 kHz int16, appended as it arrives
//	<data>/meetings/<id>/audio.wav         a playable copy, written when the meeting ends
//	<data>/meetings/<id>/summary.json      the written notes (see package llm)
//	<data>/meetings/<id>/live/...          the Python live transcriber's files
//	                                       (see whisperplus/live.py for the list)
//
// The browser sends audio in small pieces with the byte offset each starts
// at, so a retried piece is never written twice and a lost one is noticed.
package meet

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// Meeting statuses.
const (
	StatusLive      = "live"      // recording; text appears as people talk
	StatusFinishing = "finishing" // ended; the last words and the summary are being written
	StatusDone      = "done"
)

// Modes.
const (
	ModeRoom = "room" // one microphone in the room
	ModeCall = "call" // an online call: the call's audio plus your microphone
)

// SampleRate of audio.pcm.
const SampleRate = 16000

// DefaultModel transcribes meetings: Parakeet int8 on the CPU is quick
// enough to keep up with speech on an ordinary laptop.
const DefaultModel = "parakeet-onnx"

// Note is something the person added while the meeting ran: a typed note,
// or a mark on an important moment ("At" is seconds into the recording).
type Note struct {
	ID   int     `json:"id"`
	Kind string  `json:"kind"` // "note" or "mark"
	At   float64 `json:"at"`
	Text string  `json:"text"`
}

// Meeting is one meeting and where it stands.
type Meeting struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	// TitleAuto: nobody named the meeting, so the notes may name it.
	TitleAuto     bool     `json:"title_auto"`
	Mode          string   `json:"mode"`
	Channels      int      `json:"channels"`
	ChannelLabels []string `json:"channel_labels"`
	Language      string   `json:"language"`
	Glossary      string   `json:"glossary,omitempty"`
	Model         string   `json:"model"`
	Status        string   `json:"status"`
	Notes         []Note   `json:"notes"`
	// Paused is set by the browser: no audio is expected meanwhile.
	Paused bool `json:"paused"`

	CreatedAt time.Time  `json:"created_at"`
	UpdatedAt time.Time  `json:"updated_at"`
	EndedAt   *time.Time `json:"ended_at,omitempty"`

	// After the meeting: the full pipeline run (speaker labels) and the summary.
	JobID         string `json:"job_id,omitempty"`
	SummaryState  string `json:"summary_state,omitempty"` // "", "waiting", "running", "done", "failed", "off"
	SummaryDetail string `json:"summary_detail,omitempty"`
	SummarySource string `json:"summary_source,omitempty"` // "live" or "full": which transcript it read
	FullTried     bool   `json:"full_tried,omitempty"`     // notes from the full transcript were attempted
	Error         string `json:"error,omitempty"`
}

// Seconds is how much audio has been recorded.
func Seconds(m *Meeting, bytes int64) float64 {
	ch := m.Channels
	if ch < 1 {
		ch = 1
	}
	return float64(bytes) / float64(2*ch*SampleRate)
}

var ErrNotFound = store.ErrNotFound

var idPattern = regexp.MustCompile(`^m[0-9a-z]{8,40}$`)

// ValidID reports whether id could name a meeting (never a path).
func ValidID(id string) bool { return idPattern.MatchString(id) }

// NewID is time-ordered and unguessable, like a job id.
func NewID() string {
	b := make([]byte, 5)
	_, _ = rand.Read(b)
	return "m" + strconv.FormatInt(time.Now().UnixMicro(), 36) + hex.EncodeToString(b)
}

// Root is the meetings folder of a data folder.
func Root(st *store.Store) string { return filepath.Join(st.Root, "meetings") }

// Dir is one meeting's folder.
func Dir(st *store.Store, id string) string { return filepath.Join(Root(st), id) }

func LiveDir(st *store.Store, id string) string { return filepath.Join(Dir(st, id), "live") }
func PCMPath(st *store.Store, id string) string { return filepath.Join(Dir(st, id), "audio.pcm") }
func WAVPath(st *store.Store, id string) string { return filepath.Join(Dir(st, id), "audio.wav") }
func SummaryPath(st *store.Store, id string) string {
	return filepath.Join(Dir(st, id), "summary.json")
}
func metaPath(st *store.Store, id string) string { return filepath.Join(Dir(st, id), "meeting.json") }
func lockPath(st *store.Store, id string) string { return filepath.Join(Dir(st, id), ".lock") }

// LiveConfig is what the Python live transcriber reads (live/config.json).
type LiveConfig struct {
	Channels      int      `json:"channels"`
	ChannelLabels []string `json:"channel_labels"`
	Model         string   `json:"model"`
	Language      string   `json:"language"`
	VocabFile     string   `json:"vocab_file,omitempty"`
}

// Create writes a new meeting and the live transcriber's config, so the
// transcriber starts following it straight away.
func Create(st *store.Store, m *Meeting, vocabFile string) error {
	if !ValidID(m.ID) {
		return fmt.Errorf("invalid meeting id %q", m.ID)
	}
	now := time.Now().UTC()
	m.CreatedAt, m.UpdatedAt = now, now
	if m.Notes == nil {
		m.Notes = []Note{}
	}
	if err := os.MkdirAll(LiveDir(st, m.ID), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(PCMPath(st, m.ID), os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	f.Close()
	cfg := LiveConfig{Channels: m.Channels, ChannelLabels: m.ChannelLabels, Model: m.Model,
		Language: m.Language, VocabFile: vocabFile}
	b, _ := json.MarshalIndent(cfg, "", "  ")
	if err := store.AtomicWrite(filepath.Join(LiveDir(st, m.ID), "config.json"), b); err != nil {
		return err
	}
	if err := write(st, m); err != nil {
		return err
	}
	st.Touch()
	return nil
}

func write(st *store.Store, m *Meeting) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return store.AtomicWrite(metaPath(st, m.ID), b)
}

// Get reads one meeting.
func Get(st *store.Store, id string) (*Meeting, error) {
	if !ValidID(id) {
		return nil, ErrNotFound
	}
	b, err := os.ReadFile(metaPath(st, id))
	if errors.Is(err, os.ErrNotExist) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	var m Meeting
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("meeting %s is unreadable: %w", id, err)
	}
	if m.Notes == nil {
		m.Notes = []Note{}
	}
	return &m, nil
}

// Update changes a meeting under its lock. fn may return an error to abort.
func Update(st *store.Store, id string, fn func(m *Meeting) error) (*Meeting, error) {
	if !ValidID(id) {
		return nil, ErrNotFound
	}
	if _, err := os.Stat(Dir(st, id)); err != nil {
		return nil, ErrNotFound
	}
	unlock, err := store.LockFile(lockPath(st, id))
	if err != nil {
		return nil, err
	}
	defer unlock()
	m, err := Get(st, id)
	if err != nil {
		return nil, err
	}
	if err := fn(m); err != nil {
		return nil, err
	}
	m.UpdatedAt = time.Now().UTC()
	if err := write(st, m); err != nil {
		return nil, err
	}
	st.Touch()
	return m, nil
}

// List returns every meeting, newest first.
func List(st *store.Store) ([]*Meeting, error) {
	entries, err := os.ReadDir(Root(st))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []*Meeting
	for _, e := range entries {
		if !e.IsDir() || !ValidID(e.Name()) {
			continue
		}
		if m, err := Get(st, e.Name()); err == nil {
			out = append(out, m)
		}
	}
	sort.Slice(out, func(a, b int) bool { return out[a].ID > out[b].ID })
	return out, nil
}

// Delete removes a meeting and its recording.
func Delete(st *store.Store, id string) error {
	if !ValidID(id) {
		return ErrNotFound
	}
	if _, err := os.Stat(Dir(st, id)); err != nil {
		return ErrNotFound
	}
	if err := os.RemoveAll(Dir(st, id)); err != nil {
		return err
	}
	st.Touch()
	return nil
}

// ---------------------------------------------------------------- audio

// ErrOffset means a piece of audio doesn't start where the recording ends.
type ErrOffset struct{ Have int64 }

func (e ErrOffset) Error() string { return fmt.Sprintf("the recording has %d bytes", e.Have) }

// Append adds audio that starts at byte `offset` of the recording.
//
//   - offset == current size: appended.
//   - the piece is already there in full (a retry whose reply was lost):
//     nothing is written and it counts as success.
//   - anything else: ErrOffset with the current size, so the browser can
//     carry on from there.
//
// It returns the recording's size afterwards.
func Append(st *store.Store, m *Meeting, offset int64, data []byte) (int64, error) {
	frame := int64(2 * max(m.Channels, 1))
	if int64(len(data))%frame != 0 || offset%frame != 0 {
		return 0, fmt.Errorf("audio must be whole %d-byte samples", frame)
	}
	unlock, err := store.LockFile(lockPath(st, m.ID) + ".audio")
	if err != nil {
		return 0, err
	}
	defer unlock()
	f, err := os.OpenFile(PCMPath(st, m.ID), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return 0, err
	}
	size := fi.Size()
	end := offset + int64(len(data))
	switch {
	case offset == size:
		if _, err := f.WriteAt(data, size); err != nil {
			return size, err
		}
		return end, nil
	case end <= size:
		return size, nil // already have it
	default:
		return size, ErrOffset{Have: size}
	}
}

// Size is how many bytes of audio the recording has.
func Size(st *store.Store, id string) int64 {
	fi, err := os.Stat(PCMPath(st, id))
	if err != nil {
		return 0
	}
	return fi.Size()
}

// WAVHeader is a 44-byte PCM WAV header for dataBytes of 16-bit audio.
func WAVHeader(channels int, dataBytes int64) []byte {
	if channels < 1 {
		channels = 1
	}
	var b bytes.Buffer
	le := binary.LittleEndian
	b.WriteString("RIFF")
	_ = binary.Write(&b, le, uint32(min(36+dataBytes, 0xFFFFFFFF)))
	b.WriteString("WAVEfmt ")
	_ = binary.Write(&b, le, uint32(16))
	_ = binary.Write(&b, le, uint16(1))
	_ = binary.Write(&b, le, uint16(channels))
	_ = binary.Write(&b, le, uint32(SampleRate))
	_ = binary.Write(&b, le, uint32(SampleRate*2*channels))
	_ = binary.Write(&b, le, uint16(2*channels))
	_ = binary.Write(&b, le, uint16(16))
	b.WriteString("data")
	_ = binary.Write(&b, le, uint32(min(dataBytes, 0xFFFFFFFF)))
	return b.Bytes()
}

// WriteWAV makes audio.wav from audio.pcm (atomically), for playback and
// for the full pipeline run after the meeting.
func WriteWAV(st *store.Store, m *Meeting) (string, error) {
	src, err := os.Open(PCMPath(st, m.ID))
	if err != nil {
		return "", err
	}
	defer src.Close()
	fi, err := src.Stat()
	if err != nil {
		return "", err
	}
	dst := WAVPath(st, m.ID)
	tmp, err := os.CreateTemp(filepath.Dir(dst), ".audio.wav.*.tmp")
	if err != nil {
		return "", err
	}
	ok := false
	defer func() {
		if !ok {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	if _, err := tmp.Write(WAVHeader(m.Channels, fi.Size())); err != nil {
		return "", err
	}
	if _, err := io.Copy(tmp, src); err != nil {
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	if err := os.Rename(tmp.Name(), dst); err != nil {
		return "", err
	}
	ok = true
	return dst, nil
}

// ---------------------------------------------------------------- live text

// Word is one word of live text (short keys keep the file small).
type Word struct {
	S float64  `json:"s"`
	E float64  `json:"e"`
	T string   `json:"t"`
	C *float64 `json:"c,omitempty"`
}

// Segment is one final sentence from the live transcriber.
type Segment struct {
	ID      int     `json:"id"`
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Text    string  `json:"text"`
	Speaker string  `json:"speaker,omitempty"`
	Approx  bool    `json:"approx,omitempty"`
	Words   []Word  `json:"words,omitempty"`
}

// Partial is the sentence still being spoken.
type Partial struct {
	Text  string  `json:"text,omitempty"`
	Start float64 `json:"start,omitempty"`
}

// LiveStatus is the transcriber's heartbeat for a meeting.
type LiveStatus struct {
	State        string  `json:"state"` // "loading", "live", "done", "error"
	Error        string  `json:"error,omitempty"`
	HeardS       float64 `json:"heard_s"`
	TranscribedS float64 `json:"transcribed_s"`
	AvailableS   float64 `json:"available_s"`
	BehindS      float64 `json:"behind_s"`
	At           float64 `json:"at"`
}

// ReadSegments reads final sentences starting at byte offset `from` of
// segments.jsonl. It returns them and the offset to read from next time.
// A line that is still being written (no newline yet) is left for later.
func ReadSegments(st *store.Store, id string, from int64) ([]Segment, int64, error) {
	f, err := os.Open(filepath.Join(LiveDir(st, id), "segments.jsonl"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, 0, nil
	}
	if err != nil {
		return nil, from, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, from, err
	}
	if fi.Size() < from { // rewritten after a restart: read again from the start
		from = 0
	}
	if _, err := f.Seek(from, io.SeekStart); err != nil {
		return nil, from, err
	}
	r := bufio.NewReaderSize(f, 64<<10)
	var out []Segment
	pos := from
	for {
		line, err := r.ReadBytes('\n')
		if err != nil { // EOF: an unfinished line stays for next time
			break
		}
		pos += int64(len(line))
		var s Segment
		if json.Unmarshal(line, &s) == nil && strings.TrimSpace(s.Text) != "" {
			out = append(out, s)
		}
	}
	return out, pos, nil
}

// ReadPartial reads the sentence being spoken ("" if none).
func ReadPartial(st *store.Store, id string) Partial {
	var p Partial
	b, err := os.ReadFile(filepath.Join(LiveDir(st, id), "partial.json"))
	if err == nil {
		_ = json.Unmarshal(b, &p)
	}
	return p
}

// ReadStatus reads the transcriber's heartbeat.
func ReadStatus(st *store.Store, id string) (LiveStatus, bool) {
	var s LiveStatus
	b, err := os.ReadFile(filepath.Join(LiveDir(st, id), "status.json"))
	if err != nil || json.Unmarshal(b, &s) != nil {
		return s, false
	}
	return s, true
}

// LiveDone reports whether every recorded word has been transcribed after the end.
func LiveDone(st *store.Store, id string) bool {
	_, err := os.Stat(filepath.Join(LiveDir(st, id), "done"))
	return err == nil
}

// RequestStop tells the live transcriber the recording has ended.
func RequestStop(st *store.Store, id string) error {
	return store.AtomicWrite(filepath.Join(LiveDir(st, id), "stop"), []byte(time.Now().UTC().Format(time.RFC3339)))
}

// ClockTime formats seconds as m:ss or h:mm:ss, the way the transcript shows them.
func ClockTime(s float64) string {
	if s < 0 {
		s = 0
	}
	t := int(s)
	if t >= 3600 {
		return fmt.Sprintf("%d:%02d:%02d", t/3600, t/60%60, t%60)
	}
	return fmt.Sprintf("%d:%02d", t/60, t%60)
}

// ParseClock reads "m:ss", "h:mm:ss" or plain seconds. ok is false if it can't.
func ParseClock(s string) (float64, bool) {
	s = strings.Trim(strings.TrimSpace(s), "[]()")
	if s == "" {
		return 0, false
	}
	parts := strings.Split(s, ":")
	if len(parts) > 3 {
		return 0, false
	}
	total := 0.0
	for _, p := range parts {
		v, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
		if err != nil || v < 0 {
			return 0, false
		}
		total = total*60 + v
	}
	return total, true
}
