// Package store keeps every job on disk, one folder per job.
//
// The file system is the single source of truth. In `next dev` each Go
// route runs in its own process, and in production they share one, so no
// state may live only in memory: every change is written atomically
// (temp file + rename) under a per-job file lock, and a version file is
// bumped so the event stream in any process can notice it.
//
//	<data>/
//	  jobs/<id>/job.json      metadata, settings, status, progress, summary
//	  jobs/<id>/source/<f>    the uploaded recording
//	  jobs/<id>/out/          transcripts written by the Python pipeline
//	  jobs/<id>/media/        playback.m4a and peaks.json for the waveform
//	  queue/<seq>-<id>        one empty file per queued job, oldest first
//	  glossaries/<name>.txt   vocabulary lists
//	  .version                bumped on every change
package store

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Job statuses.
const (
	StatusQueued    = "queued"
	StatusRunning   = "running"
	StatusDone      = "done"
	StatusFailed    = "failed"
	StatusCancelled = "cancelled"
)

var ErrNotFound = errors.New("not found")

// Settings are the choices made when the job was created. Pointers are
// "not set": the Python pipeline then uses its own tested default.
type Settings struct {
	Model            string   `json:"model"`
	Language         string   `json:"language"`
	Diarize          bool     `json:"diarize"`
	NumSpeakers      *int     `json:"num_speakers,omitempty"`
	Glossary         string   `json:"glossary,omitempty"`
	VocabBoost       *float64 `json:"vocab_boost,omitempty"`
	VADThreshold     *float64 `json:"vad_threshold,omitempty"`
	MaxChunk         *float64 `json:"max_chunk_s,omitempty"`
	SkipCheck        *float64 `json:"skip_check_threshold,omitempty"`
	DiarizeThreshold *float64 `json:"diarize_threshold,omitempty"`
	Formats          []string `json:"formats"`
}

// Progress is where a running job is.
type Progress struct {
	Stage    string  `json:"stage"`
	Fraction float64 `json:"fraction"`
	Detail   string  `json:"detail"`
}

// Speaker is one diarized voice and how long it talked.
type Speaker struct {
	Label   string  `json:"label"`
	Seconds float64 `json:"seconds"`
}

// Summary is what the pipeline reported about a finished transcript.
type Summary struct {
	Status         string         `json:"status"`
	Duration       float64        `json:"duration"`
	Model          string         `json:"model"`
	Words          int            `json:"words"`
	Segments       int            `json:"segments"`
	Speakers       []Speaker      `json:"speakers"`
	Warnings       []string       `json:"warnings"`
	Skipped        int            `json:"skipped"`
	SkippedSeconds float64        `json:"skipped_seconds"`
	EmptyChunks    int            `json:"empty_chunks"`
	Timings        map[string]any `json:"timings"`
	MeanConfidence *float64       `json:"mean_confidence"`
	Preview        string         `json:"preview"`
}

// Job is one recording and everything known about its transcription.
type Job struct {
	ID       string   `json:"id"`
	Title    string   `json:"title"`
	FileName string   `json:"file_name"`
	Stem     string   `json:"stem"`
	Size     int64    `json:"size"`
	Settings Settings `json:"settings"`
	Status   string   `json:"status"`
	Progress Progress `json:"progress"`
	Error    string   `json:"error,omitempty"`
	Log      []string `json:"log,omitempty"`
	Summary  *Summary `json:"summary,omitempty"`
	Outputs  []string `json:"outputs,omitempty"`
	HasAudio bool     `json:"has_audio"`
	// ReviewGlossary is where review adds terms, if not Settings.Glossary.
	ReviewGlossary string     `json:"review_glossary,omitempty"`
	HasPeaks       bool       `json:"has_peaks"`
	Attempts       int        `json:"attempts"`
	CreatedAt      time.Time  `json:"created_at"`
	UpdatedAt      time.Time  `json:"updated_at"`
	StartedAt      *time.Time `json:"started_at,omitempty"`
	FinishedAt     *time.Time `json:"finished_at,omitempty"`
}

// MaxLogLines keeps job.json small: the newest pipeline log lines only.
const MaxLogLines = 60

// Store is a data folder.
type Store struct {
	Root string
}

var (
	defaultOnce sync.Once
	defaultSt   *Store
	defaultErr  error
)

// Default opens the data folder named by WHISPERPLUS_DATA, or ./.data.
func Default() (*Store, error) {
	defaultOnce.Do(func() {
		root := os.Getenv("WHISPERPLUS_DATA")
		if root == "" {
			wd, err := os.Getwd()
			if err != nil {
				defaultErr = err
				return
			}
			root = filepath.Join(wd, ".data")
		}
		defaultSt, defaultErr = Open(root)
	})
	return defaultSt, defaultErr
}

// Open creates the folder layout if needed.
func Open(root string) (*Store, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	for _, d := range []string{"jobs", "queue", "glossaries"} {
		if err := os.MkdirAll(filepath.Join(abs, d), 0o755); err != nil {
			return nil, fmt.Errorf("cannot create data folder: %w", err)
		}
	}
	return &Store{Root: abs}, nil
}

// ---------------------------------------------------------------- paths

var idPattern = regexp.MustCompile(`^j[0-9a-z]{8,40}$`)

// ValidID reports whether id could name a job (never a path).
func ValidID(id string) bool { return idPattern.MatchString(id) }

func (s *Store) JobDir(id string) string    { return filepath.Join(s.Root, "jobs", id) }
func (s *Store) SourceDir(id string) string { return filepath.Join(s.JobDir(id), "source") }
func (s *Store) OutDir(id string) string    { return filepath.Join(s.JobDir(id), "out") }
func (s *Store) MediaDir(id string) string  { return filepath.Join(s.JobDir(id), "media") }
func (s *Store) jobFile(id string) string   { return filepath.Join(s.JobDir(id), "job.json") }
func (s *Store) CancelFile(id string) string {
	return filepath.Join(s.JobDir(id), "cancel")
}
func (s *Store) GlossaryDir() string { return filepath.Join(s.Root, "glossaries") }
func (s *Store) versionFile() string { return filepath.Join(s.Root, ".version") }
func (s *Store) queueDir() string    { return filepath.Join(s.Root, "queue") }

// SourcePath is the uploaded recording.
func (s *Store) SourcePath(j *Job) string { return filepath.Join(s.SourceDir(j.ID), j.FileName) }

// TranscriptPath is the pipeline's JSON transcript.
func (s *Store) TranscriptPath(j *Job) string {
	return filepath.Join(s.OutDir(j.ID), j.Stem+".json")
}

// NewID is time-ordered (newest sorts last) and unguessable.
func NewID() string {
	b := make([]byte, 5)
	_, _ = rand.Read(b)
	return "j" + strconv.FormatInt(time.Now().UnixMicro(), 36) + hex.EncodeToString(b)
}

// ---------------------------------------------------------------- jobs

// Create writes a new job. The caller has already put the source file in place.
func (s *Store) Create(j *Job) error {
	if !ValidID(j.ID) {
		return fmt.Errorf("invalid job id %q", j.ID)
	}
	now := time.Now().UTC()
	j.CreatedAt, j.UpdatedAt = now, now
	if err := os.MkdirAll(s.JobDir(j.ID), 0o755); err != nil {
		return err
	}
	if err := s.write(j); err != nil {
		return err
	}
	s.Touch()
	return nil
}

func (s *Store) write(j *Job) error {
	data, err := json.MarshalIndent(j, "", "  ")
	if err != nil {
		return err
	}
	return AtomicWrite(s.jobFile(j.ID), data)
}

// Get reads one job.
func (s *Store) Get(id string) (*Job, error) {
	if !ValidID(id) {
		return nil, ErrNotFound
	}
	data, err := os.ReadFile(s.jobFile(id))
	if errors.Is(err, os.ErrNotExist) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	var j Job
	if err := json.Unmarshal(data, &j); err != nil {
		return nil, fmt.Errorf("job %s is unreadable: %w", id, err)
	}
	return &j, nil
}

// Update changes a job under its lock: read, change, write, notify.
// fn may return an error to abort without writing.
func (s *Store) Update(id string, fn func(j *Job) error) (*Job, error) {
	if !ValidID(id) {
		return nil, ErrNotFound
	}
	if _, err := os.Stat(s.JobDir(id)); err != nil {
		return nil, ErrNotFound
	}
	unlock, err := LockFile(filepath.Join(s.JobDir(id), ".lock"))
	if err != nil {
		return nil, err
	}
	defer unlock()
	j, err := s.Get(id)
	if err != nil {
		return nil, err
	}
	if err := fn(j); err != nil {
		return nil, err
	}
	j.UpdatedAt = time.Now().UTC()
	if err := s.write(j); err != nil {
		return nil, err
	}
	s.Touch()
	return j, nil
}

// List returns every readable job, newest first.
func (s *Store) List() ([]*Job, error) {
	entries, err := os.ReadDir(filepath.Join(s.Root, "jobs"))
	if err != nil {
		return nil, err
	}
	out := make([]*Job, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() || !ValidID(e.Name()) {
			continue
		}
		j, err := s.Get(e.Name())
		if err != nil {
			continue // half-created or being deleted
		}
		out = append(out, j)
	}
	sort.Slice(out, func(a, b int) bool { return out[a].CreatedAt.After(out[b].CreatedAt) })
	return out, nil
}

// Delete removes a job and everything it produced.
func (s *Store) Delete(id string) error {
	if !ValidID(id) {
		return ErrNotFound
	}
	if _, err := os.Stat(s.JobDir(id)); err != nil {
		return ErrNotFound
	}
	s.Dequeue(id)
	// Rename first so a half-deleted folder is never listed.
	trash := filepath.Join(s.Root, "jobs", ".trash-"+id+"-"+strconv.FormatInt(time.Now().UnixNano(), 36))
	if err := os.Rename(s.JobDir(id), trash); err != nil {
		return err
	}
	s.Touch()
	return os.RemoveAll(trash)
}

// Stat is a cheap fingerprint of job.json for change detection.
func (s *Store) Stat(id string) (string, bool) {
	fi, err := os.Stat(s.jobFile(id))
	if err != nil {
		return "", false
	}
	return strconv.FormatInt(fi.ModTime().UnixNano(), 36) + ":" + strconv.FormatInt(fi.Size(), 36), true
}

// IDs lists job folder names without reading them.
func (s *Store) IDs() []string {
	entries, err := os.ReadDir(filepath.Join(s.Root, "jobs"))
	if err != nil {
		return nil
	}
	ids := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.IsDir() && ValidID(e.Name()) {
			ids = append(ids, e.Name())
		}
	}
	return ids
}

// ---------------------------------------------------------------- queue

// Enqueue adds a job to the end of the queue.
func (s *Store) Enqueue(id string) error {
	s.Dequeue(id)
	name := fmt.Sprintf("%020d-%s", time.Now().UnixNano(), id)
	f, err := os.OpenFile(filepath.Join(s.queueDir(), name), os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	f.Close()
	s.Touch()
	return nil
}

// Dequeue removes a job from the queue, if it is there.
func (s *Store) Dequeue(id string) bool {
	entries, _ := os.ReadDir(s.queueDir())
	removed := false
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), "-"+id) {
			if os.Remove(filepath.Join(s.queueDir(), e.Name())) == nil {
				removed = true
			}
		}
	}
	return removed
}

// Queued lists queued job ids, oldest first.
func (s *Store) Queued() []string {
	entries, _ := os.ReadDir(s.queueDir())
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() && strings.Contains(e.Name(), "-") {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	ids := make([]string, 0, len(names))
	for _, n := range names {
		ids = append(ids, n[strings.LastIndex(n, "-")+1:])
	}
	return ids
}

// QueuePosition is 1 for the next job to run, 0 when not queued.
func (s *Store) QueuePosition(id string) int {
	for i, q := range s.Queued() {
		if q == id {
			return i + 1
		}
	}
	return 0
}

// ---------------------------------------------------------------- versions

// Touch bumps the version file so event streams in every process wake up.
func (s *Store) Touch() {
	v := strconv.FormatInt(time.Now().UnixNano(), 10)
	_ = AtomicWrite(s.versionFile(), []byte(v))
}

// Version is the current change stamp ("" before the first change).
func (s *Store) Version() string {
	b, _ := os.ReadFile(s.versionFile())
	return string(b)
}

// ---------------------------------------------------------------- files

// AtomicWrite replaces path with data so readers never see half a file.
func AtomicWrite(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, "."+filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	if _, err := f.Write(data); err != nil {
		f.Close()
		os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := os.Chmod(tmp, 0o644); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

var unsafeName = regexp.MustCompile(`[^\p{L}\p{N}._ -]+`)

// SafeFileName keeps letters, digits, dot, dash, underscore and space, so an
// uploaded name can never climb out of its folder or hide a control character.
func SafeFileName(name string) string {
	name = filepath.Base(strings.ReplaceAll(name, "\\", "/"))
	name = unsafeName.ReplaceAllString(name, "_")
	name = strings.Trim(name, ". ")
	if len(name) > 120 {
		ext := filepath.Ext(name)
		if len(ext) > 12 {
			ext = ""
		}
		name = strings.TrimSpace(name[:120-len(ext)]) + ext
	}
	if name == "" || name == "." || name == ".." {
		name = "recording"
	}
	return name
}

// Stem is a file name without its extension, safe for output names.
func Stem(fileName string) string {
	stem := strings.TrimSuffix(fileName, filepath.Ext(fileName))
	stem = strings.ReplaceAll(stem, " ", "_")
	if stem == "" {
		stem = "recording"
	}
	return stem
}
