// Package engine runs the Python pipeline for queued jobs.
//
// The Python side is `python -m whisperplus.worker`: a long-running process
// that reads one JSON request per line on stdin and answers with JSON events
// on stdout. It keeps models loaded between jobs. Go owns everything around
// it: which job runs next, progress, cancellation (by ending the process),
// and recovering when it crashes.
package engine

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Event is one line from the worker.
type Event struct {
	ID       string          `json:"id"`
	Event    string          `json:"event"`
	Stage    string          `json:"stage,omitempty"`
	Fraction float64         `json:"fraction,omitempty"`
	Detail   string          `json:"detail,omitempty"`
	Message  string          `json:"message,omitempty"`
	Kind     string          `json:"kind,omitempty"`
	Data     json.RawMessage `json:"data,omitempty"`
	PID      int             `json:"pid,omitempty"`
}

// Process is a running worker.
type Process struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	events chan Event
	done   chan struct{}
	PID    int

	mu     sync.Mutex
	stderr []byte // last stderrKeep bytes, for error messages
	err    error
}

const stderrKeep = 16 << 10

// PythonCommand is the interpreter and environment for the worker.
// WHISPERPLUS_PYTHON picks the interpreter (default python3). If the
// whisperplus package sits in this folder or a parent (the repository
// layout), it is put on PYTHONPATH, so an uninstalled checkout works too.
func PythonCommand(args ...string) (string, []string, []string) {
	return PythonModule("whisperplus.worker", args...)
}

// PythonModule is PythonCommand for any module of the package (for example
// whisperplus.live, the live meeting transcriber).
func PythonModule(module string, args ...string) (string, []string, []string) {
	py := os.Getenv("WHISPERPLUS_PYTHON")
	if py == "" {
		py = "python3"
		if _, err := exec.LookPath(py); err != nil {
			py = "python"
		}
	}
	env := os.Environ()
	root := os.Getenv("WHISPERPLUS_ROOT")
	if root == "" {
		root = findPackageRoot()
	}
	if root != "" {
		pp := root
		if old := os.Getenv("PYTHONPATH"); old != "" {
			pp += string(os.PathListSeparator) + old
		}
		env = append(env, "PYTHONPATH="+pp)
	}
	env = append(env, "PYTHONUNBUFFERED=1", "PYTHONIOENCODING=utf-8")
	return py, append([]string{"-m", module}, args...), env
}

func findPackageRoot() string {
	wd, err := os.Getwd()
	if err != nil {
		return ""
	}
	for d, i := wd, 0; i < 4; d, i = filepath.Dir(d), i+1 {
		if _, err := os.Stat(filepath.Join(d, "whisperplus", "worker.py")); err == nil {
			return d
		}
	}
	return ""
}

// CommandHook, when set, replaces PythonCommand (tests run a fake worker).
var CommandHook func() (string, []string, []string)

// StartWorker launches the worker and waits until it says it is ready.
func StartWorker(ctx context.Context, logTo io.Writer) (*Process, error) {
	py, args, env := PythonCommand()
	if CommandHook != nil {
		py, args, env = CommandHook()
	}
	return Start(ctx, logTo, py, args, env)
}

// Start launches any JSON-lines Python process (py args, with env) and waits
// until it prints {"event": "ready"}.
func Start(ctx context.Context, logTo io.Writer, py string, args, env []string) (*Process, error) {
	cmd := exec.Command(py, args...)
	cmd.Env = env
	setProcAttrs(cmd)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("could not start the Python engine (%s): %w. "+
			"Install it with `pip install -e .` from the repository, or set WHISPERPLUS_PYTHON", py, err)
	}
	p := &Process{cmd: cmd, stdin: stdin, events: make(chan Event, 256), done: make(chan struct{}), PID: cmd.Process.Pid}

	var readers sync.WaitGroup
	readers.Add(2)
	go func() {
		defer readers.Done()
		sc := bufio.NewScanner(stdout)
		sc.Buffer(make([]byte, 64<<10), 64<<20)
		for sc.Scan() {
			var ev Event
			if err := json.Unmarshal(sc.Bytes(), &ev); err != nil {
				p.keepStderr([]byte("unreadable worker line: " + sc.Text() + "\n"))
				continue
			}
			p.events <- ev
		}
	}()
	go func() {
		defer readers.Done()
		buf := make([]byte, 4096)
		for {
			n, err := stderr.Read(buf)
			if n > 0 {
				p.keepStderr(buf[:n])
				if logTo != nil {
					_, _ = logTo.Write(buf[:n])
				}
			}
			if err != nil {
				return
			}
		}
	}()
	go func() {
		readers.Wait()
		err := cmd.Wait()
		p.mu.Lock()
		p.err = err
		p.mu.Unlock()
		close(p.events)
		close(p.done)
	}()

	timer := time.NewTimer(3 * time.Minute) // first import of torch can be slow
	defer timer.Stop()
	for {
		select {
		case ev, ok := <-p.events:
			if !ok {
				return nil, fmt.Errorf("the Python engine exited while starting: %s", p.StderrTail(1200))
			}
			if ev.Event == "ready" {
				return p, nil
			}
		case <-timer.C:
			p.Kill()
			return nil, errors.New("the Python engine took too long to start")
		case <-ctx.Done():
			p.Kill()
			return nil, ctx.Err()
		}
	}
}

func (p *Process) keepStderr(b []byte) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.stderr = append(p.stderr, b...)
	if len(p.stderr) > stderrKeep {
		p.stderr = p.stderr[len(p.stderr)-stderrKeep:]
	}
}

// StderrTail is the end of what the worker wrote to stderr, without the
// noise of Python warnings, for showing in an error message.
func (p *Process) StderrTail(n int) string {
	p.mu.Lock()
	s := string(p.stderr)
	p.mu.Unlock()
	var keep []string
	for _, line := range strings.Split(s, "\n") {
		t := strings.TrimSpace(line)
		if t == "" || strings.Contains(t, "Warning:") || strings.HasPrefix(t, "warnings.warn") {
			continue
		}
		keep = append(keep, t)
	}
	s = strings.Join(keep, "\n")
	if len(s) > n {
		s = "…" + s[len(s)-n:]
	}
	return s
}

// Send writes one request.
func (p *Process) Send(req any) error {
	b, err := json.Marshal(req)
	if err != nil {
		return err
	}
	_, err = p.stdin.Write(append(b, '\n'))
	return err
}

// Events delivers worker events; it is closed when the process exits.
func (p *Process) Events() <-chan Event { return p.events }

// Done is closed when the process has exited.
func (p *Process) Done() <-chan struct{} { return p.done }

// Alive reports whether the process is still running.
func (p *Process) Alive() bool {
	select {
	case <-p.done:
		return false
	default:
		return true
	}
}

// Kill ends the worker and everything it started (ffmpeg included).
func (p *Process) Kill() {
	if p == nil || p.cmd.Process == nil {
		return
	}
	killTree(p.cmd)
	select {
	case <-p.done:
	case <-time.After(5 * time.Second):
	}
}

// Close asks the worker to exit after its current request.
func (p *Process) Close() {
	_ = p.stdin.Close()
	select {
	case <-p.done:
	case <-time.After(10 * time.Second):
		p.Kill()
	}
}

// OneShot starts a fresh worker for a single request (export, doctor):
// these must not wait behind a long transcription in the main worker.
func OneShot(ctx context.Context, req map[string]any) (json.RawMessage, error) {
	p, err := StartWorker(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer p.Close()
	req["id"] = "oneshot"
	if err := p.Send(req); err != nil {
		p.Kill()
		return nil, err
	}
	for {
		select {
		case ev, ok := <-p.Events():
			if !ok {
				return nil, fmt.Errorf("the Python engine stopped: %s", p.StderrTail(600))
			}
			switch ev.Event {
			case "result":
				return ev.Data, nil
			case "error":
				return nil, errors.New(ev.Message)
			}
		case <-ctx.Done():
			p.Kill()
			return nil, ctx.Err()
		}
	}
}
