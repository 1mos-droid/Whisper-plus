package store

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestSafeFileName(t *testing.T) {
	cases := map[string]string{
		"../../etc/passwd":         "passwd",
		`C:\Users\me\talk.mp3`:     "talk.mp3",
		"lecture\x00.mp3":          "lecture_.mp3",
		"..":                       "recording",
		"":                         "recording",
		"Akwaaba – sermon (1).m4a": "Akwaaba _ sermon _1_.m4a",
		"   .hidden.wav ":          "hidden.wav",
		"ünïcødé ✓.ogg":            "ünïcødé _.ogg",
	}
	for in, want := range cases {
		if got := SafeFileName(in); got != want {
			t.Errorf("SafeFileName(%q) = %q, want %q", in, got, want)
		}
	}
	long := SafeFileName(strings.Repeat("a", 300) + ".mp3")
	if len(long) > 120 || !strings.HasSuffix(long, ".mp3") {
		t.Errorf("long name not shortened keeping the extension: %q", long)
	}
}

func TestQueueOrderAndPositions(t *testing.T) {
	st, _ := Open(t.TempDir())
	ids := []string{NewID(), NewID(), NewID()}
	for _, id := range ids {
		if err := st.Enqueue(id); err != nil {
			t.Fatal(err)
		}
	}
	if got := st.Queued(); strings.Join(got, ",") != strings.Join(ids, ",") {
		t.Fatalf("queue order %v, want %v", got, ids)
	}
	if st.QueuePosition(ids[2]) != 3 {
		t.Fatal("position wrong")
	}
	st.Dequeue(ids[0])
	if st.QueuePosition(ids[2]) != 2 || st.QueuePosition(ids[0]) != 0 {
		t.Fatal("dequeue did not move the queue up")
	}
	st.Enqueue(ids[1]) // re-enqueue moves it to the back, once
	if got := st.Queued(); len(got) != 2 || got[1] != ids[1] {
		t.Fatalf("re-enqueue: %v", got)
	}
}

func TestConcurrentUpdatesAreNotLost(t *testing.T) {
	st, _ := Open(t.TempDir())
	j := &Job{ID: NewID(), Title: "t", Status: StatusQueued}
	if err := st.Create(j); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			st.Update(j.ID, func(j *Job) error { j.Attempts++; return nil })
		}()
	}
	wg.Wait()
	got, _ := st.Get(j.ID)
	if got.Attempts != 50 {
		t.Fatalf("lost updates: %d of 50", got.Attempts)
	}
	entries, _ := os.ReadDir(st.JobDir(j.ID))
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Fatalf("temp file left behind: %s", e.Name())
		}
	}
}

func TestListSkipsHalfCreatedAndDeletes(t *testing.T) {
	st, _ := Open(t.TempDir())
	a := &Job{ID: NewID(), Title: "a"}
	st.Create(a)
	os.MkdirAll(filepath.Join(st.Root, "jobs", NewID(), "source"), 0o755) // upload in progress
	jobs, err := st.List()
	if err != nil || len(jobs) != 1 {
		t.Fatalf("list: %v %d", err, len(jobs))
	}
	v1 := st.Version()
	if err := st.Delete(a.ID); err != nil {
		t.Fatal(err)
	}
	if st.Version() == v1 {
		t.Fatal("delete did not bump the version")
	}
	if _, err := st.Get(a.ID); err != ErrNotFound {
		t.Fatal("deleted job still readable")
	}
	if err := st.Delete(a.ID); err != ErrNotFound {
		t.Fatal("deleting twice should be not found")
	}
}
