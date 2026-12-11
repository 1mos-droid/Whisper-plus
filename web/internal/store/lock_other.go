//go:build !unix

package store

import "sync"

// Without flock (Windows) the app runs as one process (`next start`), so
// in-process locks are enough. `next dev` on Windows may run two runners.
var (
	mu    sync.Mutex
	locks = map[string]*sync.Mutex{}
)

func lockFor(path string) *sync.Mutex {
	mu.Lock()
	defer mu.Unlock()
	l, ok := locks[path]
	if !ok {
		l = &sync.Mutex{}
		locks[path] = l
	}
	return l
}

func LockFile(path string) (func(), error) {
	l := lockFor(path)
	l.Lock()
	return l.Unlock, nil
}

func TryLockFile(path string) (func(), bool, error) {
	l := lockFor(path)
	if !l.TryLock() {
		return nil, false, nil
	}
	return l.Unlock, true, nil
}
