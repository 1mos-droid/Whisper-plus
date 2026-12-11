package api

import (
	"errors"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/1mos-droid/whisper-plus/web/internal/engine"
	"github.com/1mos-droid/whisper-plus/web/internal/review"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// Glossary is a named vocabulary list.
type Glossary struct {
	Name    string    `json:"name"`
	Terms   []string  `json:"terms"`
	Updated time.Time `json:"updated"`
}

const maxTerms = 2000

func readGlossary(st *store.Store, name string) (*Glossary, error) {
	p, err := engine.GlossaryPath(st, name)
	if err != nil {
		return nil, store.ErrNotFound
	}
	fi, err := os.Stat(p)
	if err != nil {
		return nil, store.ErrNotFound
	}
	terms, err := review.LoadTerms(p)
	if err != nil {
		return nil, err
	}
	if terms == nil {
		terms = []string{}
	}
	return &Glossary{Name: name, Terms: terms, Updated: fi.ModTime().UTC()}, nil
}

// cleanTerms trims, drops blanks and comments, and removes duplicates
// (ignoring case, keeping the first spelling).
func cleanTerms(in []string) ([]string, error) {
	seen := map[string]bool{}
	out := []string{}
	for _, t := range in {
		t = strings.Join(strings.Fields(t), " ")
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if len(t) > 100 {
			return nil, errors.New("a term can be at most 100 characters")
		}
		k := strings.ToLower(t)
		if !seen[k] {
			seen[k] = true
			out = append(out, t)
		}
	}
	if len(out) > maxTerms {
		return nil, errors.New("a glossary can hold at most 2000 terms")
	}
	return out, nil
}

func writeGlossary(st *store.Store, name string, terms []string) error {
	p, err := engine.GlossaryPath(st, name)
	if err != nil {
		return err
	}
	unlock, err := store.LockFile(p + ".lock")
	if err != nil {
		return err
	}
	defer unlock()
	body := "# whisper-plus glossary: one name or term per line\n" + strings.Join(terms, "\n")
	if len(terms) > 0 {
		body += "\n"
	}
	return store.AtomicWrite(p, []byte(body))
}

// Glossaries handles /api/glossaries: GET lists, POST {name, terms} creates.
func Glossaries(w http.ResponseWriter, r *http.Request) {
	st, ok := getStore(w)
	if !ok {
		return
	}
	switch r.Method {
	case http.MethodGet, http.MethodHead:
		entries, _ := os.ReadDir(st.GlossaryDir())
		out := []Glossary{}
		for _, e := range entries {
			n := e.Name()
			if e.IsDir() || !strings.HasSuffix(n, ".txt") || strings.HasPrefix(n, ".") {
				continue
			}
			if g, err := readGlossary(st, strings.TrimSuffix(n, ".txt")); err == nil {
				out = append(out, *g)
			}
		}
		sort.Slice(out, func(a, b int) bool { return strings.ToLower(out[a].Name) < strings.ToLower(out[b].Name) })
		writeJSON(w, http.StatusOK, map[string]any{"glossaries": out})
	case http.MethodPost:
		var body struct {
			Name  string   `json:"name"`
			Terms []string `json:"terms"`
		}
		if !readJSON(w, r, &body) {
			return
		}
		body.Name = strings.TrimSpace(body.Name)
		if !engine.ValidGlossaryName(body.Name) {
			fail(w, http.StatusBadRequest, "name a glossary with letters, numbers, spaces, - or _ (60 at most)")
			return
		}
		if _, err := readGlossary(st, body.Name); err == nil {
			fail(w, http.StatusConflict, "a glossary with that name already exists")
			return
		}
		terms, err := cleanTerms(body.Terms)
		if err != nil {
			fail(w, http.StatusBadRequest, err.Error())
			return
		}
		if err := writeGlossary(st, body.Name, terms); err != nil {
			failErr(w, err)
			return
		}
		g, _ := readGlossary(st, body.Name)
		st.Touch()
		writeJSON(w, http.StatusCreated, g)
	default:
		methodNotAllowed(w)
	}
}

// GlossaryItem handles /api/glossaries/{name}: GET, PUT {terms}, DELETE.
func GlossaryItem(w http.ResponseWriter, r *http.Request) {
	st, ok := getStore(w)
	if !ok {
		return
	}
	name := r.PathValue("name")
	g, err := readGlossary(st, name)
	if err != nil {
		failErr(w, err)
		return
	}
	switch r.Method {
	case http.MethodGet, http.MethodHead:
		writeJSON(w, http.StatusOK, g)
	case http.MethodPut:
		var body struct {
			Terms []string `json:"terms"`
		}
		if !readJSON(w, r, &body) {
			return
		}
		terms, err := cleanTerms(body.Terms)
		if err != nil {
			fail(w, http.StatusBadRequest, err.Error())
			return
		}
		if err := writeGlossary(st, name, terms); err != nil {
			failErr(w, err)
			return
		}
		g, _ = readGlossary(st, name)
		st.Touch()
		writeJSON(w, http.StatusOK, g)
	case http.MethodDelete:
		p, _ := engine.GlossaryPath(st, name)
		if err := os.Remove(p); err != nil {
			failErr(w, err)
			return
		}
		os.Remove(p + ".lock")
		st.Touch()
		writeJSON(w, http.StatusOK, map[string]string{"deleted": name})
	default:
		methodNotAllowed(w)
	}
}
