package api

import (
	"net/http"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/1mos-droid/whisper-plus/web/internal/review"
	"github.com/1mos-droid/whisper-plus/web/internal/store"
)

// Search answers "where was this said?" across every finished transcript.
//
// GET /api/search?q=entropy+second+law
//
// A sentence matches when it contains every word of the query (so word
// order and the words in between don't matter). Your corrections are
// searched too: fixing "Phebe" to "Phoebe" makes "Phoebe" findable, even
// though the model's sentence still says "Phebe".
//
// There is no index to keep in step: transcripts are read from disk (and
// cached by loadTranscript), which keeps every Go route process in
// agreement, and a semester of lectures is still only a few megabytes.

// SearchHit is one place a query was found.
type SearchHit struct {
	JobID   string  `json:"job_id"`
	Title   string  `json:"title"`
	Start   float64 `json:"start"`
	Speaker string  `json:"speaker,omitempty"` // display name if one was given
	Text    string  `json:"text"`
	// Marks are [start, end) offsets into Text, counted in characters
	// (not bytes), so the browser can highlight "Schrödinger" correctly.
	Marks [][2]int `json:"marks"`
	// Fix is set when the hit is a correction you typed; Original is what
	// the model had written there.
	Fix      bool   `json:"fix,omitempty"`
	Original string `json:"original,omitempty"`
}

// SearchResult is the whole answer.
type SearchResult struct {
	Query     string      `json:"query"`
	Hits      []SearchHit `json:"hits"`
	Searched  int         `json:"searched"`  // transcripts looked at
	Truncated bool        `json:"truncated"` // more hits than MaxSearchHits
}

// MaxSearchHits caps one answer; a query that common needs more words.
const MaxSearchHits = 200

// searchTerms splits a query into lower-case words. Punctuation is a
// separator, but apostrophes and hyphens stay inside words ("don't",
// "x-ray"), as they do in transcripts.
func searchTerms(q string) []string {
	return strings.FieldsFunc(strings.ToLower(q), func(r rune) bool {
		return !(unicode.IsLetter(r) || unicode.IsNumber(r) || r == '\'' || r == '’' || r == '-' || r == '.' || r == '%')
	})
}

// matchAll reports whether text contains every term, and where. Marks are
// merged and sorted so overlapping terms highlight once.
func matchAll(text string, terms []string) ([][2]int, bool) {
	lower := strings.ToLower(text)
	// Lower-casing can change a character's length in a few scripts; if it
	// did, the offsets wouldn't line up with text, so we match but don't mark.
	canMark := utf8.RuneCountInString(lower) == utf8.RuneCountInString(text)
	var marks [][2]int
	for _, t := range terms {
		found := false
		for from := 0; from <= len(lower); {
			i := strings.Index(lower[from:], t)
			if i < 0 {
				break
			}
			found = true
			b := from + i
			if canMark {
				a := utf8.RuneCountInString(lower[:b])
				marks = append(marks, [2]int{a, a + utf8.RuneCountInString(t)})
			}
			from = b + len(t)
		}
		if !found {
			return nil, false
		}
	}
	sort.Slice(marks, func(i, j int) bool { return marks[i][0] < marks[j][0] })
	merged := marks[:0]
	for _, m := range marks {
		if n := len(merged); n > 0 && m[0] <= merged[n-1][1] {
			merged[n-1][1] = max(merged[n-1][1], m[1])
			continue
		}
		merged = append(merged, m)
	}
	return merged, true
}

// correctionStart is when a correction's target begins, for jumping there.
func correctionStart(t *review.Transcript, c review.Correction) (float64, bool) {
	switch {
	case c.Target.Kind == "words" && c.Target.Start != nil && *c.Target.Start >= 0 && *c.Target.Start < len(t.Words):
		return t.Words[*c.Target.Start].Start, true
	case c.Target.Kind == "segment" && c.Target.Index != nil && *c.Target.Index >= 0 && *c.Target.Index < len(t.Segments):
		return t.Segments[*c.Target.Index].Start, true
	case c.Target.Kind == "gap" && c.Target.Index != nil && *c.Target.Index >= 0 && *c.Target.Index < len(t.Skipped):
		return t.Skipped[*c.Target.Index].Start, true
	}
	return 0, false
}

func Search(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		methodNotAllowed(w)
		return
	}
	st, ok := getStore(w)
	if !ok {
		return
	}
	q := strings.TrimSpace(r.URL.Query().Get("q"))
	if len([]rune(q)) > 200 {
		fail(w, http.StatusBadRequest, "that search is too long: use a few words")
		return
	}
	res, err := searchAll(st, q)
	if err != nil {
		failErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func searchAll(st *store.Store, q string) (*SearchResult, error) {
	res := &SearchResult{Query: q, Hits: []SearchHit{}}
	terms := searchTerms(q)
	if len(terms) == 0 {
		return res, nil
	}
	jobs, err := st.List()
	if err != nil {
		return nil, err
	}
	// newest recordings first, then in time order within each
	sort.SliceStable(jobs, func(a, b int) bool { return jobs[a].CreatedAt.After(jobs[b].CreatedAt) })
	for _, j := range jobs {
		if j.Status != store.StatusDone {
			continue
		}
		t, err := loadTranscript(st.TranscriptPath(j))
		if err != nil {
			continue // a transcript that can't be read just isn't searched
		}
		res.Searched++
		s := &review.Session{TranscriptPath: st.TranscriptPath(j), T: t,
			LogPath: filepath.Join(st.OutDir(j.ID), j.Stem+".review.json")}
		names := map[string]string{}
		var fixes []review.Correction
		if l, err := s.ReadLog(); err == nil {
			names, fixes = l.SpeakerNames, l.Corrections
		}
		who := func(label *string) string {
			if label == nil {
				return ""
			}
			if n := names[*label]; n != "" {
				return n
			}
			return *label
		}

		var hits []SearchHit
		for _, seg := range t.Segments {
			if marks, ok := matchAll(seg.Text, terms); ok {
				hits = append(hits, SearchHit{JobID: j.ID, Title: j.Title, Start: seg.Start,
					Speaker: who(seg.Speaker), Text: seg.Text, Marks: marks})
			}
		}
		for _, c := range fixes {
			if c.Edited == "" || c.Edited == c.Original {
				continue
			}
			start, ok := correctionStart(t, c)
			if !ok {
				continue
			}
			if marks, ok := matchAll(c.Edited, terms); ok {
				hits = append(hits, SearchHit{JobID: j.ID, Title: j.Title, Start: start,
					Text: c.Edited, Marks: marks, Fix: true, Original: c.Original})
			}
		}
		sort.SliceStable(hits, func(a, b int) bool { return hits[a].Start < hits[b].Start })
		for _, h := range hits {
			if len(res.Hits) == MaxSearchHits {
				res.Truncated = true
				return res, nil
			}
			res.Hits = append(res.Hits, h)
		}
	}
	return res, nil
}
