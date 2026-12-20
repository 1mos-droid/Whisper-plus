// Code is in internal/api; this file only routes /api/settings/notes to it.
package route

import (
	"net/http"

	"github.com/1mos-droid/whisper-plus/web/internal/api"
)

func GET(w http.ResponseWriter, r *http.Request) { api.NoteSettings(w, r) }

func PUT(w http.ResponseWriter, r *http.Request) { api.NoteSettings(w, r) }
