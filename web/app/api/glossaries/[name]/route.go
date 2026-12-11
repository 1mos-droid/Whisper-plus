// Code is in internal/api; this file only routes /api/glossaries/[name] to it.
package route

import (
	"net/http"

	"github.com/1mos-droid/whisper-plus/web/internal/api"
)

func GET(w http.ResponseWriter, r *http.Request) { api.GlossaryItem(w, r) }

func PUT(w http.ResponseWriter, r *http.Request) { api.GlossaryItem(w, r) }

func DELETE(w http.ResponseWriter, r *http.Request) { api.GlossaryItem(w, r) }
