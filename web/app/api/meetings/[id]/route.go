// Code is in internal/api; this file only routes /api/meetings/[id] to it.
package route

import (
	"net/http"

	"github.com/1mos-droid/whisper-plus/web/internal/api"
)

func GET(w http.ResponseWriter, r *http.Request) { api.Meeting(w, r) }

func PATCH(w http.ResponseWriter, r *http.Request) { api.Meeting(w, r) }

func DELETE(w http.ResponseWriter, r *http.Request) { api.Meeting(w, r) }
