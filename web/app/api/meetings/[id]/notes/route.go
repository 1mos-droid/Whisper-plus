// Code is in internal/api; this file only routes /api/meetings/[id]/notes to it.
package route

import (
	"net/http"

	"github.com/1mos-droid/whisper-plus/web/internal/api"
)

func POST(w http.ResponseWriter, r *http.Request) { api.MeetingNotes(w, r) }

func DELETE(w http.ResponseWriter, r *http.Request) { api.MeetingNotes(w, r) }
