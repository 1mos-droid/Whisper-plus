// Code is in internal/api; this file only routes /api/meetings/[id]/events to it.
package route

import (
	"net/http"

	"github.com/1mos-droid/whisper-plus/web/internal/api"
)

func GET(w http.ResponseWriter, r *http.Request) { api.MeetingEvents(w, r) }
