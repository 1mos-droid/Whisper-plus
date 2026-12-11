// Code is in internal/api; this file only routes /api/events to it.
package route

import (
	"net/http"

	"github.com/1mos-droid/whisper-plus/web/internal/api"
)

func GET(w http.ResponseWriter, r *http.Request) { api.Events(w, r) }
