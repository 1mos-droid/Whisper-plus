// Code is in internal/api; this file only routes /api/jobs/[id]/review/correct to it.
package route

import (
	"net/http"

	"github.com/1mos-droid/whisper-plus/web/internal/api"
)

func POST(w http.ResponseWriter, r *http.Request) { api.ReviewCorrect(w, r) }
