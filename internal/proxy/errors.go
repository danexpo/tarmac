package proxy

import (
	"encoding/json"
	"net/http"
	"strconv"

	"github.com/danexpo/tarmac/internal/types"
)

// WriteError emits a protocol-native JSON error response for OpenAI or Anthropic clients.
func WriteError(w http.ResponseWriter, proto types.ProtocolKind, status int, errType, msg string, retryAfterS int) {
	if retryAfterS > 0 {
		w.Header().Set("Retry-After", strconv.Itoa(retryAfterS))
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)

	var payload any
	if proto == types.ProtocolAnthropicMessages || proto == types.ProtocolAnthropicCountTokens {
		payload = map[string]any{
			"type": "error",
			"error": map[string]any{
				"type":    errType,
				"message": msg,
			},
		}
	} else {
		payload = map[string]any{
			"error": map[string]any{
				"message": msg,
				"type":    errType,
				"code":    status,
			},
		}
	}
	_ = json.NewEncoder(w).Encode(payload)
}
