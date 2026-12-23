package whisrs

import (
	"crypto/subtle"
	"encoding/json"
	"log/slog"
	"net/http"
	"strings"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
	"qwen-asr-bridge/internal/dictation"
)

// NewHandler constructs a Handler wired with immutable config, dictation runner,
// and synchronous batch transcriber.
func NewHandler(cfg *config.Config, runner *dictation.Runner, batch asr.BatchTranscriber, logger *slog.Logger) *Handler {
	if logger == nil {
		logger = slog.Default()
	}
	var sem chan struct{}
	if cfg != nil && cfg.Streaming.MaxConcurrent > 0 {
		sem = make(chan struct{}, cfg.Streaming.MaxConcurrent)
	}
	return &Handler{
		cfg:    cfg,
		runner: runner,
		batch:  batch,
		logger: logger,
		sem:    sem,
	}
}

// ServeHTTP dispatches incoming HTTP/WS requests across the whisrs routes.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Path
	switch path {
	case "/healthz":
		if r.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
		return

	case "/v1/realtime":
		if r.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		if !h.authorize(w, r) {
			return
		}
		profile, emit, err := resolveDefaultRealtimeParams(r, h.cfg.Streaming.DefaultEmitMode)
		if err != nil {
			writeBatchError(w, http.StatusBadRequest, err.Error())
			return
		}
		h.handleRealtime(w, r, profile, emit)
		return

	case "/v1/realtime/lemonade":
		if r.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		if !h.authorize(w, r) {
			return
		}
		profile, emit, err := resolveLemonadeParams(r)
		if err != nil {
			writeBatchError(w, http.StatusBadRequest, err.Error())
			return
		}
		h.handleRealtime(w, r, profile, emit)
		return

	case "/v1/realtime/llamacpp":
		if r.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		if !h.authorize(w, r) {
			return
		}
		profile, emit, err := resolveLlamaCppParams(r)
		if err != nil {
			writeBatchError(w, http.StatusBadRequest, err.Error())
			return
		}
		h.handleRealtime(w, r, profile, emit)
		return
	}

	// Input check: strip trailing slash for batch endpoints.
	trimmed := strings.TrimSuffix(path, "/")
	if trimmed == "/v1/transcriptions" || trimmed == "/transcribe" {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		if !h.authorize(w, r) {
			return
		}
		h.handleBatch(w, r)
		return
	}

	writeJSON(w, http.StatusNotFound, map[string]string{"error": "not found"})
}

func (h *Handler) authorize(w http.ResponseWriter, r *http.Request) bool {
	expected := h.cfg.Server.APIKey
	if expected == "" {
		return true
	}
	token, ok := extractBearerToken(r.Header.Get("Authorization"))
	if !ok || subtle.ConstantTimeCompare([]byte(token), []byte(expected)) != 1 {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "unauthorized"})
		return false
	}
	return true
}

func extractBearerToken(header string) (string, bool) {
	if header == "" {
		return "", false
	}
	parts := strings.SplitN(header, " ", 2)
	if len(parts) != 2 || !strings.EqualFold(parts[0], "Bearer") {
		return "", false
	}
	token := strings.TrimSpace(parts[1])
	if token == "" {
		return "", false
	}
	return token, true
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
