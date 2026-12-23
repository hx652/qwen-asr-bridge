// Package whisrs implements the HTTP and WebSocket endpoints consumed by
// whisrs v0.3.0 ([openai-compatible-realtime] and [asr-sidecar]), including
// optional Bearer token authentication and health checks.
package whisrs

import (
	"log/slog"
	"net/http"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
	"qwen-asr-bridge/internal/dictation"
)

// Handler serves all client-facing HTTP and WebSocket routes for whisrs:
//   - GET  /healthz                  : lightweight readiness check (no auth, no upstream call)
//   - GET  /v1/realtime              : streaming WS (default lemonade + configured emit mode;
//                                      supports ?profile=lemonade|llamacpp&emit=final|sentence)
//   - GET  /v1/realtime/lemonade     : streaming WS explicitly bound to lemonade + final
//   - GET  /v1/realtime/llamacpp     : streaming WS explicitly bound to llamacpp + sentence (or ?emit=)
//   - POST /v1/transcriptions        : synchronous multipart batch ASR (also /transcribe)
//
// Authentication:
//   - If cfg.Server.APIKey is non-empty, all ASR routes require "Authorization: Bearer <key>"
//     before WebSocket upgrade or full body read; mismatches receive HTTP 401.
//   - If cfg.Server.APIKey is empty, requests are accepted without authentication.
//
// Handler is safe for concurrent use by net/http.Server.
type Handler struct {
	_ struct{} // unexported state lives in implementation files
}

// NewHandler constructs a Handler wired with immutable config, dictation runner,
// and synchronous batch transcriber.
func NewHandler(cfg *config.Config, runner *dictation.Runner, batch asr.BatchTranscriber, logger *slog.Logger) *Handler {
	panic("not implemented: whisrs.NewHandler")
}

// ServeHTTP dispatches incoming HTTP/WS requests across the whisrs routes.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	panic("not implemented: Handler.ServeHTTP")
}
