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
//   - GET  /healthz                  : 200 OK {"status":"ok"} (no auth, no upstream call)
//   - GET  /v1/realtime              : streaming WS (default lemonade + configured emit mode;
//                                      supports ?profile=lemonade|llamacpp&emit=final|sentence)
//   - GET  /v1/realtime/lemonade     : streaming WS explicitly bound to lemonade + final (rejects incompatible query)
//   - GET  /v1/realtime/llamacpp     : streaming WS explicitly bound to llamacpp + sentence (allows ?emit=final|sentence)
//   - POST /v1/transcriptions        : synchronous multipart batch ASR (also /transcribe; trailing slash stripped)
//
// Streaming wire protocol (whisrs v0.3.0):
//   - Client sends: session.update (carries session.model), input_audio_buffer.append (base64 PCM),
//     input_audio_buffer.commit (triggers dictation.Session.Commit).
//   - Server sends:
//     * lemonade + DeliveryText(IsFinal=true):  {"type":"conversation.item.input_audio_transcription.completed","item_id":"...","transcript":"..."}
//     * lemonade + DeliveryEmptyFinal:          {"type":"input_audio_buffer.cleared"}
//     * llamacpp + DeliveryText(IsFinal=false): {"type":"conversation.item.input_audio_transcription.delta","item_id":"...","delta":"..."}
//     * llamacpp + DeliveryText(IsFinal=true):  delta (if Text!="") followed by {"type":"conversation.item.input_audio_transcription.completed","item_id":"...","transcript":""}
//     * llamacpp + DeliveryEmptyFinal:          {"type":"conversation.item.input_audio_transcription.completed","item_id":"...","transcript":""}
//     * terminal error:                         {"type":"error","error":{"type":"server_error","message":"..."}}
//
// Batch wire protocol (whisrs [asr-sidecar]):
//   - Multipart fields: file (required, bounded by cfg.Batch.MaxAudioBytes), model (required), language (optional), hotwords (optional).
//   - Success: HTTP 200 {"text":"..."} (empty string on silence).
//   - Error mapping: 400 (bad multipart / ErrUnknownModel / ErrEntryMismatch / ErrInvalidConfig),
//     401 (bad entry auth), 413 (audio exceeds MaxAudioBytes), 429 (ErrUpstreamRateLimit),
//     502 (ErrUpstreamAuth / ErrUpstreamProtocol), 503 (ErrUpstreamUnavailable), 504 (deadline exceeded).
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
