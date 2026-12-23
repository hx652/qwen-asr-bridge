// Package aliyun implements upstream Qwen / DashScope ASR adapters across
// four wire protocols (Realtime WS, Inference WS, Native HTTP, Compat HTTP)
// together with optional single-slot standby connection prewarming.
package aliyun

import (
	"context"
	"log/slog"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
)

var (
	_ asr.Streamer         = (*Client)(nil)
	_ asr.BatchTranscriber = (*Client)(nil)
)

// Client is an opaque live handle managing upstream Qwen ASR connections,
// HTTP transport pooling, and optional single-slot WebSocket prewarming.
// All exported methods are safe for concurrent use.
type Client struct {
	_ struct{} // unexported state lives in implementation files
}

// NewClient initializes a Client from an immutable Config snapshot.
// If prewarming is enabled, background standby maintenance starts asynchronously
// and never blocks startup or fails NewClient on transient network errors.
func NewClient(cfg *config.Config, logger *slog.Logger) (*Client, error) {
	panic("not implemented: aliyun.NewClient")
}

// StartStream establishes (or claims a standby prewarmed) upstream WebSocket session
// for req and completes protocol initialization before returning.
//
// Guarantees:
//   - Returned StreamSession is immediately ready for WriteAudio.
//   - If a claimed standby connection is found dead before any audio is sent,
//     StartStream transparently falls back to a fresh cold dial.
//   - Once audio has been sent, StartStream / StreamSession never replays audio on disconnect.
//   - Protocol-specific termination quirks (e.g. Realtime session.finish, Inference task-finished,
//     silence / zero-audio completion) are absorbed internally.
func (c *Client) StartStream(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
	panic("not implemented: Client.StartStream")
}

// Transcribe executes a stateless synchronous ASR request against the Native or
// Compat HTTP endpoint determined by the configured model catalog.
//
// Guarantees:
//   - Native HTTP 400 with "ASR_RESPONSE_HAVE_NO_WORDS" in message is normalized to
//     BatchResult{Text: ""}, nil (silent success).
//   - Upstream 401/403, 429, and 502/503/504 are mapped to asr.ErrUpstreamAuth,
//     asr.ErrUpstreamRateLimit, and asr.ErrUpstreamUnavailable respectively.
func (c *Client) Transcribe(ctx context.Context, req asr.BatchRequest) (asr.BatchResult, error) {
	panic("not implemented: Client.Transcribe")
}

// Close stops background prewarming, closes any idle standby WebSocket connection,
// and closes idle HTTP transport connections. Safe to call multiple times.
// Subsequent calls to StartStream or Transcribe return asr.ErrClientClosed.
func (c *Client) Close() error {
	panic("not implemented: Client.Close")
}
