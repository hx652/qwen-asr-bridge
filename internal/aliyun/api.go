// Package aliyun implements upstream Qwen / DashScope ASR adapters across
// four wire protocols (Realtime WS, Inference WS, Native HTTP, Compat HTTP)
// together with optional single-slot standby connection prewarming.
package aliyun

import "qwen-asr-bridge/internal/asr"

var (
	_ asr.Streamer         = (*Client)(nil)
	_ asr.BatchTranscriber = (*Client)(nil)
)

// Client is an opaque live handle managing upstream Qwen ASR connections,
// HTTP transport pooling, and optional single-slot WebSocket prewarming.
// All exported methods are safe for concurrent use.
type Client struct {
	state *clientState
}
