// Package asr defines the shared, protocol-agnostic data types, errors, and
// live interfaces used between dictation coordination and upstream ASR adapters.
package asr

import (
	"context"
	"errors"
)

// Protocol identifies one of the supported upstream DashScope/Qwen ASR wire protocols.
type Protocol string

const (
	// ProtocolRealtime is the OpenAI-Realtime-like WebSocket endpoint (/api-ws/v1/realtime).
	ProtocolRealtime Protocol = "realtime"
	// ProtocolInference is the DashScope binary duplex WebSocket endpoint (/api-ws/v1/inference).
	ProtocolInference Protocol = "inference"
	// ProtocolNative is the DashScope native multimodal generation HTTP endpoint.
	ProtocolNative Protocol = "native"
	// ProtocolCompat is the OpenAI-compatible chat completions HTTP endpoint.
	ProtocolCompat Protocol = "compat"
)

// EntryKind distinguishes streaming WebSocket models from synchronous batch HTTP models.
type EntryKind string

const (
	EntryStreaming EntryKind = "streaming"
	EntryBatch     EntryKind = "batch"
)

// TurnDetectionMode controls upstream VAD behavior for streaming protocols that support it.
type TurnDetectionMode string

const (
	// TurnDetectionDefault leaves upstream turn detection at the model's native default.
	TurnDetectionDefault TurnDetectionMode = ""
	// TurnDetectionServerVAD explicitly enables upstream server-side VAD.
	TurnDetectionServerVAD TurnDetectionMode = "server_vad"
	// TurnDetectionManual disables upstream automatic turn segmentation (turn_detection: null).
	TurnDetectionManual TurnDetectionMode = "manual"
)

// Sentinel errors exported across package boundaries. Callers should inspect
// errors with errors.Is rather than matching error strings.
var (
	// ErrUnknownModel indicates the requested model is not registered in the model catalog.
	ErrUnknownModel = errors.New("asr: unknown model")
	// ErrEntryMismatch indicates the model exists but does not support the requested entry kind.
	ErrEntryMismatch = errors.New("asr: model does not match entry kind")
	// ErrInvalidConfig indicates invalid or unsupported parameter values for the chosen model.
	ErrInvalidConfig = errors.New("asr: invalid configuration or parameters")
	// ErrUpstreamAuth indicates upstream rejected the API key (HTTP 401/403 or auth event).
	ErrUpstreamAuth = errors.New("asr: upstream authentication failed")
	// ErrUpstreamRateLimit indicates upstream rate-limited the request (HTTP 429).
	ErrUpstreamRateLimit = errors.New("asr: upstream rate limited")
	// ErrUpstreamUnavailable indicates transient upstream unavailability (HTTP 503/502/504 or dial failure).
	ErrUpstreamUnavailable = errors.New("asr: upstream unavailable")
	// ErrUpstreamProtocol indicates an unexpected upstream protocol error or abrupt disconnect.
	ErrUpstreamProtocol = errors.New("asr: upstream protocol error")
	// ErrSessionClosed indicates an operation was attempted after the stream session closed.
	ErrSessionClosed = errors.New("asr: stream session closed")
)

// StreamParams carries immutable, resolved parameters for a single streaming ASR session.
type StreamParams struct {
	Model                string
	Protocol             Protocol
	Language             string
	LanguageHints        []string
	CorpusText           string
	Vocabulary           map[string]int
	VocabularyID         string
	EnableITN            *bool
	TurnDetection        TurnDetectionMode
	VADThreshold         *float64
	VADSilenceDurationMS *int
	MaxSentenceSilenceMS *int
}

// AudioChunk is an immutable chunk of 16kHz mono PCM16LE audio encoded as
// standard Base64 without newlines. Realtime adapters may forward Base64PCM
// directly without re-encoding; binary adapters decode it as needed.
type AudioChunk struct {
	Base64PCM string
}

// StreamEvent is a sealed union of events emitted by an upstream StreamSession.
// Consumers must handle all concrete types and fail explicitly in the default branch.
type StreamEvent interface {
	isStreamEvent()
}

// FinalSegment carries a finalized transcript segment confirmed by the upstream model.
// An empty Text may be ignored by callers.
type FinalSegment struct {
	Text string
}

func (FinalSegment) isStreamEvent() {}

// PartialSegment carries a non-final, potentially mutable intermediate hypothesis.
// Callers must never treat PartialSegment as irrevocable user-facing output.
type PartialSegment struct {
	Text string
}

func (PartialSegment) isStreamEvent() {}

// StreamFinished signals that upstream cleanly drained all submitted audio and
// terminated the recognition session normally. It is distinct from transport EOF.
type StreamFinished struct{}

func (StreamFinished) isStreamEvent() {}

// StartMeta reports pure-data observability metrics from starting a streaming session.
type StartMeta struct {
	Protocol   Protocol
	PrewarmHit bool
	ConnectMS  int64
}

// StreamSession represents an exclusive, active upstream streaming ASR session.
//
// Concurrency and ownership:
//   - WriteAudio and FinishInput must be called sequentially by a single writer goroutine.
//   - Events may be read concurrently by a separate reader goroutine.
//   - Close is idempotent and safe to call concurrently from any goroutine.
//   - The implementation owns the Events channel and closes it once no more events will arrive.
//   - On normal completion, StreamFinished is sent on Events before closing, and Err returns nil.
//   - On error or cancellation, Events is closed without StreamFinished, and Err returns a non-nil error.
type StreamSession interface {
	// WriteAudio sends one ordered audio chunk to upstream.
	// Blocks until written, ctx is canceled, or the session closes.
	// Returns ErrSessionClosed if called after FinishInput or Close.
	WriteAudio(ctx context.Context, chunk AudioChunk) error

	// FinishInput signals that no further audio will be sent and asks upstream to
	// drain and finalize any pending audio. It does not close the receive path;
	// callers must keep reading Events until the channel closes.
	FinishInput(ctx context.Context) error

	// Events returns the read-only event stream owned by the session.
	Events() <-chan StreamEvent

	// Err reports the terminal error after Events is closed. Calling Err before
	// Events is closed returns nil.
	Err() error

	// Close aborts any remaining work, unblocks pending operations, and releases
	// underlying network resources. Safe to call multiple times.
	Close() error
}

// Streamer creates ready-to-write upstream streaming ASR sessions.
type Streamer interface {
	// StartStream dials/claims and initializes an upstream session for req.
	// On nil error, the returned StreamSession is immediately ready for WriteAudio.
	// On error, no background goroutines or connections are leaked.
	// Safe for concurrent use across independent dictations.
	StartStream(ctx context.Context, req StreamParams) (StreamSession, StartMeta, error)
}

// BatchRequest holds an immutable synchronous transcription request.
type BatchRequest struct {
	Model       string
	Audio       []byte
	Filename    string
	ContentType string
	Language    string
	Hotwords    string
}

// BatchResult holds the synchronous transcription result.
// An empty Text with nil error represents silence / no recognizable speech.
type BatchResult struct {
	Text string
}

// BatchTranscriber performs stateless synchronous ASR requests.
type BatchTranscriber interface {
	// Transcribe submits a complete audio payload to the upstream model resolved from req.Model.
	// Safe for concurrent use.
	Transcribe(ctx context.Context, req BatchRequest) (BatchResult, error)
}
