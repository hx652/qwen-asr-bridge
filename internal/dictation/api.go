// Package dictation coordinates the lifecycle of a single streaming dictation
// turn and serves as the sole projection point turning finalized upstream
// segments into client-facing deliveries.
package dictation

import (
	"context"
	"errors"
	"time"

	"qwen-asr-bridge/internal/asr"
)

var (
	// ErrInvalidOptions indicates an unsupported or unsafe profile/emit combination
	// (such as EmitSentence with ProfileLemonade) or missing required options.
	ErrInvalidOptions = errors.New("dictation: invalid options")
	// ErrInputClosed indicates PushAudio was called after Commit or Cancel.
	ErrInputClosed = errors.New("dictation: input already closed")
)

// EmitMode controls when finalized upstream segments are delivered to the client sink.
type EmitMode string

const (
	// EmitFinal buffers all finalized segments during recording and delivers one
	// merged result after the client commits and upstream finishes draining.
	EmitFinal EmitMode = "final"
	// EmitSentence delivers each finalized segment as soon as upstream confirms it,
	// then flushes any remaining segments at finish. Only allowed with ProfileLlamaCpp.
	EmitSentence EmitMode = "sentence"
)

// ClientProfile identifies how the whisrs client consumes streaming transcript events.
type ClientProfile string

const (
	ProfileLemonade ClientProfile = "lemonade"
	ProfileLlamaCpp ClientProfile = "llamacpp"
)

// Options configures one streaming dictation session.
type Options struct {
	Model             string
	Profile           ClientProfile
	EmitMode          EmitMode
	AudioBufferChunks int
	StartTimeout      time.Duration
	FinishTimeout     time.Duration
}

// DeliveryKind distinguishes text deliveries from silent empty completion.
type DeliveryKind string

const (
	// DeliveryText delivers non-empty finalized text. When IsFinal is true,
	// this delivery also concludes the dictation turn.
	DeliveryText DeliveryKind = "text"
	// DeliveryEmptyFinal concludes a dictation turn with no text (silence / empty audio).
	DeliveryEmptyFinal DeliveryKind = "empty_final"
)

// Delivery is an immutable output command passed to Sink.Deliver.
type Delivery struct {
	Kind    DeliveryKind
	Text    string
	IsFinal bool
}

// Sink receives ordered client-facing deliveries for a single dictation session.
// Implementations are called sequentially by the dictation coordinator goroutine.
type Sink interface {
	Deliver(ctx context.Context, d Delivery) error
}

// ParamResolver resolves a model name into streaming upstream parameters.
type ParamResolver interface {
	BuildStreamParams(model string) (asr.StreamParams, error)
}

// Summary holds pure-data observability fields populated when a dictation ends.
type Summary struct {
	Model         string
	Protocol      asr.Protocol
	PrewarmHit    bool
	ConnectMS     int64
	FinishMS      int64
	AudioChunks   int
	MaxBacklog    int
	FinalSegments int
	EndReason     string
}

// Runner launches independent streaming dictation sessions.
// It holds no per-dictation mutable state and is safe for concurrent use.
type Runner struct {
	streamer asr.Streamer
	resolver ParamResolver
}

// NewRunner constructs a Runner wired with an upstream streamer and parameter resolver.
func NewRunner(streamer asr.Streamer, resolver ParamResolver) *Runner {
	panic("not implemented: dictation.NewRunner")
}

// Start validates opts (rejecting unsafe combinations like EmitSentence + ProfileLemonade),
// resolves upstream model parameters, and immediately returns an active Session handle
// whose bounded audio channel accepts audio chunks while upstream initializes asynchronously.
//
// Ownership:
//   - Callers must eventually call Commit (normal end) or Cancel (abort), and Wait to collect results.
//   - If ctx is canceled, the session aborts upstream work without delivering partial text.
func (r *Runner) Start(ctx context.Context, opts Options, sink Sink) (*Session, error) {
	panic("not implemented: Runner.Start")
}

// Session is an opaque live handle to a single in-flight streaming dictation.
type Session struct {
	_ struct{} // unexported state lives in implementation files
}

// PushAudio enqueues one audio chunk onto the bounded dictation channel.
// Applies backpressure if the channel is full until space opens, ctx is canceled,
// or the session terminates. Returns ErrInputClosed if called after Commit or Cancel.
// Must be called sequentially by the downstream reader goroutine.
func (s *Session) PushAudio(ctx context.Context, chunk asr.AudioChunk) error {
	panic("not implemented: Session.PushAudio")
}

// Commit signals that the client finished sending audio (e.g. whisrs input_audio_buffer.commit).
// All previously pushed audio chunks are guaranteed to be sent to upstream before upstream
// FinishInput is invoked. Safe to call multiple times (idempotent).
func (s *Session) Commit() {
	panic("not implemented: Session.Commit")
}

// Cancel immediately aborts the dictation and releases upstream resources without
// waiting for upstream draining. Safe to call multiple times from any goroutine.
func (s *Session) Cancel() {
	panic("not implemented: Session.Cancel")
}

// Wait blocks until all goroutines for this dictation exit, all Sink deliveries
// complete, and upstream resources are released. Returns Summary and any terminal error.
// Under EmitFinal, an upstream failure before StreamFinished returns an error without
// delivering partial text to Sink.
func (s *Session) Wait() (Summary, error) {
	panic("not implemented: Session.Wait")
}

// JoinSegments concatenates finalized transcript segments using conservative
// multilingual boundary rules:
//   - Preserves original text, punctuation, and existing boundary whitespace.
//   - Does not insert ASCII spaces between adjacent CJK characters.
//   - Inserts a single ASCII space only when joining two adjacent ASCII word
//     characters (letters or digits) that have no separating whitespace.
func JoinSegments(segments []string) string {
	panic("not implemented: dictation.JoinSegments")
}
