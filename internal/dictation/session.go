package dictation

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"qwen-asr-bridge/internal/asr"
)

const (
	defaultAudioBufferChunks = 80
	defaultStartTimeout      = 10 * time.Second
	defaultFinishTimeout     = 15 * time.Second
)

// NewRunner constructs a Runner wired with an upstream streamer and parameter resolver.
func NewRunner(streamer asr.Streamer, resolver ParamResolver) *Runner {
	return &Runner{
		streamer: streamer,
		resolver: resolver,
	}
}

// Start validates opts (rejecting unsafe combinations like EmitSentence + ProfileLemonade),
// resolves upstream model parameters synchronously via resolver.BuildStreamParams, and
// immediately returns an active Session handle whose bounded audio channel accepts audio
// chunks while upstream StartStream runs asynchronously with opts.StartTimeout.
//
// Guarantees:
//   - Validation or model resolution failures are returned synchronously from Start (never calling Sink).
//   - Upstream dial/init failures are reported via Wait() (and cause subsequent PushAudio calls to return ErrInputClosed).
//   - ctx governs the entire dictation lifetime; canceling ctx aborts upstream work and exits Wait() promptly.
//   - StartTimeout applies ONLY to the upstream StartStream call; once StartStream returns, StartTimeout is released.
//   - FinishTimeout starts when Commit() has been called and all buffered audio chunks have been written to upstream,
//     governing FinishInput plus waiting for StreamFinished and final Sink delivery.
//   - Profile x EmitMode delivery sequences:
//   - ProfileLemonade + EmitFinal:
//   - non-empty final text: exactly one Deliver(Delivery{Kind: DeliveryText, Text: joined, IsFinal: true})
//   - empty final text:     exactly one Deliver(Delivery{Kind: DeliveryEmptyFinal, IsFinal: true})
//   - ProfileLlamaCpp + EmitFinal:
//   - same Delivery sequence as above (whisrs adapter maps DeliveryText to delta+completed, DeliveryEmptyFinal to empty completed).
//   - ProfileLlamaCpp + EmitSentence:
//   - during recording: each non-empty FinalSegment triggers Deliver(Delivery{Kind: DeliveryText, Text: seg, IsFinal: false})
//   - at finish: any buffered tail segments or final completion triggers one Deliver with IsFinal: true
//     (DeliveryText if tail non-empty, else DeliveryEmptyFinal).
//   - ProfileLemonade + EmitSentence: rejected synchronously with ErrInvalidOptions.
//   - Sink.Deliver is always called sequentially from a single coordinator goroutine; if Sink.Deliver returns
//     a non-nil error, the session immediately cancels upstream and surfaces that error from Wait().
//   - Under EmitFinal, any error/cancellation/timeout before StreamFinished aborts without delivering partial text.
func (r *Runner) Start(ctx context.Context, opts Options, sink Sink) (*Session, error) {
	// Validate runner dependencies, options, and profile/emit combination.
	if r == nil || r.streamer == nil || r.resolver == nil {
		return nil, fmt.Errorf("%w: runner dependencies must not be nil", ErrInvalidOptions)
	}
	if strings.TrimSpace(opts.Model) == "" {
		return nil, fmt.Errorf("%w: model must not be empty", ErrInvalidOptions)
	}
	if opts.Profile != ProfileLemonade && opts.Profile != ProfileLlamaCpp {
		return nil, fmt.Errorf("%w: unsupported profile %q", ErrInvalidOptions, opts.Profile)
	}
	if opts.EmitMode != EmitFinal && opts.EmitMode != EmitSentence {
		return nil, fmt.Errorf("%w: unsupported emit mode %q", ErrInvalidOptions, opts.EmitMode)
	}
	if opts.Profile == ProfileLemonade && opts.EmitMode == EmitSentence {
		return nil, fmt.Errorf("%w: EmitSentence is not supported with ProfileLemonade", ErrInvalidOptions)
	}
	if sink == nil {
		return nil, fmt.Errorf("%w: sink must not be nil", ErrInvalidOptions)
	}

	if opts.AudioBufferChunks <= 0 {
		opts.AudioBufferChunks = defaultAudioBufferChunks
	}
	if opts.StartTimeout <= 0 {
		opts.StartTimeout = defaultStartTimeout
	}
	if opts.FinishTimeout <= 0 {
		opts.FinishTimeout = defaultFinishTimeout
	}

	params, err := r.resolver.BuildStreamParams(opts.Model)
	if err != nil {
		return nil, err
	}

	sessionCtx, cancelSession := context.WithCancel(ctx)
	st := &sessionState{
		streamer:      r.streamer,
		params:        params,
		opts:          opts,
		sink:          sink,
		sessionCtx:    sessionCtx,
		cancelSession: cancelSession,
		audioCh:       make(chan asr.AudioChunk, opts.AudioBufferChunks),
		commitCh:      make(chan struct{}),
		stopPushCh:    make(chan struct{}),
		drainedCh:     make(chan struct{}),
		doneCh:        make(chan struct{}),
	}

	go st.run()

	return &Session{state: st}, nil
}

// PushAudio enqueues one audio chunk onto the bounded dictation channel.
// Applies backpressure if the channel is full until space opens, ctx is canceled,
// or the session terminates. Returns ErrInputClosed if called after Commit or Cancel.
// Must be called sequentially by the downstream reader goroutine.
func (s *Session) PushAudio(ctx context.Context, chunk asr.AudioChunk) error {
	st := s.state
	st.mu.RLock()
	if st.closed {
		st.mu.RUnlock()
		return ErrInputClosed
	}
	select {
	case st.audioCh <- chunk:
		backlog := len(st.audioCh)
		st.mu.RUnlock()
		st.recordMaxBacklog(backlog)
		return nil
	case <-st.stopPushCh:
		st.mu.RUnlock()
		return ErrInputClosed
	case <-ctx.Done():
		st.mu.RUnlock()
		return ctx.Err()
	}
}

// Commit signals that the client finished sending audio (e.g. whisrs input_audio_buffer.commit).
// All previously pushed audio chunks are guaranteed to be sent to upstream before upstream
// FinishInput is invoked. Safe to call multiple times (idempotent).
func (s *Session) Commit() {
	st := s.state
	st.mu.Lock()
	if !st.canceled && !st.committed {
		st.committed = true
		close(st.commitCh)
	}
	if !st.closed {
		st.closed = true
		close(st.audioCh)
	}
	st.mu.Unlock()
}

// Cancel immediately aborts the dictation and releases upstream resources without
// waiting for upstream draining. Safe to call multiple times from any goroutine.
func (s *Session) Cancel() {
	st := s.state
	st.abortInput()
	st.mu.Lock()
	st.canceled = true
	if !st.closed {
		st.closed = true
		close(st.audioCh)
	}
	st.mu.Unlock()
}

// Wait blocks until all goroutines for this dictation exit, all Sink deliveries
// complete, and upstream resources are released. Returns Summary and any terminal error.
// Under EmitFinal, an upstream failure before StreamFinished returns an error without
// delivering partial text to Sink.
func (s *Session) Wait() (Summary, error) {
	<-s.state.doneCh
	return s.state.summary, s.state.err
}

type sessionState struct {
	streamer asr.Streamer
	params   asr.StreamParams
	opts     Options
	sink     Sink

	sessionCtx    context.Context
	cancelSession context.CancelFunc

	mu        sync.RWMutex
	closed    bool
	committed bool
	canceled  bool
	audioCh   chan asr.AudioChunk

	commitCh     chan struct{}
	stopPushCh   chan struct{}
	stopPushOnce sync.Once
	drainedCh    chan struct{}
	doneCh       chan struct{}

	audioChunks atomic.Int64
	maxBacklog  atomic.Int64

	summary Summary
	err     error
}

func (st *sessionState) abortInput() {
	st.stopPushOnce.Do(func() {
		close(st.stopPushCh)
	})
	st.cancelSession()
}

func (st *sessionState) recordMaxBacklog(n int) {
	v := int64(n)
	for {
		cur := st.maxBacklog.Load()
		if v <= cur {
			return
		}
		if st.maxBacklog.CompareAndSwap(cur, v) {
			return
		}
	}
}

func (st *sessionState) isCommitted() bool {
	select {
	case <-st.commitCh:
		return true
	default:
		return false
	}
}

func (st *sessionState) startUpstream() (asr.StreamSession, asr.StartMeta, error) {
	startCtx, startCancel := context.WithTimeout(st.sessionCtx, st.opts.StartTimeout)
	defer startCancel()
	return st.streamer.StartStream(startCtx, st.params)
}

func (st *sessionState) run() {
	defer close(st.doneCh)
	defer st.abortInput()

	summary := Summary{
		Model:    st.opts.Model,
		Protocol: st.params.Protocol,
	}

	upstream, meta, err := st.startUpstream()
	if err != nil {
		st.finalize(&summary, "start_error", err, time.Time{})
		return
	}

	summary.Protocol = meta.Protocol
	summary.PrewarmHit = meta.PrewarmHit
	summary.ConnectMS = meta.ConnectMS

	if err := st.sessionCtx.Err(); err != nil {
		_ = upstream.Close()
		st.finalize(&summary, "canceled", err, time.Time{})
		return
	}

	writerErrCh := make(chan error, 1)
	writerDone := make(chan struct{})
	go st.runWriter(upstream, writerErrCh, writerDone)

	var (
		eventsCh       = upstream.Events()
		drainedCh      = st.drainedCh
		finishTimer    *time.Timer
		finishCh       <-chan time.Time
		finishStart    time.Time
		streamFinished bool
		tailSegments   []string
	)
	defer func() {
		if finishTimer != nil {
			finishTimer.Stop()
		}
	}()

	for eventsCh != nil {
		select {
		case <-st.sessionCtx.Done():
			st.abortAndWait(upstream, writerDone, &summary, "canceled", st.sessionCtx.Err(), finishStart)
			return

		case <-drainedCh:
			drainedCh = nil
			finishStart = time.Now()
			finishTimer = time.NewTimer(st.opts.FinishTimeout)
			finishCh = finishTimer.C

		case <-finishCh:
			finishErr := fmt.Errorf("dictation: finish timeout after %s: %w", st.opts.FinishTimeout, context.DeadlineExceeded)
			st.abortAndWait(upstream, writerDone, &summary, "finish_timeout", finishErr, finishStart)
			return

		case werr := <-writerErrCh:
			if werr != nil {
				st.abortAndWait(upstream, writerDone, &summary, "write_error", werr, finishStart)
				return
			}

		case ev, ok := <-eventsCh:
			if !ok {
				eventsCh = nil
				continue
			}
			switch e := ev.(type) {
			case asr.PartialSegment:
				// Intermediate hypotheses are never delivered to the client sink.
			case asr.FinalSegment:
				if e.Text == "" {
					continue
				}
				summary.FinalSegments++
				if st.opts.EmitMode == EmitFinal || st.isCommitted() {
					tailSegments = append(tailSegments, e.Text)
				} else {
					if err := st.sink.Deliver(st.sessionCtx, Delivery{
						Kind:    DeliveryText,
						Text:    e.Text,
						IsFinal: false,
					}); err != nil {
						st.abortAndWait(upstream, writerDone, &summary, "sink_error", err, finishStart)
						return
					}
				}
			case asr.StreamFinished:
				streamFinished = true
			default:
				st.abortAndWait(upstream, writerDone, &summary, "upstream_error",
					fmt.Errorf("dictation: unhandled stream event type %T", e), finishStart)
				return
			}
		}
	}

	// Events channel is closed; verify upstream, writer, and context all ended cleanly.
	if err := st.sessionCtx.Err(); err != nil {
		st.abortAndWait(upstream, writerDone, &summary, "canceled", err, finishStart)
		return
	}
	select {
	case <-finishCh:
		finishErr := fmt.Errorf("dictation: finish timeout after %s: %w", st.opts.FinishTimeout, context.DeadlineExceeded)
		st.abortAndWait(upstream, writerDone, &summary, "finish_timeout", finishErr, finishStart)
		return
	default:
	}
	select {
	case werr := <-writerErrCh:
		if werr != nil {
			st.abortAndWait(upstream, writerDone, &summary, "write_error", werr, finishStart)
			return
		}
	default:
	}

	if uerr := upstream.Err(); uerr != nil {
		st.abortAndWait(upstream, writerDone, &summary, "upstream_error", uerr, finishStart)
		return
	}
	if !streamFinished {
		st.abortAndWait(upstream, writerDone, &summary, "upstream_error",
			fmt.Errorf("dictation: upstream closed without StreamFinished: %w", asr.ErrUpstreamProtocol), finishStart)
		return
	}

	deliveryCtx := st.sessionCtx
	var cancelDelivery context.CancelFunc
	if !finishStart.IsZero() {
		deliveryCtx, cancelDelivery = context.WithDeadline(st.sessionCtx, finishStart.Add(st.opts.FinishTimeout))
		defer cancelDelivery()
	}

	joined := JoinSegments(tailSegments)
	finalDelivery := Delivery{Kind: DeliveryEmptyFinal, IsFinal: true}
	if joined != "" {
		finalDelivery = Delivery{Kind: DeliveryText, Text: joined, IsFinal: true}
	}
	if err := st.sink.Deliver(deliveryCtx, finalDelivery); err != nil {
		reason := "sink_error"
		if errors.Is(err, context.DeadlineExceeded) && !finishStart.IsZero() {
			reason = "finish_timeout"
		}
		st.abortAndWait(upstream, writerDone, &summary, reason, err, finishStart)
		return
	}

	_ = upstream.Close()
	<-writerDone
	st.finalize(&summary, "completed", nil, finishStart)
}

func (st *sessionState) runWriter(upstream asr.StreamSession, errCh chan<- error, done chan<- struct{}) {
	defer close(done)

	for chunk := range st.audioCh {
		if err := upstream.WriteAudio(st.sessionCtx, chunk); err != nil {
			if st.sessionCtx.Err() == nil {
				errCh <- err
			}
			return
		}
		st.audioChunks.Add(1)
	}

	if !st.isCommitted() || st.sessionCtx.Err() != nil {
		return
	}

	close(st.drainedCh)

	if err := upstream.FinishInput(st.sessionCtx); err != nil {
		if st.sessionCtx.Err() == nil {
			errCh <- err
		}
	}
}

func (st *sessionState) abortAndWait(upstream asr.StreamSession, writerDone <-chan struct{}, summary *Summary, reason string, err error, finishStart time.Time) {
	st.abortInput()
	_ = upstream.Close()
	<-writerDone
	st.finalize(summary, reason, err, finishStart)
}

func (st *sessionState) finalize(summary *Summary, reason string, err error, finishStart time.Time) {
	summary.AudioChunks = int(st.audioChunks.Load())
	summary.MaxBacklog = int(st.maxBacklog.Load())
	summary.EndReason = reason
	if !finishStart.IsZero() {
		summary.FinishMS = time.Since(finishStart).Milliseconds()
	}
	st.summary = *summary
	st.err = err
}
