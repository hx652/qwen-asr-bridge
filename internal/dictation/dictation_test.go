package dictation_test

import (
	"context"
	"errors"
	"reflect"
	"sync"
	"testing"
	"time"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/dictation"
)

type fakeResolver struct {
	params map[string]asr.StreamParams
	err    error
}

func (r *fakeResolver) BuildStreamParams(model string) (asr.StreamParams, error) {
	if r.err != nil {
		return asr.StreamParams{}, r.err
	}
	p, ok := r.params[model]
	if !ok {
		return asr.StreamParams{}, asr.ErrUnknownModel
	}
	return p, nil
}

type fakeSink struct {
	mu         sync.Mutex
	deliveries []dictation.Delivery
	err        error
}

func (s *fakeSink) Deliver(_ context.Context, d dictation.Delivery) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err != nil {
		return s.err
	}
	s.deliveries = append(s.deliveries, d)
	return nil
}

func (s *fakeSink) snapshot() []dictation.Delivery {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]dictation.Delivery, len(s.deliveries))
	copy(out, s.deliveries)
	return out
}

type fakeStreamSession struct {
	events chan asr.StreamEvent

	mu             sync.Mutex
	termErr        error
	closed         bool
	finishCalled   bool
	audioChunks    []string
	order          []string // "audio:<b64>", "finish"
	blockWriteCh   chan struct{}
	onWrite        func(chunk asr.AudioChunk) error
	onFinish       func(ctx context.Context) error
	onClose        func()
	closeOnce      sync.Once
	finishCh       chan struct{}
	finishChOnce   sync.Once
	closedCh       chan struct{}
	closedChOnce   sync.Once
}

func newFakeStreamSession() *fakeStreamSession {
	return &fakeStreamSession{
		events:   make(chan asr.StreamEvent, 32),
		finishCh: make(chan struct{}),
		closedCh: make(chan struct{}),
	}
}

func (s *fakeStreamSession) WriteAudio(ctx context.Context, chunk asr.AudioChunk) error {
	s.mu.Lock()
	if s.closed || s.finishCalled {
		s.mu.Unlock()
		return asr.ErrSessionClosed
	}
	blockCh := s.blockWriteCh
	onWrite := s.onWrite
	s.mu.Unlock()

	if blockCh != nil {
		select {
		case <-blockCh:
		case <-s.closedCh:
			return asr.ErrSessionClosed
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	s.mu.Lock()
	if s.closed || s.finishCalled {
		s.mu.Unlock()
		return asr.ErrSessionClosed
	}
	s.audioChunks = append(s.audioChunks, chunk.Base64PCM)
	s.order = append(s.order, "audio:"+chunk.Base64PCM)
	s.mu.Unlock()

	if onWrite != nil {
		return onWrite(chunk)
	}
	return nil
}

func (s *fakeStreamSession) FinishInput(ctx context.Context) error {
	s.mu.Lock()
	if s.closed || s.finishCalled {
		s.mu.Unlock()
		return asr.ErrSessionClosed
	}
	s.finishCalled = true
	s.order = append(s.order, "finish")
	onFinish := s.onFinish
	s.mu.Unlock()

	s.finishChOnce.Do(func() { close(s.finishCh) })

	if onFinish != nil {
		return onFinish(ctx)
	}
	return nil
}

func (s *fakeStreamSession) Events() <-chan asr.StreamEvent {
	return s.events
}

func (s *fakeStreamSession) Err() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.termErr
}

func (s *fakeStreamSession) Close() error {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		if s.termErr == nil {
			s.termErr = asr.ErrSessionClosed
		}
		onClose := s.onClose
		s.mu.Unlock()
		close(s.closedCh)
		close(s.events)
		if onClose != nil {
			onClose()
		}
	})
	return nil
}

func (s *fakeStreamSession) finishWithError(err error) {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		s.termErr = err
		s.mu.Unlock()
		close(s.closedCh)
		close(s.events)
	})
}

func (s *fakeStreamSession) finishNormally() {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		s.termErr = nil
		s.mu.Unlock()
		s.events <- asr.StreamFinished{}
		close(s.closedCh)
		close(s.events)
	})
}

func (s *fakeStreamSession) recorded() (chunks []string, order []string, closed bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	chunks = append([]string(nil), s.audioChunks...)
	order = append([]string(nil), s.order...)
	closed = s.closed
	return chunks, order, closed
}

type fakeStreamer struct {
	startFn func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error)
}

func (f *fakeStreamer) StartStream(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
	return f.startFn(ctx, req)
}

func defaultResolver() *fakeResolver {
	return &fakeResolver{
		params: map[string]asr.StreamParams{
			"test-model": {
				Model:    "test-model",
				Protocol: asr.ProtocolRealtime,
			},
		},
	}
}

func TestStartRejectsInvalidOptionsAndUnknownModel(t *testing.T) {
	streamer := &fakeStreamer{
		startFn: func(context.Context, asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			t.Fatal("StartStream must not be called when Start fails synchronously")
			return nil, asr.StartMeta{}, nil
		},
	}
	runner := dictation.NewRunner(streamer, defaultResolver())
	sink := &fakeSink{}

	_, err := runner.Start(context.Background(), dictation.Options{
		Model:             "test-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitSentence,
		AudioBufferChunks: 8,
		StartTimeout:      time.Second,
		FinishTimeout:     time.Second,
	}, sink)
	if !errors.Is(err, dictation.ErrInvalidOptions) {
		t.Fatalf("lemonade+sentence err = %v, want ErrInvalidOptions", err)
	}
	if len(sink.snapshot()) != 0 {
		t.Fatalf("sink should not be called on invalid options, got %v", sink.snapshot())
	}

	_, err = runner.Start(context.Background(), dictation.Options{
		Model:             "missing-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitFinal,
		AudioBufferChunks: 8,
		StartTimeout:      time.Second,
		FinishTimeout:     time.Second,
	}, sink)
	if !errors.Is(err, asr.ErrUnknownModel) {
		t.Fatalf("unknown model err = %v, want asr.ErrUnknownModel", err)
	}
	if len(sink.snapshot()) != 0 {
		t.Fatalf("sink should not be called on unknown model, got %v", sink.snapshot())
	}
}

func TestColdStartBufferingOrderAndStartTimeoutScope(t *testing.T) {
	upstream := newFakeStreamSession()
	upstream.onFinish = func(context.Context) error {
		upstream.events <- asr.FinalSegment{Text: "hello world"}
		go upstream.finishNormally()
		return nil
	}

	streamer := &fakeStreamer{
		startFn: func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			// Block 50ms while caller pushes chunks and commits.
			select {
			case <-time.After(50 * time.Millisecond):
			case <-ctx.Done():
				return nil, asr.StartMeta{}, ctx.Err()
			}
			return upstream, asr.StartMeta{Protocol: req.Protocol, ConnectMS: 50}, nil
		},
	}

	runner := dictation.NewRunner(streamer, defaultResolver())
	sink := &fakeSink{}

	sess, err := runner.Start(context.Background(), dictation.Options{
		Model:             "test-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitFinal,
		AudioBufferChunks: 16,
		StartTimeout:      120 * time.Millisecond,
		FinishTimeout:     2 * time.Second,
	}, sink)
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	// Push chunks and commit immediately while StartStream is still blocked.
	for _, c := range []string{"c1", "c2", "c3"} {
		if err := sess.PushAudio(context.Background(), asr.AudioChunk{Base64PCM: c}); err != nil {
			t.Fatalf("PushAudio(%s) failed: %v", c, err)
		}
	}
	sess.Commit()

	// Wait past StartTimeout to confirm it does NOT kill the session after StartStream returns.
	time.Sleep(160 * time.Millisecond)

	summary, err := sess.Wait()
	if err != nil {
		t.Fatalf("Wait failed: %v", err)
	}

	chunks, order, _ := upstream.recorded()
	wantChunks := []string{"c1", "c2", "c3"}
	if !reflect.DeepEqual(chunks, wantChunks) {
		t.Errorf("chunks = %v, want %v", chunks, wantChunks)
	}
	wantOrder := []string{"audio:c1", "audio:c2", "audio:c3", "finish"}
	if !reflect.DeepEqual(order, wantOrder) {
		t.Errorf("order = %v, want %v", order, wantOrder)
	}
	if summary.AudioChunks != 3 {
		t.Errorf("summary.AudioChunks = %d, want 3", summary.AudioChunks)
	}

	wantDeliveries := []dictation.Delivery{
		{Kind: dictation.DeliveryText, Text: "hello world", IsFinal: true},
	}
	if got := sink.snapshot(); !reflect.DeepEqual(got, wantDeliveries) {
		t.Errorf("deliveries = %+v, want %+v", got, wantDeliveries)
	}
}

func TestEmitFinalProfileLemonade(t *testing.T) {
	upstream := newFakeStreamSession()
	upstream.onFinish = func(context.Context) error {
		upstream.events <- asr.FinalSegment{Text: "world"}
		go upstream.finishNormally()
		return nil
	}

	streamer := &fakeStreamer{
		startFn: func(_ context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			return upstream, asr.StartMeta{Protocol: req.Protocol}, nil
		},
	}

	runner := dictation.NewRunner(streamer, defaultResolver())
	sink := &fakeSink{}

	sess, err := runner.Start(context.Background(), dictation.Options{
		Model:             "test-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitFinal,
		AudioBufferChunks: 8,
		StartTimeout:      time.Second,
		FinishTimeout:     time.Second,
	}, sink)
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	// Emit partials and final segments during recording.
	upstream.events <- asr.PartialSegment{Text: "hel"}
	upstream.events <- asr.FinalSegment{Text: "hello"}
	upstream.events <- asr.PartialSegment{Text: "wor"}

	// Allow coordinator to process events before Commit; nothing should be delivered yet.
	time.Sleep(40 * time.Millisecond)
	if got := sink.snapshot(); len(got) != 0 {
		t.Fatalf("EmitFinal must not deliver before finish, got %+v", got)
	}

	sess.Commit()
	summary, err := sess.Wait()
	if err != nil {
		t.Fatalf("Wait failed: %v", err)
	}
	if summary.FinalSegments != 2 {
		t.Errorf("summary.FinalSegments = %d, want 2", summary.FinalSegments)
	}

	want := []dictation.Delivery{
		{Kind: dictation.DeliveryText, Text: "hello world", IsFinal: true},
	}
	if got := sink.snapshot(); !reflect.DeepEqual(got, want) {
		t.Errorf("deliveries = %+v, want %+v", got, want)
	}
}

func TestEmitSentenceProfileLlamaCpp(t *testing.T) {
	t.Run("with tail segments after commit", func(t *testing.T) {
		upstream := newFakeStreamSession()
		upstream.onFinish = func(context.Context) error {
			upstream.events <- asr.FinalSegment{Text: "tail one"}
			upstream.events <- asr.FinalSegment{Text: "two"}
			go upstream.finishNormally()
			return nil
		}

		streamer := &fakeStreamer{
			startFn: func(_ context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
				return upstream, asr.StartMeta{Protocol: req.Protocol}, nil
			},
		}

		runner := dictation.NewRunner(streamer, defaultResolver())
		sink := &fakeSink{}

		sess, err := runner.Start(context.Background(), dictation.Options{
			Model:             "test-model",
			Profile:           dictation.ProfileLlamaCpp,
			EmitMode:          dictation.EmitSentence,
			AudioBufferChunks: 8,
			StartTimeout:      time.Second,
			FinishTimeout:     time.Second,
		}, sink)
		if err != nil {
			t.Fatalf("Start failed: %v", err)
		}

		upstream.events <- asr.PartialSegment{Text: "ignored partial"}
		upstream.events <- asr.FinalSegment{Text: "first sentence."}

		deadline := time.Now().Add(time.Second)
		for len(sink.snapshot()) == 0 && time.Now().Before(deadline) {
			time.Sleep(5 * time.Millisecond)
		}
		gotEarly := sink.snapshot()
		wantEarly := []dictation.Delivery{
			{Kind: dictation.DeliveryText, Text: "first sentence.", IsFinal: false},
		}
		if !reflect.DeepEqual(gotEarly, wantEarly) {
			t.Fatalf("early deliveries = %+v, want %+v", gotEarly, wantEarly)
		}

		sess.Commit()
		if _, err := sess.Wait(); err != nil {
			t.Fatalf("Wait failed: %v", err)
		}

		wantAll := []dictation.Delivery{
			{Kind: dictation.DeliveryText, Text: "first sentence.", IsFinal: false},
			{Kind: dictation.DeliveryText, Text: "tail one two", IsFinal: true},
		}
		if got := sink.snapshot(); !reflect.DeepEqual(got, wantAll) {
			t.Errorf("deliveries = %+v, want %+v", got, wantAll)
		}
	})

	t.Run("no tail segments yields DeliveryEmptyFinal", func(t *testing.T) {
		upstream := newFakeStreamSession()
		upstream.onFinish = func(context.Context) error {
			go upstream.finishNormally()
			return nil
		}

		streamer := &fakeStreamer{
			startFn: func(_ context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
				return upstream, asr.StartMeta{Protocol: req.Protocol}, nil
			},
		}

		runner := dictation.NewRunner(streamer, defaultResolver())
		sink := &fakeSink{}

		sess, err := runner.Start(context.Background(), dictation.Options{
			Model:             "test-model",
			Profile:           dictation.ProfileLlamaCpp,
			EmitMode:          dictation.EmitSentence,
			AudioBufferChunks: 8,
			StartTimeout:      time.Second,
			FinishTimeout:     time.Second,
		}, sink)
		if err != nil {
			t.Fatalf("Start failed: %v", err)
		}

		upstream.events <- asr.FinalSegment{Text: "only one"}
		deadline := time.Now().Add(time.Second)
		for len(sink.snapshot()) == 0 && time.Now().Before(deadline) {
			time.Sleep(5 * time.Millisecond)
		}

		sess.Commit()
		if _, err := sess.Wait(); err != nil {
			t.Fatalf("Wait failed: %v", err)
		}

		wantAll := []dictation.Delivery{
			{Kind: dictation.DeliveryText, Text: "only one", IsFinal: false},
			{Kind: dictation.DeliveryEmptyFinal, IsFinal: true},
		}
		if got := sink.snapshot(); !reflect.DeepEqual(got, wantAll) {
			t.Errorf("deliveries = %+v, want %+v", got, wantAll)
		}
	})
}

func TestZeroAudioSilenceYieldsEmptyFinal(t *testing.T) {
	upstream := newFakeStreamSession()
	upstream.onFinish = func(context.Context) error {
		upstream.events <- asr.FinalSegment{Text: ""}
		go upstream.finishNormally()
		return nil
	}

	streamer := &fakeStreamer{
		startFn: func(_ context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			return upstream, asr.StartMeta{Protocol: req.Protocol}, nil
		},
	}

	runner := dictation.NewRunner(streamer, defaultResolver())
	sink := &fakeSink{}

	sess, err := runner.Start(context.Background(), dictation.Options{
		Model:             "test-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitFinal,
		AudioBufferChunks: 8,
		StartTimeout:      time.Second,
		FinishTimeout:     time.Second,
	}, sink)
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	sess.Commit()
	if _, err := sess.Wait(); err != nil {
		t.Fatalf("Wait failed: %v", err)
	}

	want := []dictation.Delivery{
		{Kind: dictation.DeliveryEmptyFinal, IsFinal: true},
	}
	if got := sink.snapshot(); !reflect.DeepEqual(got, want) {
		t.Errorf("deliveries = %+v, want %+v", got, want)
	}
}

func TestUpstreamFailureBeforeFinishUnderEmitFinal(t *testing.T) {
	upstream := newFakeStreamSession()
	upstream.onFinish = func(context.Context) error {
		go upstream.finishWithError(asr.ErrUpstreamProtocol)
		return nil
	}

	streamer := &fakeStreamer{
		startFn: func(_ context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			return upstream, asr.StartMeta{Protocol: req.Protocol}, nil
		},
	}

	runner := dictation.NewRunner(streamer, defaultResolver())
	sink := &fakeSink{}

	sess, err := runner.Start(context.Background(), dictation.Options{
		Model:             "test-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitFinal,
		AudioBufferChunks: 8,
		StartTimeout:      time.Second,
		FinishTimeout:     time.Second,
	}, sink)
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	upstream.events <- asr.FinalSegment{Text: "partial text that must not be emitted"}
	time.Sleep(20 * time.Millisecond)

	sess.Commit()
	_, err = sess.Wait()
	if err == nil {
		t.Fatalf("expected error from Wait() on premature EOF, got nil")
	}
	if !errors.Is(err, asr.ErrUpstreamProtocol) {
		t.Errorf("Wait() err = %v, want errors.Is asr.ErrUpstreamProtocol", err)
	}
	if got := sink.snapshot(); len(got) != 0 {
		t.Errorf("Sink must receive NO partial text on EmitFinal failure, got %+v", got)
	}
}

func TestCancelDuringBackpressureAndPushAfterClose(t *testing.T) {
	upstream := newFakeStreamSession()
	upstream.blockWriteCh = make(chan struct{}) // block WriteAudio forever until Cancel

	streamer := &fakeStreamer{
		startFn: func(_ context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			return upstream, asr.StartMeta{Protocol: req.Protocol}, nil
		},
	}

	runner := dictation.NewRunner(streamer, defaultResolver())
	sink := &fakeSink{}

	sess, err := runner.Start(context.Background(), dictation.Options{
		Model:             "test-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitFinal,
		AudioBufferChunks: 1,
		StartTimeout:      time.Second,
		FinishTimeout:     time.Second,
	}, sink)
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	// Fill buffer so a subsequent PushAudio blocks on backpressure.
	_ = sess.PushAudio(context.Background(), asr.AudioChunk{Base64PCM: "a"})
	pushErrCh := make(chan error, 1)
	go func() {
		// Push chunks until one blocks or fails.
		for i := 0; i < 5; i++ {
			if err := sess.PushAudio(context.Background(), asr.AudioChunk{Base64PCM: "b"}); err != nil {
				pushErrCh <- err
				return
			}
		}
		pushErrCh <- nil
	}()

	time.Sleep(30 * time.Millisecond)
	sess.Cancel()
	sess.Cancel() // idempotent

	done := make(chan struct{})
	go func() {
		_, _ = sess.Wait()
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("Wait() did not unblock promptly after Cancel()")
	}

	select {
	case err := <-pushErrCh:
		if !errors.Is(err, dictation.ErrInputClosed) {
			t.Errorf("blocked PushAudio err = %v, want ErrInputClosed", err)
		}
	case <-time.After(time.Second):
		t.Fatal("PushAudio did not unblock promptly after Cancel()")
	}

	_, _, closed := upstream.recorded()
	if !closed {
		t.Errorf("expected upstream session to be closed after Cancel()")
	}

	if err := sess.PushAudio(context.Background(), asr.AudioChunk{Base64PCM: "after-cancel"}); !errors.Is(err, dictation.ErrInputClosed) {
		t.Errorf("PushAudio after Cancel err = %v, want ErrInputClosed", err)
	}
}

func TestPushAudioAfterCommitReturnsErrInputClosed(t *testing.T) {
	upstream := newFakeStreamSession()
	upstream.onFinish = func(context.Context) error {
		go upstream.finishNormally()
		return nil
	}

	streamer := &fakeStreamer{
		startFn: func(_ context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			return upstream, asr.StartMeta{Protocol: req.Protocol}, nil
		},
	}

	runner := dictation.NewRunner(streamer, defaultResolver())
	sess, err := runner.Start(context.Background(), dictation.Options{
		Model:             "test-model",
		Profile:           dictation.ProfileLemonade,
		EmitMode:          dictation.EmitFinal,
		AudioBufferChunks: 4,
		StartTimeout:      time.Second,
		FinishTimeout:     time.Second,
	}, &fakeSink{})
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	sess.Commit()
	sess.Commit() // idempotent

	if err := sess.PushAudio(context.Background(), asr.AudioChunk{Base64PCM: "late"}); !errors.Is(err, dictation.ErrInputClosed) {
		t.Errorf("PushAudio after Commit err = %v, want ErrInputClosed", err)
	}

	if _, err := sess.Wait(); err != nil {
		t.Fatalf("Wait failed: %v", err)
	}
}

func TestJoinSegments(t *testing.T) {
	cases := []struct {
		name     string
		segments []string
		want     string
	}{
		{
			name:     "empty slice",
			segments: nil,
			want:     "",
		},
		{
			name:     "empty segments skipped",
			segments: []string{"", "hello", "", "world", ""},
			want:     "hello world",
		},
		{
			name:     "CJK + CJK no space",
			segments: []string{"你好", "世界"},
			want:     "你好世界",
		},
		{
			name:     "EN + EN single space",
			segments: []string{"hello", "world"},
			want:     "hello world",
		},
		{
			name:     "digits + letters single space",
			segments: []string{"version 2", "beta"},
			want:     "version 2 beta",
		},
		{
			name:     "CJK + EN no extra space",
			segments: []string{"你好", "world"},
			want:     "你好world",
		},
		{
			name:     "EN + CJK no extra space",
			segments: []string{"hello", "世界"},
			want:     "hello世界",
		},
		{
			name:     "existing whitespace preserved",
			segments: []string{"hello ", " world"},
			want:     "hello  world",
		},
		{
			name:     "punctuation preserved without extra space",
			segments: []string{"hello,", "world!"},
			want:     "hello,world!",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := dictation.JoinSegments(tc.segments); got != tc.want {
				t.Errorf("JoinSegments(%q) = %q, want %q", tc.segments, got, tc.want)
			}
		})
	}
}
