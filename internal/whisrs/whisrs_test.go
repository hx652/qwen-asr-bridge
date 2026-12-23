package whisrs_test

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
	"qwen-asr-bridge/internal/dictation"
	"qwen-asr-bridge/internal/whisrs"
)

func testLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func httpToWS(httpURL string) string {
	return "ws" + strings.TrimPrefix(httpURL, "http")
}

func newTestConfig() *config.Config {
	cfg := config.Default()
	cfg.Server.APIKey = ""
	cfg.Streaming.DefaultEmitMode = "final"
	cfg.Streaming.AudioBufferChunks = 64
	cfg.Streaming.MaxConcurrent = 4
	cfg.Upstream.DialTimeout = 5 * time.Second
	cfg.Upstream.InitTimeout = 5 * time.Second
	cfg.Upstream.FinishTimeout = 5 * time.Second
	cfg.Upstream.BatchTimeout = 5 * time.Second
	cfg.Batch.MaxAudioBytes = 1024 * 1024
	cfg.Models = map[string]config.ModelConfig{
		"test-stream": {
			Protocol: asr.ProtocolRealtime,
			Entry:    asr.EntryStreaming,
		},
		"test-batch": {
			Protocol: asr.ProtocolNative,
			Entry:    asr.EntryBatch,
		},
	}
	return cfg
}

type fakeStreamer struct {
	startFn func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error)
}

func (f *fakeStreamer) StartStream(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
	return f.startFn(ctx, req)
}

type fakeSession struct {
	events    chan asr.StreamEvent
	errMu     sync.Mutex
	termErr   error
	closeOnce sync.Once
	closed    chan struct{}

	onAudio  func(chunk asr.AudioChunk)
	onFinish func()
}

func newFakeSession(onAudio func(asr.AudioChunk), onFinish func()) *fakeSession {
	return &fakeSession{
		events:   make(chan asr.StreamEvent, 16),
		closed:   make(chan struct{}),
		onAudio:  onAudio,
		onFinish: onFinish,
	}
}

func (s *fakeSession) WriteAudio(_ context.Context, chunk asr.AudioChunk) error {
	select {
	case <-s.closed:
		return asr.ErrSessionClosed
	default:
	}
	if s.onAudio != nil {
		s.onAudio(chunk)
	}
	return nil
}

func (s *fakeSession) FinishInput(_ context.Context) error {
	select {
	case <-s.closed:
		return asr.ErrSessionClosed
	default:
	}
	if s.onFinish != nil {
		s.onFinish()
	}
	return nil
}

func (s *fakeSession) Events() <-chan asr.StreamEvent { return s.events }

func (s *fakeSession) Err() error {
	s.errMu.Lock()
	defer s.errMu.Unlock()
	return s.termErr
}

func (s *fakeSession) finishNormal() {
	s.closeOnce.Do(func() {
		s.events <- asr.StreamFinished{}
		close(s.events)
		close(s.closed)
	})
}

func (s *fakeSession) Close() error {
	s.closeOnce.Do(func() {
		s.errMu.Lock()
		s.termErr = asr.ErrSessionClosed
		s.errMu.Unlock()
		close(s.events)
		close(s.closed)
	})
	return nil
}

type fakeBatch struct {
	fn func(ctx context.Context, req asr.BatchRequest) (asr.BatchResult, error)
}

func (b *fakeBatch) Transcribe(ctx context.Context, req asr.BatchRequest) (asr.BatchResult, error) {
	return b.fn(ctx, req)
}

func readWSJSON(t *testing.T, ctx context.Context, conn *websocket.Conn) map[string]any {
	t.Helper()
	_, data, err := conn.Read(ctx)
	if err != nil {
		t.Fatalf("ws Read: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatalf("invalid json from server %q: %v", string(data), err)
	}
	return m
}

func writeWSJSON(t *testing.T, ctx context.Context, conn *websocket.Conn, v any) {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if err := conn.Write(ctx, websocket.MessageText, data); err != nil {
		t.Fatalf("ws Write: %v", err)
	}
}

func postMultipartBatch(t *testing.T, url, authToken, model string, audio []byte) *http.Response {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	if model != "" {
		if err := mw.WriteField("model", model); err != nil {
			t.Fatalf("WriteField model: %v", err)
		}
	}
	fw, err := mw.CreateFormFile("file", "audio.wav")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	if _, err := fw.Write(audio); err != nil {
		t.Fatalf("write audio: %v", err)
	}
	if err := mw.Close(); err != nil {
		t.Fatalf("close multipart: %v", err)
	}

	req, err := http.NewRequest(http.MethodPost, url, &body)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	if authToken != "" {
		req.Header.Set("Authorization", "Bearer "+authToken)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	return resp
}

func TestHealthz_NoAuthRequired(t *testing.T) {
	t.Parallel()
	cfg := newTestConfig()
	cfg.Server.APIKey = "secret-key"

	h := whisrs.NewHandler(cfg, dictation.NewRunner(&fakeStreamer{}, cfg), &fakeBatch{}, testLogger())
	srv := httptest.NewServer(h)
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}
	var body map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if body["status"] != "ok" {
		t.Fatalf("expected status=ok, got %#v", body)
	}
}

func TestAuth_RejectsBeforeWSUpgradeAndBatch(t *testing.T) {
	t.Parallel()
	cfg := newTestConfig()
	cfg.Server.APIKey = "secret-token"

	streamer := &fakeStreamer{
		startFn: func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			var fs *fakeSession
			fs = newFakeSession(nil, func() { go fs.finishNormal() })
			return fs, asr.StartMeta{Protocol: req.Protocol}, nil
		},
	}
	batch := &fakeBatch{
		fn: func(ctx context.Context, req asr.BatchRequest) (asr.BatchResult, error) {
			return asr.BatchResult{Text: "ok"}, nil
		},
	}

	h := whisrs.NewHandler(cfg, dictation.NewRunner(streamer, cfg), batch, testLogger())
	srv := httptest.NewServer(h)
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Missing token on WS -> 401 before upgrade.
	_, resp, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime", nil)
	if err == nil {
		t.Fatalf("expected WS dial error without token")
	}
	if resp == nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected HTTP 401 before WS upgrade, got resp=%v err=%v", resp, err)
	}

	// Wrong token on WS -> 401 before upgrade.
	_, resp, err = websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime", &websocket.DialOptions{
		HTTPHeader: http.Header{"Authorization": {"Bearer wrong-token"}},
	})
	if err == nil {
		t.Fatalf("expected WS dial error with wrong token")
	}
	if resp == nil || resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected HTTP 401 before WS upgrade, got resp=%v err=%v", resp, err)
	}

	// Valid token on WS succeeds.
	conn, resp, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime", &websocket.DialOptions{
		HTTPHeader: http.Header{"Authorization": {"Bearer secret-token"}},
	})
	if err != nil {
		t.Fatalf("expected WS dial with valid token to succeed, got resp=%v err=%v", resp, err)
	}
	conn.Close(websocket.StatusNormalClosure, "")

	// Missing / wrong token on batch POST -> 401.
	bResp := postMultipartBatch(t, srv.URL+"/v1/transcriptions", "", "test-batch", []byte("wav"))
	bResp.Body.Close()
	if bResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for missing token on batch POST, got %d", bResp.StatusCode)
	}
	bResp = postMultipartBatch(t, srv.URL+"/v1/transcriptions", "wrong", "test-batch", []byte("wav"))
	bResp.Body.Close()
	if bResp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for wrong token on batch POST, got %d", bResp.StatusCode)
	}

	// Valid token on batch POST -> 200.
	bResp = postMultipartBatch(t, srv.URL+"/v1/transcriptions", "secret-token", "test-batch", []byte("wav"))
	bResp.Body.Close()
	if bResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 for valid token on batch POST, got %d", bResp.StatusCode)
	}
}

func TestUnsafeRouteQuery_RejectedWith400BeforeUpgrade(t *testing.T) {
	t.Parallel()
	cfg := newTestConfig()
	h := whisrs.NewHandler(cfg, dictation.NewRunner(&fakeStreamer{}, cfg), &fakeBatch{}, testLogger())
	srv := httptest.NewServer(h)
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	for _, path := range []string{
		"/v1/realtime?profile=lemonade&emit=sentence",
		"/v1/realtime/lemonade?emit=sentence",
	} {
		t.Run(path, func(t *testing.T) {
			_, resp, err := websocket.Dial(ctx, httpToWS(srv.URL)+path, nil)
			if err == nil {
				t.Fatalf("expected HTTP 400 before WS upgrade for %s", path)
			}
			if resp == nil || resp.StatusCode != http.StatusBadRequest {
				t.Fatalf("expected HTTP 400 for %s, got resp=%v err=%v", path, resp, err)
			}
		})
	}
}

func TestStreamingWS_LemonadeFinal(t *testing.T) {
	t.Parallel()

	t.Run("merged_text", func(t *testing.T) {
		t.Parallel()
		cfg := newTestConfig()
		streamer := &fakeStreamer{
			startFn: func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
				var fs *fakeSession
				fs = newFakeSession(nil, func() {
					fs.events <- asr.FinalSegment{Text: "hello "}
					fs.events <- asr.FinalSegment{Text: "world"}
					fs.finishNormal()
				})
				return fs, asr.StartMeta{Protocol: req.Protocol}, nil
			},
		}
		h := whisrs.NewHandler(cfg, dictation.NewRunner(streamer, cfg), &fakeBatch{}, testLogger())
		srv := httptest.NewServer(h)
		defer srv.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		conn, _, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime/lemonade", nil)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer conn.Close(websocket.StatusNormalClosure, "")

		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "session.update",
			"session": map[string]any{
				"model": "test-stream",
			},
		})
		if ack := readWSJSON(t, ctx, conn); ack["type"] != "session.updated" {
			t.Fatalf("expected session.updated after session.update, got %#v", ack)
		}
		writeWSJSON(t, ctx, conn, map[string]any{
			"type":  "input_audio_buffer.append",
			"audio": "AAAA",
		})
		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "input_audio_buffer.commit",
		})

		msg := readWSJSON(t, ctx, conn)
		if msg["type"] != "conversation.item.input_audio_transcription.completed" {
			t.Fatalf("expected completed event, got %#v", msg)
		}
		if got, _ := msg["transcript"].(string); got != "hello world" {
			t.Fatalf("expected merged transcript %q, got %#v", "hello world", msg)
		}
	})

	t.Run("silence_cleared", func(t *testing.T) {
		t.Parallel()
		cfg := newTestConfig()
		streamer := &fakeStreamer{
			startFn: func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
				var fs *fakeSession
				fs = newFakeSession(nil, func() {
					fs.finishNormal()
				})
				return fs, asr.StartMeta{Protocol: req.Protocol}, nil
			},
		}
		h := whisrs.NewHandler(cfg, dictation.NewRunner(streamer, cfg), &fakeBatch{}, testLogger())
		srv := httptest.NewServer(h)
		defer srv.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		conn, _, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime/lemonade", nil)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer conn.Close(websocket.StatusNormalClosure, "")

		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "session.update",
			"session": map[string]any{
				"model": "test-stream",
			},
		})
		if ack := readWSJSON(t, ctx, conn); ack["type"] != "session.updated" {
			t.Fatalf("expected session.updated after session.update, got %#v", ack)
		}
		writeWSJSON(t, ctx, conn, map[string]any{
			"type":  "input_audio_buffer.append",
			"audio": "AAAA",
		})
		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "input_audio_buffer.commit",
		})

		msg := readWSJSON(t, ctx, conn)
		if msg["type"] != "input_audio_buffer.cleared" {
			t.Fatalf("expected input_audio_buffer.cleared for silence, got %#v", msg)
		}
	})
}

func TestStreamingWS_LlamaCppSentence(t *testing.T) {
	t.Parallel()

	t.Run("deltas_and_empty_completed", func(t *testing.T) {
		t.Parallel()
		cfg := newTestConfig()
		streamer := &fakeStreamer{
			startFn: func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
				var fs *fakeSession
				fs = newFakeSession(func(_ asr.AudioChunk) {
					fs.events <- asr.FinalSegment{Text: "first sentence."}
				}, func() {
					fs.events <- asr.FinalSegment{Text: "second sentence."}
					fs.finishNormal()
				})
				return fs, asr.StartMeta{Protocol: req.Protocol}, nil
			},
		}
		h := whisrs.NewHandler(cfg, dictation.NewRunner(streamer, cfg), &fakeBatch{}, testLogger())
		srv := httptest.NewServer(h)
		defer srv.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		conn, _, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime/llamacpp", nil)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer conn.Close(websocket.StatusNormalClosure, "")

		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "session.update",
			"session": map[string]any{
				"model": "test-stream",
			},
		})
		if ack := readWSJSON(t, ctx, conn); ack["type"] != "session.updated" {
			t.Fatalf("expected session.updated after session.update, got %#v", ack)
		}
		writeWSJSON(t, ctx, conn, map[string]any{
			"type":  "input_audio_buffer.append",
			"audio": "AAAA",
		})

		// First delta arrives during recording before commit.
		msg1 := readWSJSON(t, ctx, conn)
		if msg1["type"] != "conversation.item.input_audio_transcription.delta" || msg1["delta"] != "first sentence." {
			t.Fatalf("expected first delta during recording, got %#v", msg1)
		}

		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "input_audio_buffer.commit",
		})

		// Collect remaining messages until completed.
		var gotDeltas []string
		var gotCompleted map[string]any
		for gotCompleted == nil {
			m := readWSJSON(t, ctx, conn)
			switch m["type"] {
			case "conversation.item.input_audio_transcription.delta":
				s, _ := m["delta"].(string)
				gotDeltas = append(gotDeltas, s)
			case "conversation.item.input_audio_transcription.completed":
				gotCompleted = m
			default:
				t.Fatalf("unexpected message: %#v", m)
			}
		}

		if len(gotDeltas) != 1 || gotDeltas[0] != "second sentence." {
			t.Fatalf("expected trailing delta [\"second sentence.\"], got %#v", gotDeltas)
		}
		if tr, _ := gotCompleted["transcript"].(string); tr != "" {
			t.Fatalf("expected empty transcript on llamacpp completed, got %#v", gotCompleted)
		}
	})

	t.Run("silence_empty_completed", func(t *testing.T) {
		t.Parallel()
		cfg := newTestConfig()
		streamer := &fakeStreamer{
			startFn: func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
				var fs *fakeSession
				fs = newFakeSession(nil, func() {
					fs.finishNormal()
				})
				return fs, asr.StartMeta{Protocol: req.Protocol}, nil
			},
		}
		h := whisrs.NewHandler(cfg, dictation.NewRunner(streamer, cfg), &fakeBatch{}, testLogger())
		srv := httptest.NewServer(h)
		defer srv.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		conn, _, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime/llamacpp", nil)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer conn.Close(websocket.StatusNormalClosure, "")

		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "session.update",
			"session": map[string]any{
				"model": "test-stream",
			},
		})
		if ack := readWSJSON(t, ctx, conn); ack["type"] != "session.updated" {
			t.Fatalf("expected session.updated after session.update, got %#v", ack)
		}
		writeWSJSON(t, ctx, conn, map[string]any{
			"type": "input_audio_buffer.commit",
		})

		msg := readWSJSON(t, ctx, conn)
		if msg["type"] != "conversation.item.input_audio_transcription.completed" {
			t.Fatalf("expected completed event for silence, got %#v", msg)
		}
		if tr, _ := msg["transcript"].(string); tr != "" {
			t.Fatalf("expected empty transcript for silence, got %#v", msg)
		}
	})
}

func TestConcurrencyCap_SecondWSGets503(t *testing.T) {
	t.Parallel()
	cfg := newTestConfig()
	cfg.Streaming.MaxConcurrent = 1

	streamer := &fakeStreamer{
		startFn: func(ctx context.Context, req asr.StreamParams) (asr.StreamSession, asr.StartMeta, error) {
			var fs *fakeSession
			fs = newFakeSession(nil, func() { fs.finishNormal() })
			return fs, asr.StartMeta{Protocol: req.Protocol}, nil
		},
	}
	h := whisrs.NewHandler(cfg, dictation.NewRunner(streamer, cfg), &fakeBatch{}, testLogger())
	srv := httptest.NewServer(h)
	defer srv.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	conn1, _, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime", nil)
	if err != nil {
		t.Fatalf("first WS dial failed: %v", err)
	}
	defer conn1.Close(websocket.StatusNormalClosure, "")

	_, resp, err := websocket.Dial(ctx, httpToWS(srv.URL)+"/v1/realtime", nil)
	if err == nil {
		t.Fatalf("expected second WS dial to fail with 503")
	}
	if resp == nil || resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected HTTP 503 when MaxConcurrent=1 reached, got resp=%v err=%v", resp, err)
	}
}

func TestBatchEndpoints_SuccessOversizedAndErrorMappings(t *testing.T) {
	t.Parallel()

	for _, path := range []string{"/v1/transcriptions", "/transcribe/"} {
		path := path
		t.Run("success_"+path, func(t *testing.T) {
			t.Parallel()
			cfg := newTestConfig()
			batch := &fakeBatch{
				fn: func(ctx context.Context, req asr.BatchRequest) (asr.BatchResult, error) {
					if req.Model != "test-batch" {
						t.Errorf("expected model test-batch, got %q", req.Model)
					}
					return asr.BatchResult{Text: "batch hello"}, nil
				},
			}
			h := whisrs.NewHandler(cfg, dictation.NewRunner(&fakeStreamer{}, cfg), batch, testLogger())
			srv := httptest.NewServer(h)
			defer srv.Close()

			resp := postMultipartBatch(t, srv.URL+path, "", "test-batch", []byte("wav-bytes"))
			defer resp.Body.Close()

			if resp.StatusCode != http.StatusOK {
				t.Fatalf("expected 200 on %s, got %d", path, resp.StatusCode)
			}
			var body map[string]any
			if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
				t.Fatalf("decode: %v", err)
			}
			if body["text"] != "batch hello" {
				t.Fatalf("expected text=batch hello, got %#v", body)
			}
		})
	}

	t.Run("oversized_413", func(t *testing.T) {
		t.Parallel()
		cfg := newTestConfig()
		cfg.Batch.MaxAudioBytes = 16
		h := whisrs.NewHandler(cfg, dictation.NewRunner(&fakeStreamer{}, cfg), &fakeBatch{}, testLogger())
		srv := httptest.NewServer(h)
		defer srv.Close()

		resp := postMultipartBatch(t, srv.URL+"/v1/transcriptions", "", "test-batch", bytes.Repeat([]byte("a"), 64))
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusRequestEntityTooLarge {
			t.Fatalf("expected 413 for oversized upload, got %d", resp.StatusCode)
		}
	})

	errCases := []struct {
		name       string
		batchErr   error
		wantStatus int
	}{
		{name: "unknown_model_400", batchErr: asr.ErrUnknownModel, wantStatus: http.StatusBadRequest},
		{name: "rate_limit_429", batchErr: asr.ErrUpstreamRateLimit, wantStatus: http.StatusTooManyRequests},
		{name: "unavailable_503", batchErr: asr.ErrUpstreamUnavailable, wantStatus: http.StatusServiceUnavailable},
		{name: "upstream_auth_502", batchErr: asr.ErrUpstreamAuth, wantStatus: http.StatusBadGateway},
		{name: "protocol_502", batchErr: asr.ErrUpstreamProtocol, wantStatus: http.StatusBadGateway},
		{name: "deadline_504", batchErr: context.DeadlineExceeded, wantStatus: http.StatusGatewayTimeout},
	}

	for _, tc := range errCases {
		tc := tc
		t.Run("err_"+tc.name, func(t *testing.T) {
			t.Parallel()
			cfg := newTestConfig()
			batch := &fakeBatch{
				fn: func(ctx context.Context, req asr.BatchRequest) (asr.BatchResult, error) {
					return asr.BatchResult{}, tc.batchErr
				},
			}
			h := whisrs.NewHandler(cfg, dictation.NewRunner(&fakeStreamer{}, cfg), batch, testLogger())
			srv := httptest.NewServer(h)
			defer srv.Close()

			resp := postMultipartBatch(t, srv.URL+"/v1/transcriptions", "", "test-batch", []byte("wav-bytes"))
			defer resp.Body.Close()

			if resp.StatusCode != tc.wantStatus {
				t.Fatalf("expected HTTP %d for %v, got %d", tc.wantStatus, tc.batchErr, resp.StatusCode)
			}
		})
	}
}
