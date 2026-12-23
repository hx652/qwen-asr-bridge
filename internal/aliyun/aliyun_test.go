package aliyun_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"qwen-asr-bridge/internal/aliyun"
	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
)

func testLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func httpToWS(httpURL string) string {
	return "ws" + strings.TrimPrefix(httpURL, "http")
}

func newTestConfig(serverURL string) *config.Config {
	cfg := config.Default()
	cfg.Upstream.BaseHTTP = serverURL
	cfg.Upstream.BaseWS = httpToWS(serverURL)
	cfg.Upstream.APIKey = "test-api-key"
	cfg.Upstream.DialTimeout = 5 * time.Second
	cfg.Upstream.InitTimeout = 5 * time.Second
	cfg.Upstream.FinishTimeout = 5 * time.Second
	cfg.Upstream.BatchTimeout = 5 * time.Second
	cfg.Prewarm.Mode = config.PrewarmOff
	cfg.Models = map[string]config.ModelConfig{
		"test-realtime": {
			Protocol: asr.ProtocolRealtime,
			Entry:    asr.EntryStreaming,
		},
		"test-inference": {
			Protocol: asr.ProtocolInference,
			Entry:    asr.EntryStreaming,
		},
		"test-native": {
			Protocol: asr.ProtocolNative,
			Entry:    asr.EntryBatch,
		},
		"test-compat": {
			Protocol: asr.ProtocolCompat,
			Entry:    asr.EntryBatch,
		},
	}
	return cfg
}

func readAllEvents(t *testing.T, sess asr.StreamSession, timeout time.Duration) []asr.StreamEvent {
	t.Helper()
	var events []asr.StreamEvent
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	for {
		select {
		case ev, ok := <-sess.Events():
			if !ok {
				return events
			}
			events = append(events, ev)
		case <-timer.C:
			t.Fatalf("timed out waiting for Events() to close; got %d events: %#v", len(events), events)
		}
	}
}

func TestRealtimeWS_ServerVAD_And_Manual(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name          string
		turnDetection asr.TurnDetectionMode
		corpusText    string
		checkTD       func(t *testing.T, raw map[string]any)
	}{
		{
			name:          "server_vad",
			turnDetection: asr.TurnDetectionServerVAD,
			corpusText:    "Qwen Antigravity",
			checkTD: func(t *testing.T, session map[string]any) {
				t.Helper()
				td, ok := session["turn_detection"].(map[string]any)
				if !ok {
					t.Fatalf("expected turn_detection object for server_vad, got %#v", session["turn_detection"])
				}
				if td["type"] != "server_vad" {
					t.Fatalf("expected turn_detection.type=server_vad, got %#v", td["type"])
				}
			},
		},
		{
			name:          "manual_explicit_null",
			turnDetection: asr.TurnDetectionManual,
			corpusText:    "DashScope",
			checkTD: func(t *testing.T, session map[string]any) {
				t.Helper()
				val, exists := session["turn_detection"]
				if !exists {
					t.Fatalf("expected turn_detection key to be explicitly present as null, got session=%#v", session)
				}
				if val != nil {
					t.Fatalf("expected turn_detection to be JSON null for TurnDetectionManual, got %#v", val)
				}
			},
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			pcmBase64 := base64.StdEncoding.EncodeToString([]byte{1, 2, 3, 4, 5, 6, 7, 8})
			var (
				gotAuth       string
				gotBeta       string
				gotUpdate     map[string]any
				gotAudio      string
				sawCommit     bool
				sawFinish     bool
				mu            sync.Mutex
			)

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				gotAuth = r.Header.Get("Authorization")
				gotBeta = r.Header.Get("OpenAI-Beta")
				mu.Unlock()

				conn, err := websocket.Accept(w, r, nil)
				if err != nil {
					return
				}
				defer conn.Close(websocket.StatusNormalClosure, "")

				ctx := r.Context()
				for {
					_, data, err := conn.Read(ctx)
					if err != nil {
						return
					}
					var msg map[string]any
					if err := json.Unmarshal(data, &msg); err != nil {
						t.Errorf("invalid json from client: %v", err)
						return
					}
					msgType, _ := msg["type"].(string)
					switch msgType {
					case "session.update":
						mu.Lock()
						gotUpdate = msg
						mu.Unlock()
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
					case "input_audio_buffer.append":
						mu.Lock()
						gotAudio, _ = msg["audio"].(string)
						mu.Unlock()
					case "input_audio_buffer.commit":
						mu.Lock()
						sawCommit = true
						mu.Unlock()
					case "session.finish":
						mu.Lock()
						sawFinish = true
						mu.Unlock()
						// Send a completed event with explicit null item_id.
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":null,"transcript":"hello realtime"}`))
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.finished"}`))
						return
					}
				}
			}))
			defer srv.Close()

			cfg := newTestConfig(srv.URL)
			client, err := aliyun.NewClient(cfg, testLogger())
			if err != nil {
				t.Fatalf("NewClient: %v", err)
			}
			defer client.Close()

			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()

			sess, meta, err := client.StartStream(ctx, asr.StreamParams{
				Model:         "test-realtime",
				Protocol:      asr.ProtocolRealtime,
				TurnDetection: tc.turnDetection,
				CorpusText:    tc.corpusText,
			})
			if err != nil {
				t.Fatalf("StartStream: %v", err)
			}
			defer sess.Close()

			if meta.Protocol != asr.ProtocolRealtime {
				t.Fatalf("expected protocol %q, got %q", asr.ProtocolRealtime, meta.Protocol)
			}

			if err := sess.WriteAudio(ctx, asr.AudioChunk{Base64PCM: pcmBase64}); err != nil {
				t.Fatalf("WriteAudio: %v", err)
			}
			if err := sess.FinishInput(ctx); err != nil {
				t.Fatalf("FinishInput: %v", err)
			}

			events := readAllEvents(t, sess, 5*time.Second)
			if err := sess.Err(); err != nil {
				t.Fatalf("expected nil Err() after normal completion, got %v", err)
			}

			if len(events) != 2 {
				t.Fatalf("expected [FinalSegment, StreamFinished], got %#v", events)
			}
			fs, ok := events[0].(asr.FinalSegment)
			if !ok || fs.Text != "hello realtime" {
				t.Fatalf("expected FinalSegment{Text: \"hello realtime\"}, got %#v", events[0])
			}
			if _, ok := events[1].(asr.StreamFinished); !ok {
				t.Fatalf("expected StreamFinished as final event, got %#v", events[1])
			}

			mu.Lock()
			defer mu.Unlock()
			if gotAuth != "Bearer test-api-key" {
				t.Fatalf("expected Authorization Bearer header, got %q", gotAuth)
			}
			if gotBeta != "realtime=v1" {
				t.Fatalf("expected OpenAI-Beta: realtime=v1, got %q", gotBeta)
			}
			if gotAudio != pcmBase64 {
				t.Fatalf("expected exact base64 pass-through %q, got %q", pcmBase64, gotAudio)
			}
			if sawCommit {
				t.Fatalf("unexpected input_audio_buffer.commit sent on realtime FinishInput")
			}
			if !sawFinish {
				t.Fatalf("expected session.finish sent on realtime FinishInput")
			}
			if gotUpdate == nil {
				t.Fatalf("expected session.update frame")
			}
			sessionObj, ok := gotUpdate["session"].(map[string]any)
			if !ok {
				t.Fatalf("expected session object in session.update, got %#v", gotUpdate)
			}
			tc.checkTD(t, sessionObj)
			iat, ok := sessionObj["input_audio_transcription"].(map[string]any)
			if !ok {
				t.Fatalf("expected input_audio_transcription object, got %#v", sessionObj)
			}
			corpus, ok := iat["corpus"].(map[string]any)
			if !ok || corpus["text"] != tc.corpusText {
				t.Fatalf("expected corpus.text=%q, got %#v", tc.corpusText, iat["corpus"])
			}
		})
	}
}

func TestInferenceWS_FullLifecycle(t *testing.T) {
	t.Parallel()

	rawPCM := []byte{0x10, 0x20, 0x30, 0x40, 0x50, 0x60}
	pcmBase64 := base64.StdEncoding.EncodeToString(rawPCM)

	var (
		gotAuth       string
		sawRunTask    bool
		gotBinaryPCM  []byte
		sawFinishTask bool
		mu            sync.Mutex
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		gotAuth = r.Header.Get("Authorization")
		mu.Unlock()

		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "")

		ctx := r.Context()
		for {
			msgType, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			if msgType == websocket.MessageBinary {
				mu.Lock()
				gotBinaryPCM = append([]byte(nil), data...)
				mu.Unlock()
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"header":{"event":"result-generated"},"payload":{"output":{"sentence":{"text":"partial hi","sentence_end":false}}}}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"header":{"event":"result-generated"},"payload":{"output":{"sentence":{"text":"final hi","sentence_end":true}}}}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"header":{"event":"result-generated"},"payload":{"output":{"sentence":{"text":"","sentence_end":true}}}}`))
				continue
			}

			var msg struct {
				Header struct {
					Action string `json:"action"`
					TaskID string `json:"task_id"`
				} `json:"header"`
			}
			if err := json.Unmarshal(data, &msg); err != nil {
				t.Errorf("invalid json from client: %v", err)
				return
			}
			switch msg.Header.Action {
			case "run-task":
				mu.Lock()
				sawRunTask = true
				mu.Unlock()
				resp, _ := json.Marshal(map[string]any{
					"header": map[string]any{
						"event":   "task-started",
						"task_id": msg.Header.TaskID,
					},
				})
				_ = conn.Write(ctx, websocket.MessageText, resp)
			case "finish-task":
				mu.Lock()
				sawFinishTask = true
				mu.Unlock()
				resp, _ := json.Marshal(map[string]any{
					"header": map[string]any{
						"event":   "task-finished",
						"task_id": msg.Header.TaskID,
					},
				})
				_ = conn.Write(ctx, websocket.MessageText, resp)
				return
			}
		}
	}))
	defer srv.Close()

	cfg := newTestConfig(srv.URL)
	client, err := aliyun.NewClient(cfg, testLogger())
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	sess, meta, err := client.StartStream(ctx, asr.StreamParams{
		Model:    "test-inference",
		Protocol: asr.ProtocolInference,
	})
	if err != nil {
		t.Fatalf("StartStream: %v", err)
	}
	defer sess.Close()

	if meta.Protocol != asr.ProtocolInference {
		t.Fatalf("expected protocol %q, got %q", asr.ProtocolInference, meta.Protocol)
	}

	if err := sess.WriteAudio(ctx, asr.AudioChunk{Base64PCM: pcmBase64}); err != nil {
		t.Fatalf("WriteAudio: %v", err)
	}
	if err := sess.FinishInput(ctx); err != nil {
		t.Fatalf("FinishInput: %v", err)
	}

	events := readAllEvents(t, sess, 5*time.Second)
	if err := sess.Err(); err != nil {
		t.Fatalf("expected nil Err() after normal completion, got %v", err)
	}

	var partials []string
	var finals []string
	var sawFinished bool
	for i, ev := range events {
		switch e := ev.(type) {
		case asr.PartialSegment:
			partials = append(partials, e.Text)
		case asr.FinalSegment:
			finals = append(finals, e.Text)
		case asr.StreamFinished:
			if i != len(events)-1 {
				t.Fatalf("StreamFinished must be the last event, got index %d of %d", i, len(events))
			}
			sawFinished = true
		default:
			t.Fatalf("unexpected event type: %T", ev)
		}
	}

	if !sawFinished {
		t.Fatalf("expected StreamFinished before Events() close, got %#v", events)
	}
	if len(partials) != 1 || partials[0] != "partial hi" {
		t.Fatalf("expected partial [\"partial hi\"], got %#v", partials)
	}
	// Empty final sentence may be emitted as "" or ignored per StreamEvent contract;
	// verify at least "final hi" is present and no unexpected non-empty finals exist.
	var nonEmptyFinals []string
	for _, f := range finals {
		if f != "" {
			nonEmptyFinals = append(nonEmptyFinals, f)
		}
	}
	if len(nonEmptyFinals) != 1 || nonEmptyFinals[0] != "final hi" {
		t.Fatalf("expected non-empty final [\"final hi\"], got finals=%#v", finals)
	}

	mu.Lock()
	defer mu.Unlock()
	if gotAuth != "Bearer test-api-key" {
		t.Fatalf("expected Authorization Bearer header, got %q", gotAuth)
	}
	if !sawRunTask {
		t.Fatalf("expected run-task frame")
	}
	if !bytes.Equal(gotBinaryPCM, rawPCM) {
		t.Fatalf("expected binary PCM %x, got %x", rawPCM, gotBinaryPCM)
	}
	if !sawFinishTask {
		t.Fatalf("expected finish-task frame")
	}
}

func TestStartStream_CancelStartCtxDoesNotKillSession(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "")
		ctx := r.Context()
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			_ = json.Unmarshal(data, &msg)
			switch msg["type"] {
			case "session.update":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
			case "session.finish":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"1","transcript":"still alive"}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.finished"}`))
				return
			}
		}
	}))
	defer srv.Close()

	cfg := newTestConfig(srv.URL)
	client, err := aliyun.NewClient(cfg, testLogger())
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Close()

	startCtx, cancelStart := context.WithTimeout(context.Background(), 5*time.Second)
	sess, _, err := client.StartStream(startCtx, asr.StreamParams{
		Model:    "test-realtime",
		Protocol: asr.ProtocolRealtime,
	})
	if err != nil {
		cancelStart()
		t.Fatalf("StartStream: %v", err)
	}
	defer sess.Close()

	// Cancel startCtx immediately after StartStream returns.
	cancelStart()

	opCtx, cancelOp := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancelOp()

	pcm := base64.StdEncoding.EncodeToString([]byte{0, 1, 2, 3})
	if err := sess.WriteAudio(opCtx, asr.AudioChunk{Base64PCM: pcm}); err != nil {
		t.Fatalf("WriteAudio after startCtx canceled failed: %v", err)
	}
	if err := sess.FinishInput(opCtx); err != nil {
		t.Fatalf("FinishInput after startCtx canceled failed: %v", err)
	}

	events := readAllEvents(t, sess, 5*time.Second)
	if err := sess.Err(); err != nil {
		t.Fatalf("expected nil Err(), got %v", err)
	}
	if len(events) != 2 {
		t.Fatalf("expected 2 events, got %#v", events)
	}
	if fs, ok := events[0].(asr.FinalSegment); !ok || fs.Text != "still alive" {
		t.Fatalf("expected FinalSegment \"still alive\", got %#v", events[0])
	}
	if _, ok := events[1].(asr.StreamFinished); !ok {
		t.Fatalf("expected StreamFinished, got %#v", events[1])
	}
}

func TestSessionClose_And_ClientClose(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "")
		ctx := r.Context()
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			_ = json.Unmarshal(data, &msg)
			if msg["type"] == "session.update" {
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
			}
		}
	}))
	defer srv.Close()

	cfg := newTestConfig(srv.URL)
	client, err := aliyun.NewClient(cfg, testLogger())
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	sess, _, err := client.StartStream(ctx, asr.StreamParams{
		Model:    "test-realtime",
		Protocol: asr.ProtocolRealtime,
	})
	if err != nil {
		t.Fatalf("StartStream: %v", err)
	}

	// Close without anyone reading Events(); Close must return promptly and be idempotent.
	closeDone := make(chan struct{})
	go func() {
		defer close(closeDone)
		if err := sess.Close(); err != nil {
			t.Errorf("first Close: %v", err)
		}
		if err := sess.Close(); err != nil {
			t.Errorf("second Close: %v", err)
		}
	}()

	select {
	case <-closeDone:
	case <-time.After(3 * time.Second):
		t.Fatalf("sess.Close() blocked when nobody was reading Events()")
	}

	// Events() must be closed without StreamFinished.
	events := readAllEvents(t, sess, 3*time.Second)
	for _, ev := range events {
		if _, ok := ev.(asr.StreamFinished); ok {
			t.Fatalf("unexpected StreamFinished after Close()")
		}
	}
	if !errors.Is(sess.Err(), asr.ErrSessionClosed) {
		t.Fatalf("expected ErrSessionClosed after Close(), got %v", sess.Err())
	}
	if err := sess.WriteAudio(ctx, asr.AudioChunk{Base64PCM: "AAAA"}); !errors.Is(err, asr.ErrSessionClosed) {
		t.Fatalf("expected ErrSessionClosed on WriteAudio after Close(), got %v", err)
	}

	// Client.Close() must cause subsequent StartStream and Transcribe to return ErrClientClosed.
	if err := client.Close(); err != nil {
		t.Fatalf("client.Close: %v", err)
	}
	if _, _, err := client.StartStream(ctx, asr.StreamParams{
		Model:    "test-realtime",
		Protocol: asr.ProtocolRealtime,
	}); !errors.Is(err, asr.ErrClientClosed) {
		t.Fatalf("expected ErrClientClosed from StartStream after client.Close, got %v", err)
	}
	if _, err := client.Transcribe(ctx, asr.BatchRequest{
		Model:    "test-native",
		Audio:    []byte("abc"),
		Filename: "a.wav",
	}); !errors.Is(err, asr.ErrClientClosed) {
		t.Fatalf("expected ErrClientClosed from Transcribe after client.Close, got %v", err)
	}
}

func TestPrewarmFixed_Hit_And_DeadStandbyFallback(t *testing.T) {
	t.Parallel()

	var (
		connCount atomic.Int32
		firstConn = make(chan *websocket.Conn, 1)
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := connCount.Add(1)
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		if n == 1 {
			select {
			case firstConn <- conn:
			default:
			}
		}
		defer conn.Close(websocket.StatusNormalClosure, "")
		ctx := r.Context()
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			_ = json.Unmarshal(data, &msg)
			switch msg["type"] {
			case "session.update":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
			case "session.finish":
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"1","transcript":"prewarm ok"}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.finished"}`))
				return
			}
		}
	}))
	defer srv.Close()

	t.Run("hit", func(t *testing.T) {
		connCount.Store(0)
		// Drain firstConn channel if populated.
		select {
		case <-firstConn:
		default:
		}

		cfg := newTestConfig(srv.URL)
		cfg.Prewarm.Mode = config.PrewarmFixed
		cfg.Prewarm.Model = "test-realtime"
		cfg.Prewarm.IdleTTL = 30 * time.Second
		cfg.Prewarm.PingInterval = 15 * time.Second

		client, err := aliyun.NewClient(cfg, testLogger())
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		defer client.Close()

		// Wait for standby connection to be established by prewarmer.
		select {
		case <-firstConn:
		case <-time.After(3 * time.Second):
			t.Fatalf("timed out waiting for prewarm standby connection")
		}
		// Give client a brief moment to store the standby connection into the slot.
		time.Sleep(100 * time.Millisecond)

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		sess, meta, err := client.StartStream(ctx, asr.StreamParams{
			Model:    "test-realtime",
			Protocol: asr.ProtocolRealtime,
		})
		if err != nil {
			t.Fatalf("StartStream: %v", err)
		}
		defer sess.Close()

		if !meta.PrewarmHit {
			t.Fatalf("expected PrewarmHit=true on standby hit, got false")
		}
		if err := sess.FinishInput(ctx); err != nil {
			t.Fatalf("FinishInput: %v", err)
		}
		events := readAllEvents(t, sess, 5*time.Second)
		if err := sess.Err(); err != nil {
			t.Fatalf("unexpected Err(): %v", err)
		}
		if len(events) != 2 {
			t.Fatalf("expected 2 events, got %#v", events)
		}
	})

	t.Run("dead_standby_fallback", func(t *testing.T) {
		connCount.Store(0)
		select {
		case <-firstConn:
		default:
		}

		cfg := newTestConfig(srv.URL)
		cfg.Prewarm.Mode = config.PrewarmFixed
		cfg.Prewarm.Model = "test-realtime"
		cfg.Prewarm.IdleTTL = 30 * time.Second
		cfg.Prewarm.PingInterval = 15 * time.Second

		client, err := aliyun.NewClient(cfg, testLogger())
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		defer client.Close()

		var standby *websocket.Conn
		select {
		case standby = <-firstConn:
		case <-time.After(3 * time.Second):
			t.Fatalf("timed out waiting for prewarm standby connection")
		}
		time.Sleep(100 * time.Millisecond)

		// Kill the standby connection from the server side before claim.
		_ = standby.Close(websocket.StatusGoingAway, "server killed standby")
		time.Sleep(100 * time.Millisecond)

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		sess, meta, err := client.StartStream(ctx, asr.StreamParams{
			Model:    "test-realtime",
			Protocol: asr.ProtocolRealtime,
		})
		if err != nil {
			t.Fatalf("StartStream fallback failed: %v", err)
		}
		defer sess.Close()

		if meta.PrewarmHit {
			t.Fatalf("expected PrewarmHit=false after standby was killed, got true")
		}
		if err := sess.FinishInput(ctx); err != nil {
			t.Fatalf("FinishInput: %v", err)
		}
		events := readAllEvents(t, sess, 5*time.Second)
		if err := sess.Err(); err != nil {
			t.Fatalf("unexpected Err(): %v", err)
		}
		if len(events) != 2 {
			t.Fatalf("expected 2 events, got %#v", events)
		}
	})
}

func TestBatchHTTP_NativeAndCompat_AndErrorMappings(t *testing.T) {
	t.Parallel()

	t.Run("native_success", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if got := r.Header.Get("Authorization"); got != "Bearer test-api-key" {
				t.Errorf("expected Bearer auth, got %q", got)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"output":{"choices":[{"message":{"content":[{"text":"native transcript"}]}}]}}`))
		}))
		defer srv.Close()

		client, err := aliyun.NewClient(newTestConfig(srv.URL), testLogger())
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		defer client.Close()

		res, err := client.Transcribe(context.Background(), asr.BatchRequest{
			Model:       "test-native",
			Audio:       []byte("fake-wav-data"),
			Filename:    "test.wav",
			ContentType: "audio/wav",
		})
		if err != nil {
			t.Fatalf("Transcribe: %v", err)
		}
		if res.Text != "native transcript" {
			t.Fatalf("expected %q, got %q", "native transcript", res.Text)
		}
	})

	t.Run("native_no_words_silent_success", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"code":"InvalidParameter","message":"ASR_RESPONSE_HAVE_NO_WORDS: no speech detected"}`))
		}))
		defer srv.Close()

		client, err := aliyun.NewClient(newTestConfig(srv.URL), testLogger())
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		defer client.Close()

		res, err := client.Transcribe(context.Background(), asr.BatchRequest{
			Model:       "test-native",
			Audio:       []byte("silence"),
			Filename:    "silence.wav",
			ContentType: "audio/wav",
		})
		if err != nil {
			t.Fatalf("expected nil error for ASR_RESPONSE_HAVE_NO_WORDS, got %v", err)
		}
		if res.Text != "" {
			t.Fatalf("expected empty Text for ASR_RESPONSE_HAVE_NO_WORDS, got %q", res.Text)
		}
	})

	t.Run("compat_success", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if got := r.Header.Get("Authorization"); got != "Bearer test-api-key" {
				t.Errorf("expected Bearer auth, got %q", got)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"compat transcript"}}]}`))
		}))
		defer srv.Close()

		client, err := aliyun.NewClient(newTestConfig(srv.URL), testLogger())
		if err != nil {
			t.Fatalf("NewClient: %v", err)
		}
		defer client.Close()

		res, err := client.Transcribe(context.Background(), asr.BatchRequest{
			Model:       "test-compat",
			Audio:       []byte("fake-wav-data"),
			Filename:    "test.wav",
			ContentType: "audio/wav",
		})
		if err != nil {
			t.Fatalf("Transcribe: %v", err)
		}
		if res.Text != "compat transcript" {
			t.Fatalf("expected %q, got %q", "compat transcript", res.Text)
		}
	})

	errCases := []struct {
		name   string
		status int
		want   error
	}{
		{name: "401_auth", status: http.StatusUnauthorized, want: asr.ErrUpstreamAuth},
		{name: "429_rate_limit", status: http.StatusTooManyRequests, want: asr.ErrUpstreamRateLimit},
		{name: "503_unavailable", status: http.StatusServiceUnavailable, want: asr.ErrUpstreamUnavailable},
	}

	for _, tc := range errCases {
		tc := tc
		t.Run("error_"+tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(`{"message":"upstream failure"}`))
			}))
			defer srv.Close()

			client, err := aliyun.NewClient(newTestConfig(srv.URL), testLogger())
			if err != nil {
				t.Fatalf("NewClient: %v", err)
			}
			defer client.Close()

			_, err = client.Transcribe(context.Background(), asr.BatchRequest{
				Model:       "test-native",
				Audio:       []byte("fake-wav-data"),
				Filename:    "test.wav",
				ContentType: "audio/wav",
			})
			if !errors.Is(err, tc.want) {
				t.Fatalf("expected error %v for HTTP %d, got %v", tc.want, tc.status, err)
			}
		})
	}
}
