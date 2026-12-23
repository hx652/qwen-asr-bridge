package aliyun

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
)

const (
	maxWSMessageBytes = 4 << 20 // 4 MiB read limit for large transcript payloads
	maxStandbyFrames  = 16
	wsFrameBufSize    = 64
	eventBufSize      = 64
)

type clientState struct {
	cfg        *config.Config
	logger     *slog.Logger
	httpClient *http.Client
	prewarmer  *prewarmer

	mu      sync.Mutex
	closed  bool
	nextSeq uint64
}

// NewClient initializes a Client from an immutable Config snapshot.
// If prewarming is enabled, background standby maintenance starts asynchronously
// and never blocks startup or fails NewClient on transient network errors.
func NewClient(cfg *config.Config, logger *slog.Logger) (*Client, error) {
	// Input validation.
	if cfg == nil {
		return nil, fmt.Errorf("%w: nil config", asr.ErrInvalidConfig)
	}
	if logger == nil {
		logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	}

	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxIdleConns = 16
	transport.MaxIdleConnsPerHost = 16
	transport.IdleConnTimeout = 90 * time.Second

	httpClient := &http.Client{
		Transport: transport,
	}

	var pw *prewarmer
	if cfg.Prewarm.Mode != config.PrewarmOff && cfg.Prewarm.Mode != "" {
		var err error
		pw, err = newPrewarmer(cfg, logger)
		if err != nil {
			httpClient.CloseIdleConnections()
			return nil, err
		}
	}

	return &Client{
		state: &clientState{
			cfg:        cfg,
			logger:     logger,
			httpClient: httpClient,
			prewarmer:  pw,
		},
	}, nil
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
	st := c.state

	// Input validation and closed-client check.
	if req.Model == "" {
		return nil, asr.StartMeta{}, fmt.Errorf("%w: empty model", asr.ErrInvalidConfig)
	}
	switch req.Protocol {
	case asr.ProtocolRealtime, asr.ProtocolInference:
	case asr.ProtocolNative, asr.ProtocolCompat:
		return nil, asr.StartMeta{}, fmt.Errorf("%w: model %q uses batch protocol %q", asr.ErrEntryMismatch, req.Model, req.Protocol)
	default:
		return nil, asr.StartMeta{}, fmt.Errorf("%w: unsupported streaming protocol %q", asr.ErrInvalidConfig, req.Protocol)
	}

	st.mu.Lock()
	if st.closed {
		st.mu.Unlock()
		return nil, asr.StartMeta{}, asr.ErrClientClosed
	}
	st.nextSeq++
	seq := st.nextSeq
	st.mu.Unlock()

	startTime := time.Now()
	finishTimeout := st.cfg.Upstream.FinishTimeout

	var session asr.StreamSession
	var prewarmHit bool

	if st.prewarmer != nil {
		if entry := st.prewarmer.tryClaim(ctx, req); entry != nil {
			s, err := c.activateClaimed(ctx, entry, req, finishTimeout)
			if err == nil {
				session = s
				prewarmHit = true
			} else {
				entry.conn.closeNow()
				if !shouldFallbackFromPrewarm(ctx, err) {
					return nil, asr.StartMeta{}, err
				}
				st.logger.Debug("prewarmed connection failed before audio; falling back to cold dial",
					"model", req.Model, "protocol", req.Protocol, "err", err)
			}
		}
	}

	if session == nil {
		s, err := c.coldStartStream(ctx, req, finishTimeout)
		if err != nil {
			return nil, asr.StartMeta{}, err
		}
		session = s
	}

	// Re-check close race before returning the active session.
	st.mu.Lock()
	closed := st.closed
	st.mu.Unlock()
	if closed {
		_ = session.Close()
		return nil, asr.StartMeta{}, asr.ErrClientClosed
	}

	if st.prewarmer != nil {
		st.prewarmer.onStreamStarted(seq, req)
	}

	meta := asr.StartMeta{
		Protocol:   req.Protocol,
		PrewarmHit: prewarmHit,
		ConnectMS:  time.Since(startTime).Milliseconds(),
	}
	return session, meta, nil
}

func (c *Client) activateClaimed(ctx context.Context, entry *standbyEntry, req asr.StreamParams, finishTimeout time.Duration) (asr.StreamSession, error) {
	if entry.conn.isDead() {
		return nil, fmt.Errorf("%w: standby connection closed", asr.ErrUpstreamUnavailable)
	}

	if entry.deepInited {
		switch req.Protocol {
		case asr.ProtocolRealtime:
			return newRealtimeSession(entry.conn, finishTimeout, c.state.logger), nil
		default:
			return nil, fmt.Errorf("%w: unexpected deep-inited protocol %q", asr.ErrUpstreamProtocol, req.Protocol)
		}
	}

	initCtx, cancel := withOptionalTimeout(ctx, c.state.cfg.Upstream.InitTimeout)
	defer cancel()

	switch req.Protocol {
	case asr.ProtocolRealtime:
		if err := initRealtimeSession(initCtx, entry.conn, req); err != nil {
			return nil, wrapPhaseTimeout(ctx, err, "realtime init")
		}
		return newRealtimeSession(entry.conn, finishTimeout, c.state.logger), nil
	case asr.ProtocolInference:
		taskID, err := initInferenceSession(initCtx, entry.conn, req)
		if err != nil {
			return nil, wrapPhaseTimeout(ctx, err, "inference init")
		}
		return newInferenceSession(entry.conn, taskID, finishTimeout, c.state.logger), nil
	default:
		return nil, fmt.Errorf("%w: unsupported streaming protocol %q", asr.ErrInvalidConfig, req.Protocol)
	}
}

func (c *Client) coldStartStream(ctx context.Context, req asr.StreamParams, finishTimeout time.Duration) (asr.StreamSession, error) {
	dialCtx, cancelDial := withOptionalTimeout(ctx, c.state.cfg.Upstream.DialTimeout)
	conn, err := dialStreamWS(dialCtx, c.state.cfg, req)
	cancelDial()
	if err != nil {
		return nil, wrapPhaseTimeout(ctx, err, "dial")
	}

	initCtx, cancelInit := withOptionalTimeout(ctx, c.state.cfg.Upstream.InitTimeout)
	defer cancelInit()

	switch req.Protocol {
	case asr.ProtocolRealtime:
		if err := initRealtimeSession(initCtx, conn, req); err != nil {
			conn.closeNow()
			return nil, wrapPhaseTimeout(ctx, err, "realtime init")
		}
		return newRealtimeSession(conn, finishTimeout, c.state.logger), nil
	case asr.ProtocolInference:
		taskID, err := initInferenceSession(initCtx, conn, req)
		if err != nil {
			conn.closeNow()
			return nil, wrapPhaseTimeout(ctx, err, "inference init")
		}
		return newInferenceSession(conn, taskID, finishTimeout, c.state.logger), nil
	default:
		conn.closeNow()
		return nil, fmt.Errorf("%w: unsupported streaming protocol %q", asr.ErrInvalidConfig, req.Protocol)
	}
}

// Close stops background prewarming, closes any idle standby WebSocket connection,
// and closes idle HTTP transport connections. Safe to call multiple times.
// Subsequent calls to StartStream or Transcribe return asr.ErrClientClosed.
func (c *Client) Close() error {
	st := c.state
	st.mu.Lock()
	if st.closed {
		st.mu.Unlock()
		return nil
	}
	st.closed = true
	pw := st.prewarmer
	st.mu.Unlock()

	if pw != nil {
		pw.stop()
	}
	st.httpClient.CloseIdleConnections()
	return nil
}

func (c *Client) isClosed() bool {
	st := c.state
	st.mu.Lock()
	closed := st.closed
	st.mu.Unlock()
	return closed
}

func shouldFallbackFromPrewarm(parentCtx context.Context, err error) bool {
	if parentCtx.Err() != nil {
		return false
	}
	if errors.Is(err, asr.ErrUpstreamAuth) {
		return false
	}
	return true
}

func dialStreamWS(ctx context.Context, cfg *config.Config, req asr.StreamParams) (*wsConn, error) {
	switch req.Protocol {
	case asr.ProtocolRealtime:
		u, err := buildRealtimeURL(cfg.Upstream.BaseWS, req.Model)
		if err != nil {
			return nil, err
		}
		headers := http.Header{}
		if cfg.Upstream.APIKey != "" {
			headers.Set("Authorization", "Bearer "+cfg.Upstream.APIKey)
		}
		headers.Set("OpenAI-Beta", "realtime=v1")
		return dialWS(ctx, u, headers)
	case asr.ProtocolInference:
		u, err := buildInferenceURL(cfg.Upstream.BaseWS)
		if err != nil {
			return nil, err
		}
		headers := http.Header{}
		if cfg.Upstream.APIKey != "" {
			headers.Set("Authorization", "Bearer "+cfg.Upstream.APIKey)
		}
		return dialWS(ctx, u, headers)
	default:
		return nil, fmt.Errorf("%w: unsupported streaming protocol %q", asr.ErrInvalidConfig, req.Protocol)
	}
}

type wsFrame struct {
	typ  websocket.MessageType
	data []byte
}

// wsConn wraps a *websocket.Conn with a single owning readLoop goroutine so
// read/ping handoff from standby to an active session never cancels an in-flight
// coder/websocket Read call (which would close the connection).
type wsConn struct {
	raw        *websocket.Conn
	readCtx    context.Context
	cancelRead context.CancelFunc
	frames     chan wsFrame
	dead       chan struct{}
	readDone   chan struct{}

	errMu   sync.RWMutex
	readErr error

	bufMu      sync.Mutex
	inStandby  bool
	standbyBuf []wsFrame

	closeOnce sync.Once
	closed    atomic.Bool
}

func dialWS(ctx context.Context, rawURL string, headers http.Header) (*wsConn, error) {
	conn, resp, err := websocket.Dial(ctx, rawURL, &websocket.DialOptions{
		HTTPHeader: headers,
	})
	if err != nil {
		return nil, classifyDialError(err, resp)
	}
	conn.SetReadLimit(maxWSMessageBytes)

	readCtx, cancelRead := context.WithCancel(context.Background())
	wc := &wsConn{
		raw:        conn,
		readCtx:    readCtx,
		cancelRead: cancelRead,
		frames:     make(chan wsFrame, wsFrameBufSize),
		dead:       make(chan struct{}),
		readDone:   make(chan struct{}),
	}
	go wc.readLoop()
	return wc, nil
}

func (wc *wsConn) readLoop() {
	defer close(wc.readDone)
	defer close(wc.dead)

	for {
		typ, data, err := wc.raw.Read(wc.readCtx)
		if err != nil {
			wc.setReadErr(err)
			return
		}
		frame := wsFrame{typ: typ, data: data}

		wc.bufMu.Lock()
		if wc.inStandby {
			if len(wc.standbyBuf) >= maxStandbyFrames {
				wc.bufMu.Unlock()
				wc.setReadErr(fmt.Errorf("%w: standby frame buffer overflow", asr.ErrUpstreamProtocol))
				_ = wc.raw.CloseNow()
				return
			}
			wc.standbyBuf = append(wc.standbyBuf, frame)
			wc.bufMu.Unlock()
			continue
		}
		wc.bufMu.Unlock()

		select {
		case wc.frames <- frame:
		case <-wc.readCtx.Done():
			wc.setReadErr(wc.readCtx.Err())
			return
		}
	}
}

func (wc *wsConn) setReadErr(err error) {
	wc.errMu.Lock()
	if wc.readErr == nil {
		wc.readErr = err
	}
	wc.errMu.Unlock()
}

func (wc *wsConn) getReadErr() error {
	wc.errMu.RLock()
	err := wc.readErr
	wc.errMu.RUnlock()
	if err == nil {
		return io.EOF
	}
	return err
}

func (wc *wsConn) isDead() bool {
	if wc.closed.Load() {
		return true
	}
	select {
	case <-wc.dead:
		return true
	default:
		return false
	}
}

func (wc *wsConn) enterStandby() {
	wc.bufMu.Lock()
	wc.inStandby = true
	wc.bufMu.Unlock()
}

func (wc *wsConn) leaveStandby() {
	wc.bufMu.Lock()
	wc.inStandby = false
	wc.bufMu.Unlock()
}

func (wc *wsConn) popStandbyFrame() (wsFrame, bool) {
	wc.bufMu.Lock()
	defer wc.bufMu.Unlock()
	if len(wc.standbyBuf) == 0 {
		return wsFrame{}, false
	}
	f := wc.standbyBuf[0]
	wc.standbyBuf[0] = wsFrame{}
	wc.standbyBuf = wc.standbyBuf[1:]
	if len(wc.standbyBuf) == 0 {
		wc.standbyBuf = nil
	}
	return f, true
}

func (wc *wsConn) readFrame(ctx context.Context) (wsFrame, error) {
	if f, ok := wc.popStandbyFrame(); ok {
		return f, nil
	}
	// Prefer already-buffered frames over EOF so terminal events are never lost.
	select {
	case f := <-wc.frames:
		return f, nil
	default:
	}

	select {
	case f := <-wc.frames:
		return f, nil
	case <-wc.dead:
		select {
		case f := <-wc.frames:
			return f, nil
		default:
			return wsFrame{}, wc.getReadErr()
		}
	case <-ctx.Done():
		return wsFrame{}, ctx.Err()
	}
}

func (wc *wsConn) writeText(ctx context.Context, data []byte) error {
	return wc.raw.Write(ctx, websocket.MessageText, data)
}

func (wc *wsConn) writeBinary(ctx context.Context, data []byte) error {
	return wc.raw.Write(ctx, websocket.MessageBinary, data)
}

func (wc *wsConn) ping(ctx context.Context) error {
	return wc.raw.Ping(ctx)
}

func (wc *wsConn) closeNow() {
	wc.closeOnce.Do(func() {
		wc.closed.Store(true)
		wc.cancelRead()
		_ = wc.raw.CloseNow()
		<-wc.readDone
	})
}

// baseSession implements the shared asr.StreamSession lifecycle, concurrency,
// and terminal state guarantees for both Realtime and Inference WebSocket protocols.
type baseSession struct {
	conn          *wsConn
	logger        *slog.Logger
	finishTimeout time.Duration

	writeAudioFn  func(ctx context.Context, chunk asr.AudioChunk) error
	finishInputFn func(ctx context.Context) error
	handleFrameFn func(frame wsFrame) (evts []asr.StreamEvent, finished bool, err error)

	events   chan asr.StreamEvent
	abortCh  chan struct{}
	readDone chan struct{}

	readCtx    context.Context
	cancelRead context.CancelFunc

	abortOnce  sync.Once
	finishOnce sync.Once

	writeMu       sync.Mutex
	inputFinished atomic.Bool
	closedByUser  atomic.Bool

	timerMu     sync.Mutex
	finishTimer *time.Timer

	errMu   sync.RWMutex
	termErr error
}

func newBaseSession(
	conn *wsConn,
	finishTimeout time.Duration,
	logger *slog.Logger,
	writeAudioFn func(ctx context.Context, chunk asr.AudioChunk) error,
	finishInputFn func(ctx context.Context) error,
	handleFrameFn func(frame wsFrame) ([]asr.StreamEvent, bool, error),
) *baseSession {
	readCtx, cancelRead := context.WithCancel(context.Background())
	s := &baseSession{
		conn:          conn,
		logger:        logger,
		finishTimeout: finishTimeout,
		writeAudioFn:  writeAudioFn,
		finishInputFn: finishInputFn,
		handleFrameFn: handleFrameFn,
		events:        make(chan asr.StreamEvent, eventBufSize),
		abortCh:       make(chan struct{}),
		readDone:      make(chan struct{}),
		readCtx:       readCtx,
		cancelRead:    cancelRead,
	}
	go s.readPump()
	return s
}

func (s *baseSession) WriteAudio(ctx context.Context, chunk asr.AudioChunk) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()

	if s.closedByUser.Load() || s.inputFinished.Load() {
		return asr.ErrSessionClosed
	}
	if s.isAborted() {
		if err := s.Err(); err != nil {
			return err
		}
		return asr.ErrSessionClosed
	}

	err := s.writeAudioFn(ctx, chunk)
	if err == nil {
		return nil
	}
	if s.closedByUser.Load() {
		return asr.ErrSessionClosed
	}
	if errors.Is(err, asr.ErrInvalidConfig) {
		return err
	}
	// Any transport write error is terminal for the session.
	termErr := classifyTransportErr(ctx, err, "write audio")
	s.terminate(termErr)
	return termErr
}

func (s *baseSession) FinishInput(ctx context.Context) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()

	if s.closedByUser.Load() || s.inputFinished.Load() {
		return asr.ErrSessionClosed
	}
	if s.isAborted() {
		if err := s.Err(); err != nil {
			return err
		}
		return asr.ErrSessionClosed
	}

	s.inputFinished.Store(true)
	if err := s.finishInputFn(ctx); err != nil {
		if s.closedByUser.Load() {
			return asr.ErrSessionClosed
		}
		termErr := classifyTransportErr(ctx, err, "finish input")
		s.terminate(termErr)
		return termErr
	}

	if s.finishTimeout > 0 {
		s.timerMu.Lock()
		if !s.isAborted() {
			s.finishTimer = time.AfterFunc(s.finishTimeout, func() {
				s.terminate(fmt.Errorf("%w: upstream finish timeout", asr.ErrUpstreamUnavailable))
			})
		}
		s.timerMu.Unlock()
	}
	return nil
}

func (s *baseSession) Events() <-chan asr.StreamEvent {
	return s.events
}

func (s *baseSession) Err() error {
	s.errMu.RLock()
	err := s.termErr
	s.errMu.RUnlock()
	return err
}

func (s *baseSession) Close() error {
	s.closedByUser.Store(true)
	s.terminate(asr.ErrSessionClosed)
	<-s.readDone
	return nil
}

func (s *baseSession) readPump() {
	defer close(s.readDone)

	for {
		frame, err := s.conn.readFrame(s.readCtx)
		if err != nil {
			if s.closedByUser.Load() || s.isAborted() {
				s.terminate(asr.ErrSessionClosed)
				return
			}
			s.terminate(fmt.Errorf("%w: unexpected disconnect before finish: %v", asr.ErrUpstreamProtocol, err))
			return
		}

		evts, finished, err := s.handleFrameFn(frame)
		for _, ev := range evts {
			select {
			case s.events <- ev:
			case <-s.abortCh:
				s.terminate(asr.ErrSessionClosed)
				return
			}
		}
		if err != nil {
			s.terminate(err)
			return
		}
		if finished {
			s.completeNormal()
			return
		}
	}
}

func (s *baseSession) isAborted() bool {
	select {
	case <-s.abortCh:
		return true
	default:
		return false
	}
}

func (s *baseSession) stopFinishTimer() {
	s.timerMu.Lock()
	if s.finishTimer != nil {
		s.finishTimer.Stop()
		s.finishTimer = nil
	}
	s.timerMu.Unlock()
}

func (s *baseSession) signalAbort() {
	s.abortOnce.Do(func() {
		close(s.abortCh)
		s.cancelRead()
	})
}

func (s *baseSession) completeNormal() {
	s.finishOnce.Do(func() {
		s.stopFinishTimer()
		select {
		case s.events <- asr.StreamFinished{}:
			s.errMu.Lock()
			s.termErr = nil
			s.errMu.Unlock()
			close(s.events)
		case <-s.abortCh:
			s.errMu.Lock()
			s.termErr = asr.ErrSessionClosed
			s.errMu.Unlock()
			close(s.events)
		}
	})
	s.signalAbort()
	s.conn.closeNow()
}

func (s *baseSession) terminate(err error) {
	if err == nil {
		err = asr.ErrSessionClosed
	}
	// Signal abort BEFORE acquiring finishOnce so any blocked send in completeNormal wakes up.
	s.signalAbort()
	s.stopFinishTimer()
	s.finishOnce.Do(func() {
		s.errMu.Lock()
		s.termErr = err
		s.errMu.Unlock()
		close(s.events)
	})
	s.conn.closeNow()
}

func withOptionalTimeout(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
	if d <= 0 {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, d)
}

func wrapPhaseTimeout(parentCtx context.Context, err error, phase string) error {
	if parentCtx.Err() != nil {
		return parentCtx.Err()
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return fmt.Errorf("%w: %s timeout: %v", asr.ErrUpstreamUnavailable, phase, err)
	}
	return err
}

func classifyTransportErr(ctx context.Context, err error, op string) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if errors.Is(err, asr.ErrUpstreamAuth) ||
		errors.Is(err, asr.ErrUpstreamRateLimit) ||
		errors.Is(err, asr.ErrUpstreamUnavailable) ||
		errors.Is(err, asr.ErrUpstreamProtocol) ||
		errors.Is(err, asr.ErrSessionClosed) {
		return err
	}
	return fmt.Errorf("%w: %s: %v", asr.ErrUpstreamUnavailable, op, err)
}

func classifyHTTPStatus(status int, detail string) error {
	msg := strings.TrimSpace(detail)
	if msg == "" {
		msg = http.StatusText(status)
	}
	switch {
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		return fmt.Errorf("%w: HTTP %d: %s", asr.ErrUpstreamAuth, status, msg)
	case status == http.StatusTooManyRequests:
		return fmt.Errorf("%w: HTTP %d: %s", asr.ErrUpstreamRateLimit, status, msg)
	case status == http.StatusBadGateway || status == http.StatusServiceUnavailable || status == http.StatusGatewayTimeout:
		return fmt.Errorf("%w: HTTP %d: %s", asr.ErrUpstreamUnavailable, status, msg)
	default:
		return fmt.Errorf("%w: HTTP %d: %s", asr.ErrUpstreamProtocol, status, msg)
	}
}

func classifyDialError(err error, resp *http.Response) error {
	if resp != nil && resp.StatusCode >= 400 {
		detail := ""
		if resp.Body != nil {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			detail = string(b)
		}
		return classifyHTTPStatus(resp.StatusCode, detail)
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	return fmt.Errorf("%w: websocket dial: %v", asr.ErrUpstreamUnavailable, err)
}

func classifyUpstreamError(code, message string) error {
	combined := strings.ToLower(code + " " + message)
	detail := strings.TrimSpace(code)
	if message != "" {
		if detail != "" {
			detail += ": " + message
		} else {
			detail = message
		}
	}
	if detail == "" {
		detail = "upstream error"
	}

	switch {
	case strings.Contains(combined, "auth") ||
		strings.Contains(combined, "unauthorized") ||
		strings.Contains(combined, "forbidden") ||
		strings.Contains(combined, "invalidapikey") ||
		strings.Contains(combined, "invalid_api_key") ||
		strings.Contains(combined, "api key"):
		return fmt.Errorf("%w: %s", asr.ErrUpstreamAuth, detail)
	case strings.Contains(combined, "throttl") ||
		strings.Contains(combined, "rate_limit") ||
		strings.Contains(combined, "ratelimit") ||
		strings.Contains(combined, "too many requests") ||
		strings.Contains(combined, "quota"):
		return fmt.Errorf("%w: %s", asr.ErrUpstreamRateLimit, detail)
	case strings.Contains(combined, "unavailable") ||
		strings.Contains(combined, "timeout") ||
		strings.Contains(combined, "overloaded"):
		return fmt.Errorf("%w: %s", asr.ErrUpstreamUnavailable, detail)
	default:
		return fmt.Errorf("%w: %s", asr.ErrUpstreamProtocol, detail)
	}
}

func joinEndpointURL(base, path string) (string, error) {
	base = strings.TrimRight(strings.TrimSpace(base), "/")
	if base == "" {
		return "", fmt.Errorf("%w: empty upstream base URL", asr.ErrInvalidConfig)
	}
	u, err := url.Parse(base + path)
	if err != nil {
		return "", fmt.Errorf("%w: invalid upstream URL: %v", asr.ErrInvalidConfig, err)
	}
	return u.String(), nil
}

func randomHexID(prefix string, nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%s%d", prefix, time.Now().UnixNano())
	}
	return prefix + hex.EncodeToString(b)
}
