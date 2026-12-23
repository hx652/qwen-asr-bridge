package aliyun

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"sync"
	"time"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
)

const (
	prewarmBackoffMin = 50 * time.Millisecond
	prewarmBackoffMax = 5 * time.Second
	prewarmPingCap    = 5 * time.Second
)

type standbyEntry struct {
	conn       *wsConn
	protocol   asr.Protocol
	model      string
	deepInited bool
	initKey    string
	createdAt  time.Time
}

func (e *standbyEntry) matches(req asr.StreamParams) bool {
	if e.protocol != req.Protocol {
		return false
	}
	switch req.Protocol {
	case asr.ProtocolInference:
		// Inference WS is model-agnostic until run-task is sent.
		return true
	case asr.ProtocolRealtime:
		if e.deepInited {
			return e.initKey == realtimeInitKey(req)
		}
		return e.model == req.Model
	default:
		return false
	}
}

func (e *standbyEntry) matchesTarget(target asr.StreamParams, deepRealtime bool) bool {
	if e.protocol != target.Protocol {
		return false
	}
	switch target.Protocol {
	case asr.ProtocolInference:
		return true
	case asr.ProtocolRealtime:
		if deepRealtime {
			return e.deepInited && e.initKey == realtimeInitKey(target)
		}
		return !e.deepInited && e.model == target.Model
	default:
		return false
	}
}

type claimRequest struct {
	ctx   context.Context
	req   asr.StreamParams
	reply chan *standbyEntry
}

type targetUpdate struct {
	seq    uint64
	params asr.StreamParams
}

type dialResult struct {
	gen   uint64
	entry *standbyEntry
	err   error
}

type pingResult struct {
	entry *standbyEntry
	err   error
}

// prewarmer maintains at most one standby WebSocket connection owned exclusively
// by its single loop goroutine. Blocking dials and pings run in cancelable helper
// goroutines so claims and Shutdown never stall.
type prewarmer struct {
	cfg    *config.Config
	logger *slog.Logger

	claimCh  chan *claimRequest
	updateCh chan targetUpdate
	stopCh   chan struct{}
	doneCh   chan struct{}

	stopOnce sync.Once
}

func newPrewarmer(cfg *config.Config, logger *slog.Logger) (*prewarmer, error) {
	var initialTarget *asr.StreamParams

	// Validate configured initial model when specified.
	if cfg.Prewarm.Model != "" {
		params, err := cfg.BuildStreamParams(cfg.Prewarm.Model)
		if err != nil {
			return nil, fmt.Errorf("prewarm model %q: %w", cfg.Prewarm.Model, err)
		}
		initialTarget = &params
	} else if cfg.Prewarm.Mode == config.PrewarmFixed {
		return nil, fmt.Errorf("%w: prewarm mode fixed requires prewarm.model", asr.ErrInvalidConfig)
	}

	pw := &prewarmer{
		cfg:      cfg,
		logger:   logger,
		claimCh:  make(chan *claimRequest),
		updateCh: make(chan targetUpdate, 16),
		stopCh:   make(chan struct{}),
		doneCh:   make(chan struct{}),
	}
	go pw.loop(initialTarget)
	return pw, nil
}

func (p *prewarmer) tryClaim(ctx context.Context, req asr.StreamParams) *standbyEntry {
	cr := &claimRequest{
		ctx:   ctx,
		req:   req,
		reply: make(chan *standbyEntry),
	}
	select {
	case p.claimCh <- cr:
	case <-p.stopCh:
		return nil
	case <-ctx.Done():
		return nil
	}

	select {
	case entry := <-cr.reply:
		return entry
	case <-p.stopCh:
		return nil
	case <-ctx.Done():
		return nil
	}
}

func (p *prewarmer) onStreamStarted(seq uint64, req asr.StreamParams) {
	if p.cfg.Prewarm.Mode != config.PrewarmFollow {
		return
	}
	upd := targetUpdate{seq: seq, params: cloneStreamParams(req)}
	select {
	case p.updateCh <- upd:
	case <-p.stopCh:
	}
}

func (p *prewarmer) stop() {
	p.stopOnce.Do(func() {
		close(p.stopCh)
	})
	<-p.doneCh
}

func (p *prewarmer) loop(initialTarget *asr.StreamParams) {
	defer close(p.doneCh)

	var (
		target     *asr.StreamParams
		targetSeq  uint64
		standby    *standbyEntry
		dialGen    uint64
		dialing    bool
		dialCancel context.CancelFunc
		pinging    bool
		backoff    = prewarmBackoffMin

		pendingClaims []*claimRequest
		dialResCh     = make(chan dialResult, 1)
		pingResCh     = make(chan pingResult, 1)
		wg            sync.WaitGroup

		retryTimer *time.Timer
		retryC     <-chan time.Time
		ttlTimer   *time.Timer
		ttlC       <-chan time.Time
		pingTimer  *time.Timer
		pingC      <-chan time.Time
	)

	if initialTarget != nil {
		cp := cloneStreamParams(*initialTarget)
		target = &cp
	}

	stopTimer := func(t **time.Timer, c *<-chan time.Time) {
		if *t != nil {
			(*t).Stop()
			*t = nil
		}
		*c = nil
	}

	resetRetry := func(d time.Duration) {
		stopTimer(&retryTimer, &retryC)
		retryTimer = time.NewTimer(d)
		retryC = retryTimer.C
	}

	scheduleKeepalive := func() {
		stopTimer(&ttlTimer, &ttlC)
		stopTimer(&pingTimer, &pingC)
		if standby == nil {
			return
		}
		if p.cfg.Prewarm.IdleTTL > 0 {
			remaining := time.Until(standby.createdAt.Add(p.cfg.Prewarm.IdleTTL))
			if remaining < 0 {
				remaining = 0
			}
			ttlTimer = time.NewTimer(remaining)
			ttlC = ttlTimer.C
		}
		if p.cfg.Prewarm.PingInterval > 0 {
			pingTimer = time.NewTimer(p.cfg.Prewarm.PingInterval)
			pingC = pingTimer.C
		}
	}

	replyNil := func(cr *claimRequest) {
		select {
		case cr.reply <- nil:
		case <-cr.ctx.Done():
		case <-p.stopCh:
		}
	}

	flushPendingNil := func() {
		for _, cr := range pendingClaims {
			replyNil(cr)
		}
		pendingClaims = nil
	}

	dropStandby := func() {
		stopTimer(&ttlTimer, &ttlC)
		stopTimer(&pingTimer, &pingC)
		if standby != nil {
			standby.conn.closeNow()
			standby = nil
		}
		flushPendingNil()
	}

	cancelDial := func() {
		dialGen++
		if dialCancel != nil {
			dialCancel()
			dialCancel = nil
		}
		dialing = false
	}

	maybeStartDial := func() {
		if target == nil || standby != nil || dialing || retryC != nil {
			return
		}
		dialGen++
		gen := dialGen
		tgt := cloneStreamParams(*target)
		dialCtx, cancel := context.WithCancel(context.Background())
		dialCancel = cancel
		dialing = true

		wg.Add(1)
		go func() {
			defer wg.Done()
			entry, err := p.dialStandby(dialCtx, tgt)
			select {
			case dialResCh <- dialResult{gen: gen, entry: entry, err: err}:
			case <-p.stopCh:
				if entry != nil {
					entry.conn.closeNow()
				}
			}
		}()
	}

	tryHandoff := func(cr *claimRequest) bool {
		if standby == nil {
			return false
		}
		if standby.conn.isDead() || p.isExpired(standby) {
			dropStandby()
			return false
		}
		if !standby.matches(cr.req) {
			return false
		}
		standby.conn.leaveStandby()
		select {
		case cr.reply <- standby:
			standby = nil
			stopTimer(&ttlTimer, &ttlC)
			stopTimer(&pingTimer, &pingC)
			return true
		case <-cr.ctx.Done():
			standby.conn.enterStandby()
			return false
		case <-p.stopCh:
			return false
		}
	}

	drainPendingClaims := func() {
		remaining := pendingClaims[:0]
		for _, cr := range pendingClaims {
			if cr.ctx.Err() != nil {
				continue
			}
			if standby != nil && standby.matches(cr.req) {
				if tryHandoff(cr) {
					// Standby is now empty; reject remaining waiters.
					continue
				}
				if cr.ctx.Err() != nil {
					continue
				}
				if standby != nil {
					remaining = append(remaining, cr)
					continue
				}
			}
			replyNil(cr)
		}
		if len(remaining) == 0 {
			pendingClaims = nil
		} else {
			pendingClaims = remaining
		}
	}

	// Kick off initial standby dial immediately without blocking NewClient.
	maybeStartDial()

	for {
		select {
		case <-p.stopCh:
			stopTimer(&retryTimer, &retryC)
			stopTimer(&ttlTimer, &ttlC)
			stopTimer(&pingTimer, &pingC)
			cancelDial()
			if standby != nil {
				standby.conn.closeNow()
				standby = nil
			}
			flushPendingNil()
			wg.Wait()
			// Drain any dial result delivered concurrently with stopCh closing.
			select {
			case res := <-dialResCh:
				if res.entry != nil {
					res.entry.conn.closeNow()
				}
			default:
			}
			return

		case upd := <-p.updateCh:
			if upd.seq <= targetSeq {
				continue
			}
			targetSeq = upd.seq
			cp := cloneStreamParams(upd.params)
			target = &cp

			if standby != nil && !standby.matchesTarget(*target, p.cfg.Prewarm.DeepRealtimeInit) {
				if !pinging {
					dropStandby()
				}
				// If a ping is in flight, pingResCh handler will drop standby if it no longer matches.
			}
			if dialing {
				cancelDial()
			}
			stopTimer(&retryTimer, &retryC)
			backoff = prewarmBackoffMin
			maybeStartDial()

		case cr := <-p.claimCh:
			if standby == nil {
				replyNil(cr)
				continue
			}
			if pinging {
				if !standby.matches(cr.req) {
					replyNil(cr)
					continue
				}
				pendingClaims = append(pendingClaims, cr)
				continue
			}
			if !tryHandoff(cr) {
				replyNil(cr)
			}
			stopTimer(&retryTimer, &retryC)
			backoff = prewarmBackoffMin
			maybeStartDial()

		case res := <-dialResCh:
			if res.gen != dialGen {
				if res.entry != nil {
					res.entry.conn.closeNow()
				}
				continue
			}
			dialing = false
			if dialCancel != nil {
				dialCancel()
				dialCancel = nil
			}
			if res.err != nil {
				p.logger.Debug("prewarm dial failed", "err", res.err, "backoff", backoff)
				resetRetry(backoff)
				backoff *= 2
				if backoff > prewarmBackoffMax {
					backoff = prewarmBackoffMax
				}
				continue
			}
			if target == nil || !res.entry.matchesTarget(*target, p.cfg.Prewarm.DeepRealtimeInit) || standby != nil {
				res.entry.conn.closeNow()
				maybeStartDial()
				continue
			}
			backoff = prewarmBackoffMin
			standby = res.entry
			scheduleKeepalive()

		case <-retryC:
			stopTimer(&retryTimer, &retryC)
			maybeStartDial()

		case <-ttlC:
			stopTimer(&ttlTimer, &ttlC)
			if pinging {
				continue
			}
			dropStandby()
			maybeStartDial()

		case <-pingC:
			stopTimer(&pingTimer, &pingC)
			if standby == nil || pinging {
				continue
			}
			if standby.conn.isDead() || p.isExpired(standby) {
				dropStandby()
				maybeStartDial()
				continue
			}
			entry := standby
			pinging = true
			pingTimeout := prewarmPingCap
			if p.cfg.Upstream.DialTimeout > 0 && p.cfg.Upstream.DialTimeout < pingTimeout {
				pingTimeout = p.cfg.Upstream.DialTimeout
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				pingCtx, cancel := context.WithTimeout(context.Background(), pingTimeout)
				err := entry.conn.ping(pingCtx)
				cancel()
				select {
				case pingResCh <- pingResult{entry: entry, err: err}:
				case <-p.stopCh:
				}
			}()

		case res := <-pingResCh:
			pinging = false
			if standby != res.entry {
				continue
			}
			if res.err != nil || standby.conn.isDead() {
				p.logger.Debug("prewarm standby dropped after keepalive check", "err", res.err)
				dropStandby()
				resetRetry(backoff)
				backoff *= 2
				if backoff > prewarmBackoffMax {
					backoff = prewarmBackoffMax
				}
				continue
			}
			if p.isExpired(standby) {
				dropStandby()
				maybeStartDial()
				continue
			}
			if len(pendingClaims) > 0 {
				drainPendingClaims()
			}
			if standby != nil && target != nil && !standby.matchesTarget(*target, p.cfg.Prewarm.DeepRealtimeInit) {
				dropStandby()
				maybeStartDial()
				continue
			}
			if standby != nil {
				scheduleKeepalive()
			} else {
				stopTimer(&retryTimer, &retryC)
				backoff = prewarmBackoffMin
				maybeStartDial()
			}
		}
	}
}

func (p *prewarmer) dialStandby(ctx context.Context, target asr.StreamParams) (*standbyEntry, error) {
	dialCtx, cancelDial := withOptionalTimeout(ctx, p.cfg.Upstream.DialTimeout)
	conn, err := dialStreamWS(dialCtx, p.cfg, target)
	cancelDial()
	if err != nil {
		return nil, err
	}

	deepInited := false
	initKey := ""
	if target.Protocol == asr.ProtocolRealtime && p.cfg.Prewarm.DeepRealtimeInit {
		initCtx, cancelInit := withOptionalTimeout(ctx, p.cfg.Upstream.InitTimeout)
		err := initRealtimeSession(initCtx, conn, target)
		cancelInit()
		if err != nil {
			conn.closeNow()
			return nil, err
		}
		deepInited = true
		initKey = realtimeInitKey(target)
	}

	conn.enterStandby()
	return &standbyEntry{
		conn:       conn,
		protocol:   target.Protocol,
		model:      target.Model,
		deepInited: deepInited,
		initKey:    initKey,
		createdAt:  time.Now(),
	}, nil
}

func (p *prewarmer) isExpired(entry *standbyEntry) bool {
	if p.cfg.Prewarm.IdleTTL <= 0 {
		return false
	}
	return time.Since(entry.createdAt) >= p.cfg.Prewarm.IdleTTL
}

func realtimeInitKey(req asr.StreamParams) string {
	type canonical struct {
		Model                string                `json:"m"`
		Protocol             asr.Protocol          `json:"p"`
		Language             string                `json:"l,omitempty"`
		CorpusText           string                `json:"c,omitempty"`
		TurnDetection        asr.TurnDetectionMode `json:"td,omitempty"`
		VADThreshold         *float64              `json:"vt,omitempty"`
		VADSilenceDurationMS *int                  `json:"vs,omitempty"`
	}
	b, _ := json.Marshal(canonical{
		Model:                req.Model,
		Protocol:             req.Protocol,
		Language:             req.Language,
		CorpusText:           req.CorpusText,
		TurnDetection:        req.TurnDetection,
		VADThreshold:         req.VADThreshold,
		VADSilenceDurationMS: req.VADSilenceDurationMS,
	})
	return string(b)
}

func cloneStreamParams(p asr.StreamParams) asr.StreamParams {
	cp := p
	if p.LanguageHints != nil {
		cp.LanguageHints = append([]string(nil), p.LanguageHints...)
	}
	if p.Vocabulary != nil {
		cp.Vocabulary = make(map[string]int, len(p.Vocabulary))
		for k, v := range p.Vocabulary {
			cp.Vocabulary[k] = v
		}
	}
	if p.EnableITN != nil {
		v := *p.EnableITN
		cp.EnableITN = &v
	}
	if p.VADThreshold != nil {
		v := *p.VADThreshold
		cp.VADThreshold = &v
	}
	if p.VADSilenceDurationMS != nil {
		v := *p.VADSilenceDurationMS
		cp.VADSilenceDurationMS = &v
	}
	if p.MaxSentenceSilenceMS != nil {
		v := *p.MaxSentenceSilenceMS
		cp.MaxSentenceSilenceMS = &v
	}
	return cp
}
