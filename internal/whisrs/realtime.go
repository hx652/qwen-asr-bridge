package whisrs

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"

	"github.com/coder/websocket"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/dictation"
)

const maxWSMessageBytes int64 = 1 << 20 // 1 MiB per frame

type wsClientMessage struct {
	Type    string `json:"type"`
	Audio   string `json:"audio"`
	Session struct {
		Model string `json:"model"`
	} `json:"session"`
}

type wsErrorFrame struct {
	Type  string        `json:"type"`
	Error wsErrorDetail `json:"error"`
}

type wsErrorDetail struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

type wsCompletedFrame struct {
	Type       string `json:"type"`
	ItemID     string `json:"item_id"`
	Transcript string `json:"transcript"`
}

type wsDeltaFrame struct {
	Type   string `json:"type"`
	ItemID string `json:"item_id"`
	Delta  string `json:"delta"`
}

type wsTypeOnlyFrame struct {
	Type string `json:"type"`
}

// Input validation helpers for WebSocket route query parameters.

func resolveDefaultRealtimeParams(r *http.Request, defaultEmit string) (dictation.ClientProfile, dictation.EmitMode, error) {
	profile := dictation.ProfileLemonade
	emit := dictation.EmitMode(defaultEmit)
	if emit == "" {
		emit = dictation.EmitFinal
	}

	q := r.URL.Query()
	if q.Has("profile") {
		p, err := parseProfile(q.Get("profile"))
		if err != nil {
			return "", "", err
		}
		profile = p
	}
	if q.Has("emit") {
		e, err := parseEmitMode(q.Get("emit"))
		if err != nil {
			return "", "", err
		}
		emit = e
	}
	if profile == dictation.ProfileLemonade && emit == dictation.EmitSentence {
		return "", "", errors.New("profile=lemonade does not support emit=sentence")
	}
	return profile, emit, nil
}

func resolveLemonadeParams(r *http.Request) (dictation.ClientProfile, dictation.EmitMode, error) {
	q := r.URL.Query()
	if q.Has("profile") && q.Get("profile") != string(dictation.ProfileLemonade) {
		return "", "", fmt.Errorf("conflicting profile query %q for lemonade endpoint", q.Get("profile"))
	}
	if q.Has("emit") && q.Get("emit") != string(dictation.EmitFinal) {
		return "", "", fmt.Errorf("conflicting emit query %q for lemonade endpoint", q.Get("emit"))
	}
	return dictation.ProfileLemonade, dictation.EmitFinal, nil
}

func resolveLlamaCppParams(r *http.Request) (dictation.ClientProfile, dictation.EmitMode, error) {
	emit := dictation.EmitSentence
	q := r.URL.Query()
	if q.Has("profile") && q.Get("profile") != string(dictation.ProfileLlamaCpp) {
		return "", "", fmt.Errorf("conflicting profile query %q for llamacpp endpoint", q.Get("profile"))
	}
	if q.Has("emit") {
		e, err := parseEmitMode(q.Get("emit"))
		if err != nil {
			return "", "", err
		}
		emit = e
	}
	return dictation.ProfileLlamaCpp, emit, nil
}

func parseProfile(v string) (dictation.ClientProfile, error) {
	switch dictation.ClientProfile(v) {
	case dictation.ProfileLemonade:
		return dictation.ProfileLemonade, nil
	case dictation.ProfileLlamaCpp:
		return dictation.ProfileLlamaCpp, nil
	default:
		return "", fmt.Errorf("invalid profile %q", v)
	}
}

func parseEmitMode(v string) (dictation.EmitMode, error) {
	switch dictation.EmitMode(v) {
	case dictation.EmitFinal:
		return dictation.EmitFinal, nil
	case dictation.EmitSentence:
		return dictation.EmitSentence, nil
	default:
		return "", fmt.Errorf("invalid emit mode %q", v)
	}
}

type wsSink struct {
	conn    *websocket.Conn
	profile dictation.ClientProfile
	mu      sync.Mutex
	itemSeq int
}

func (s *wsSink) writeJSON(ctx context.Context, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.conn.Write(ctx, websocket.MessageText, data)
}

func (s *wsSink) writeError(ctx context.Context, msg string) {
	_ = s.writeJSON(ctx, wsErrorFrame{
		Type: "error",
		Error: wsErrorDetail{
			Type:    "server_error",
			Message: msg,
		},
	})
}

func (s *wsSink) Deliver(ctx context.Context, d dictation.Delivery) error {
	switch s.profile {
	case dictation.ProfileLemonade:
		switch d.Kind {
		case dictation.DeliveryText:
			if !d.IsFinal {
				return errors.New("whisrs: unexpected non-final delivery for lemonade profile")
			}
			return s.writeJSON(ctx, wsCompletedFrame{
				Type:       "conversation.item.input_audio_transcription.completed",
				ItemID:     "item_1",
				Transcript: d.Text,
			})
		case dictation.DeliveryEmptyFinal:
			return s.writeJSON(ctx, wsTypeOnlyFrame{
				Type: "input_audio_buffer.cleared",
			})
		default:
			return fmt.Errorf("whisrs: unhandled delivery kind %q", d.Kind)
		}

	case dictation.ProfileLlamaCpp:
		switch d.Kind {
		case dictation.DeliveryText:
			if !d.IsFinal {
				s.itemSeq++
				return s.writeJSON(ctx, wsDeltaFrame{
					Type:   "conversation.item.input_audio_transcription.delta",
					ItemID: fmt.Sprintf("item_%d", s.itemSeq),
					Delta:  d.Text,
				})
			}
			if d.Text != "" {
				s.itemSeq++
				if err := s.writeJSON(ctx, wsDeltaFrame{
					Type:   "conversation.item.input_audio_transcription.delta",
					ItemID: fmt.Sprintf("item_%d", s.itemSeq),
					Delta:  d.Text,
				}); err != nil {
					return err
				}
			}
			return s.writeJSON(ctx, wsCompletedFrame{
				Type:       "conversation.item.input_audio_transcription.completed",
				ItemID:     "item_final",
				Transcript: "",
			})
		case dictation.DeliveryEmptyFinal:
			return s.writeJSON(ctx, wsCompletedFrame{
				Type:       "conversation.item.input_audio_transcription.completed",
				ItemID:     "item_final",
				Transcript: "",
			})
		default:
			return fmt.Errorf("whisrs: unhandled delivery kind %q", d.Kind)
		}

	default:
		return fmt.Errorf("whisrs: unhandled client profile %q", s.profile)
	}
}

func (h *Handler) handleRealtime(w http.ResponseWriter, r *http.Request, profile dictation.ClientProfile, emit dictation.EmitMode) {
	if h.sem != nil {
		select {
		case h.sem <- struct{}{}:
			defer func() { <-h.sem }()
		default:
			writeBatchError(w, http.StatusServiceUnavailable, "max concurrent streaming sessions reached")
			return
		}
	}

	conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{
		InsecureSkipVerify: true,
	})
	if err != nil {
		h.logger.Warn("websocket accept failed", "error", err)
		return
	}
	conn.SetReadLimit(maxWSMessageBytes)
	defer func() {
		_ = conn.Close(websocket.StatusNormalClosure, "")
	}()

	connCtx, cancelConn := context.WithCancel(r.Context())
	defer cancelConn()

	sink := &wsSink{
		conn:    conn,
		profile: profile,
	}

	var sess *dictation.Session
	committed := false
	defer func() {
		if sess != nil && !committed {
			sess.Cancel()
			_, _ = sess.Wait()
		}
	}()

	startTimeout := h.cfg.Upstream.DialTimeout + h.cfg.Upstream.InitTimeout

	for {
		_, data, err := conn.Read(connCtx)
		if err != nil {
			if sess != nil && !committed {
				cancelConn()
			}
			return
		}

		var msg wsClientMessage
		if err := json.Unmarshal(data, &msg); err != nil {
			sink.writeError(connCtx, "invalid JSON message")
			_ = conn.Close(websocket.StatusPolicyViolation, "invalid JSON")
			return
		}

		switch msg.Type {
		case "session.update":
			if msg.Session.Model == "" {
				sink.writeError(connCtx, "missing session.model")
				_ = conn.Close(websocket.StatusPolicyViolation, "missing session.model")
				return
			}
			if sess != nil {
				sink.writeError(connCtx, "session already started")
				_ = conn.Close(websocket.StatusPolicyViolation, "session already started")
				return
			}
			opts := dictation.Options{
				Model:             msg.Session.Model,
				Profile:           profile,
				EmitMode:          emit,
				AudioBufferChunks: h.cfg.Streaming.AudioBufferChunks,
				StartTimeout:      startTimeout,
				FinishTimeout:     h.cfg.Upstream.FinishTimeout,
			}
			sess, err = h.runner.Start(connCtx, opts, sink)
			if err != nil {
				sink.writeError(connCtx, err.Error())
				_ = conn.Close(websocket.StatusInternalError, "failed to start session")
				return
			}
			if err := sink.writeJSON(connCtx, wsTypeOnlyFrame{Type: "session.updated"}); err != nil {
				return
			}

		case "input_audio_buffer.append":
			if sess == nil {
				sink.writeError(connCtx, "session not initialized")
				_ = conn.Close(websocket.StatusPolicyViolation, "session not initialized")
				return
			}
			if msg.Audio == "" {
				continue
			}
			if err := sess.PushAudio(connCtx, asr.AudioChunk{Base64PCM: msg.Audio}); err != nil {
				committed = true
				_, waitErr := sess.Wait()
				if waitErr != nil {
					sink.writeError(connCtx, waitErr.Error())
				} else {
					sink.writeError(connCtx, err.Error())
				}
				_ = conn.Close(websocket.StatusInternalError, "dictation failed")
				return
			}

		case "input_audio_buffer.commit":
			if sess == nil {
				sink.writeError(connCtx, "session not initialized")
				_ = conn.Close(websocket.StatusPolicyViolation, "session not initialized")
				return
			}
			committed = true
			sess.Commit()
			summary, err := sess.Wait()
			if err != nil {
				if connCtx.Err() == nil {
					sink.writeError(connCtx, err.Error())
				}
				_ = conn.Close(websocket.StatusInternalError, "dictation failed")
				return
			}
			h.logger.Info("dictation completed",
				"profile", string(profile),
				"emit", string(emit),
				"model", summary.Model,
				"protocol", string(summary.Protocol),
				"prewarm_hit", summary.PrewarmHit,
				"connect_ms", summary.ConnectMS,
				"finish_ms", summary.FinishMS,
				"audio_chunks", summary.AudioChunks,
				"max_backlog", summary.MaxBacklog,
				"final_segments", summary.FinalSegments,
				"end_reason", summary.EndReason,
			)
			_ = conn.Close(websocket.StatusNormalClosure, "")
			return
		}
	}
}
