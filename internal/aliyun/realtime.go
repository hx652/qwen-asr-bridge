package aliyun

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/url"
	"time"

	"github.com/coder/websocket"

	"qwen-asr-bridge/internal/asr"
)

const realtimeSampleRate = 16000

func buildRealtimeURL(baseWS, model string) (string, error) {
	return joinEndpointURL(baseWS, "/api-ws/v1/realtime?model="+url.QueryEscape(model))
}

type realtimeSessionUpdate struct {
	EventID string                    `json:"event_id"`
	Type    string                    `json:"type"`
	Session realtimeSessionUpdateBody `json:"session"`
}

type realtimeSessionUpdateBody struct {
	InputAudioFormat        string                     `json:"input_audio_format"`
	SampleRate              int                        `json:"sample_rate"`
	TurnDetection           json.RawMessage            `json:"turn_detection,omitempty"`
	InputAudioTranscription *realtimeTranscriptionSpec `json:"input_audio_transcription,omitempty"`
}

type realtimeServerVAD struct {
	Type              string   `json:"type"`
	Threshold         *float64 `json:"threshold,omitempty"`
	SilenceDurationMS *int     `json:"silence_duration_ms,omitempty"`
}

type realtimeTranscriptionSpec struct {
	Language string          `json:"language,omitempty"`
	Corpus   *realtimeCorpus `json:"corpus,omitempty"`
}

type realtimeCorpus struct {
	Text string `json:"text"`
}

type realtimeAppendAudio struct {
	EventID string `json:"event_id"`
	Type    string `json:"type"`
	Audio   string `json:"audio"`
}

type realtimeFinishEvent struct {
	EventID string `json:"event_id"`
	Type    string `json:"type"`
}

type realtimeServerEvent struct {
	Type       string `json:"type"`
	Text       string `json:"text"`
	Stash      string `json:"stash"`
	Transcript string `json:"transcript"`
	Error      *struct {
		Type    string `json:"type"`
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func buildRealtimeSessionUpdate(req asr.StreamParams) ([]byte, error) {
	body := realtimeSessionUpdateBody{
		InputAudioFormat: "pcm",
		SampleRate:       realtimeSampleRate,
	}

	switch req.TurnDetection {
	case asr.TurnDetectionManual:
		body.TurnDetection = json.RawMessage("null")
	case asr.TurnDetectionServerVAD:
		vad := realtimeServerVAD{
			Type:              "server_vad",
			Threshold:         req.VADThreshold,
			SilenceDurationMS: req.VADSilenceDurationMS,
		}
		raw, err := json.Marshal(vad)
		if err != nil {
			return nil, fmt.Errorf("%w: marshal turn_detection: %v", asr.ErrInvalidConfig, err)
		}
		body.TurnDetection = raw
	case asr.TurnDetectionDefault:
		// Omit turn_detection so upstream uses its native default.
	default:
		return nil, fmt.Errorf("%w: unsupported turn detection mode %q", asr.ErrInvalidConfig, req.TurnDetection)
	}

	if req.Language != "" || req.CorpusText != "" {
		spec := &realtimeTranscriptionSpec{
			Language: req.Language,
		}
		if req.CorpusText != "" {
			spec.Corpus = &realtimeCorpus{Text: req.CorpusText}
		}
		body.InputAudioTranscription = spec
	}

	msg := realtimeSessionUpdate{
		EventID: randomHexID("evt_", 8),
		Type:    "session.update",
		Session: body,
	}
	return json.Marshal(msg)
}

func initRealtimeSession(ctx context.Context, conn *wsConn, req asr.StreamParams) error {
	payload, err := buildRealtimeSessionUpdate(req)
	if err != nil {
		return err
	}
	if err := conn.writeText(ctx, payload); err != nil {
		return classifyTransportErr(ctx, err, "send session.update")
	}

	for {
		frame, err := conn.readFrame(ctx)
		if err != nil {
			return classifyTransportErr(ctx, err, "wait session.updated")
		}
		if frame.typ != websocket.MessageText {
			return fmt.Errorf("%w: unexpected binary frame during realtime init", asr.ErrUpstreamProtocol)
		}
		var ev realtimeServerEvent
		if err := json.Unmarshal(frame.data, &ev); err != nil {
			return fmt.Errorf("%w: invalid realtime JSON during init: %v", asr.ErrUpstreamProtocol, err)
		}
		switch ev.Type {
		case "session.updated":
			return nil
		case "error":
			code, msg := extractRealtimeError(ev)
			return classifyUpstreamError(code, msg)
		default:
			// Ignore session.created and any other informational preamble events.
		}
	}
}

func newRealtimeSession(conn *wsConn, finishTimeout time.Duration, logger *slog.Logger) asr.StreamSession {
	return newBaseSession(
		conn,
		finishTimeout,
		logger,
		func(ctx context.Context, chunk asr.AudioChunk) error {
			msg := realtimeAppendAudio{
				EventID: randomHexID("evt_", 8),
				Type:    "input_audio_buffer.append",
				Audio:   chunk.Base64PCM,
			}
			b, err := json.Marshal(msg)
			if err != nil {
				return err
			}
			return conn.writeText(ctx, b)
		},
		func(ctx context.Context) error {
			msg := realtimeFinishEvent{
				EventID: randomHexID("evt_", 8),
				Type:    "session.finish",
			}
			b, err := json.Marshal(msg)
			if err != nil {
				return err
			}
			return conn.writeText(ctx, b)
		},
		parseRealtimeFrame,
	)
}

func parseRealtimeFrame(frame wsFrame) ([]asr.StreamEvent, bool, error) {
	if frame.typ != websocket.MessageText {
		return nil, false, fmt.Errorf("%w: unexpected binary frame from realtime upstream", asr.ErrUpstreamProtocol)
	}
	return parseRealtimeEvent(frame.data)
}

func parseRealtimeEvent(data []byte) ([]asr.StreamEvent, bool, error) {
	var ev realtimeServerEvent
	if err := json.Unmarshal(data, &ev); err != nil {
		return nil, false, fmt.Errorf("%w: invalid realtime event JSON: %v", asr.ErrUpstreamProtocol, err)
	}

	switch ev.Type {
	case "conversation.item.input_audio_transcription.text":
		return []asr.StreamEvent{asr.PartialSegment{Text: ev.Text + ev.Stash}}, false, nil
	case "conversation.item.input_audio_transcription.completed":
		return []asr.StreamEvent{asr.FinalSegment{Text: ev.Transcript}}, false, nil
	case "session.finished":
		return nil, true, nil
	case "error":
		code, msg := extractRealtimeError(ev)
		return nil, false, classifyUpstreamError(code, msg)
	default:
		return nil, false, nil
	}
}

func extractRealtimeError(ev realtimeServerEvent) (string, string) {
	if ev.Error == nil {
		return "", "upstream realtime error"
	}
	code := ev.Error.Code
	if code == "" {
		code = ev.Error.Type
	}
	return code, ev.Error.Message
}
