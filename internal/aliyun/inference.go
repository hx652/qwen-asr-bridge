package aliyun

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log/slog"
	"time"

	"github.com/coder/websocket"

	"qwen-asr-bridge/internal/asr"
)

const inferenceSampleRate = 16000

func buildInferenceURL(baseWS string) (string, error) {
	return joinEndpointURL(baseWS, "/api-ws/v1/inference")
}

type inferenceHeader struct {
	Action       string `json:"action,omitempty"`
	TaskID       string `json:"task_id,omitempty"`
	Streaming    string `json:"streaming,omitempty"`
	Event        string `json:"event,omitempty"`
	ErrorCode    string `json:"error_code,omitempty"`
	ErrorMessage string `json:"error_message,omitempty"`
}

type inferenceRunTaskMsg struct {
	Header  inferenceHeader     `json:"header"`
	Payload inferenceRunPayload `json:"payload"`
}

type inferenceRunPayload struct {
	TaskGroup  string              `json:"task_group"`
	Task       string              `json:"task"`
	Function   string              `json:"function"`
	Model      string              `json:"model"`
	Parameters inferenceParameters `json:"parameters"`
	Input      struct{}            `json:"input"`
}

type inferenceParameters struct {
	Format             string         `json:"format"`
	SampleRate         int            `json:"sample_rate"`
	LanguageHints      []string       `json:"language_hints,omitempty"`
	Vocabulary         map[string]int `json:"vocabulary,omitempty"`
	VocabularyID       string         `json:"vocabulary_id,omitempty"`
	EnableITN          *bool          `json:"enable_itn,omitempty"`
	MaxSentenceSilence *int           `json:"max_sentence_silence,omitempty"`
}

type inferenceFinishTaskMsg struct {
	Header  inferenceHeader `json:"header"`
	Payload struct {
		Input struct{} `json:"input"`
	} `json:"payload"`
}

type inferenceServerMsg struct {
	Header  inferenceHeader `json:"header"`
	Payload struct {
		Output struct {
			Sentence *struct {
				Text        string `json:"text"`
				SentenceEnd bool   `json:"sentence_end"`
			} `json:"sentence"`
		} `json:"output"`
	} `json:"payload"`
}

func buildInferenceRunTask(taskID string, req asr.StreamParams) ([]byte, error) {
	params := inferenceParameters{
		Format:             "pcm",
		SampleRate:         inferenceSampleRate,
		VocabularyID:       req.VocabularyID,
		EnableITN:          req.EnableITN,
		MaxSentenceSilence: req.MaxSentenceSilenceMS,
	}
	if len(req.LanguageHints) > 0 {
		params.LanguageHints = req.LanguageHints
	}
	if len(req.Vocabulary) > 0 {
		params.Vocabulary = req.Vocabulary
	}

	msg := inferenceRunTaskMsg{
		Header: inferenceHeader{
			Action:    "run-task",
			TaskID:    taskID,
			Streaming: "duplex",
		},
		Payload: inferenceRunPayload{
			TaskGroup:  "audio",
			Task:       "asr",
			Function:   "recognition",
			Model:      req.Model,
			Parameters: params,
		},
	}
	return json.Marshal(msg)
}

func initInferenceSession(ctx context.Context, conn *wsConn, req asr.StreamParams) (string, error) {
	taskID := randomHexID("", 16) // 32 hex characters
	payload, err := buildInferenceRunTask(taskID, req)
	if err != nil {
		return "", err
	}
	if err := conn.writeText(ctx, payload); err != nil {
		return "", classifyTransportErr(ctx, err, "send run-task")
	}

	for {
		frame, err := conn.readFrame(ctx)
		if err != nil {
			return "", classifyTransportErr(ctx, err, "wait task-started")
		}
		if frame.typ != websocket.MessageText {
			return "", fmt.Errorf("%w: unexpected binary frame during inference init", asr.ErrUpstreamProtocol)
		}
		var msg inferenceServerMsg
		if err := json.Unmarshal(frame.data, &msg); err != nil {
			return "", fmt.Errorf("%w: invalid inference JSON during init: %v", asr.ErrUpstreamProtocol, err)
		}
		switch msg.Header.Event {
		case "task-started":
			return taskID, nil
		case "task-failed":
			return "", classifyUpstreamError(msg.Header.ErrorCode, msg.Header.ErrorMessage)
		default:
			// Ignore any preamble events until task-started or task-failed.
		}
	}
}

func newInferenceSession(conn *wsConn, taskID string, finishTimeout time.Duration, logger *slog.Logger) asr.StreamSession {
	return newBaseSession(
		conn,
		finishTimeout,
		logger,
		func(ctx context.Context, chunk asr.AudioChunk) error {
			pcm, err := base64.StdEncoding.DecodeString(chunk.Base64PCM)
			if err != nil {
				return fmt.Errorf("%w: invalid base64 audio chunk: %v", asr.ErrInvalidConfig, err)
			}
			return conn.writeBinary(ctx, pcm)
		},
		func(ctx context.Context) error {
			msg := inferenceFinishTaskMsg{
				Header: inferenceHeader{
					Action:    "finish-task",
					TaskID:    taskID,
					Streaming: "duplex",
				},
			}
			b, err := json.Marshal(msg)
			if err != nil {
				return err
			}
			return conn.writeText(ctx, b)
		},
		parseInferenceFrame,
	)
}

func parseInferenceFrame(frame wsFrame) ([]asr.StreamEvent, bool, error) {
	if frame.typ != websocket.MessageText {
		return nil, false, fmt.Errorf("%w: unexpected binary frame from inference upstream", asr.ErrUpstreamProtocol)
	}
	return parseInferenceEvent(frame.data)
}

func parseInferenceEvent(data []byte) ([]asr.StreamEvent, bool, error) {
	var msg inferenceServerMsg
	if err := json.Unmarshal(data, &msg); err != nil {
		return nil, false, fmt.Errorf("%w: invalid inference event JSON: %v", asr.ErrUpstreamProtocol, err)
	}

	switch msg.Header.Event {
	case "result-generated":
		s := msg.Payload.Output.Sentence
		if s == nil {
			return nil, false, nil
		}
		if s.SentenceEnd {
			return []asr.StreamEvent{asr.FinalSegment{Text: s.Text}}, false, nil
		}
		return []asr.StreamEvent{asr.PartialSegment{Text: s.Text}}, false, nil
	case "task-finished":
		return nil, true, nil
	case "task-failed":
		return nil, false, classifyUpstreamError(msg.Header.ErrorCode, msg.Header.ErrorMessage)
	default:
		return nil, false, nil
	}
}
