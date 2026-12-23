package aliyun

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
)

const (
	nativeBatchPath = "/api/v1/services/aigc/multimodal-generation/generation"
	compatBatchPath = "/compatible-mode/v1/chat/completions"

	noWordsMarker = "ASR_RESPONSE_HAVE_NO_WORDS"
)

// Transcribe executes a stateless synchronous ASR request against the Native or
// Compat HTTP endpoint determined by the configured model catalog.
//
// Guarantees:
//   - Native HTTP 400 with "ASR_RESPONSE_HAVE_NO_WORDS" in message is normalized to
//     BatchResult{Text: ""}, nil (silent success).
//   - Upstream 401/403, 429, and 502/503/504 are mapped to asr.ErrUpstreamAuth,
//     asr.ErrUpstreamRateLimit, and asr.ErrUpstreamUnavailable respectively.
func (c *Client) Transcribe(ctx context.Context, req asr.BatchRequest) (asr.BatchResult, error) {
	if c.isClosed() {
		return asr.BatchResult{}, asr.ErrClientClosed
	}

	// Input validation and model catalog lookup.
	if len(req.Audio) == 0 {
		return asr.BatchResult{}, fmt.Errorf("%w: empty audio payload", asr.ErrInvalidConfig)
	}
	modelCfg, err := c.state.cfg.ResolveModel(req.Model, asr.EntryBatch)
	if err != nil {
		return asr.BatchResult{}, err
	}

	reqCtx, cancel := withOptionalTimeout(ctx, c.state.cfg.Upstream.BatchTimeout)
	defer cancel()

	switch modelCfg.Protocol {
	case asr.ProtocolNative:
		return c.transcribeNative(ctx, reqCtx, req, modelCfg)
	case asr.ProtocolCompat:
		return c.transcribeCompat(ctx, reqCtx, req, modelCfg)
	default:
		return asr.BatchResult{}, fmt.Errorf("%w: unsupported batch protocol %q", asr.ErrInvalidConfig, modelCfg.Protocol)
	}
}

type batchASROptions struct {
	Language      string         `json:"language,omitempty"`
	LanguageHints []string       `json:"language_hints,omitempty"`
	EnableITN     *bool          `json:"enable_itn,omitempty"`
	Vocabulary    map[string]int `json:"vocabulary,omitempty"`
}

func buildBatchASROptions(req asr.BatchRequest, modelCfg config.ModelConfig) *batchASROptions {
	lang := req.Language
	if lang == "" {
		lang = modelCfg.Language
	}
	opts := &batchASROptions{
		Language:  lang,
		EnableITN: modelCfg.EnableITN,
	}
	if len(modelCfg.LanguageHints) > 0 {
		opts.LanguageHints = modelCfg.LanguageHints
	}
	if len(modelCfg.Vocabulary) > 0 {
		opts.Vocabulary = modelCfg.Vocabulary
	}
	if opts.Language == "" && len(opts.LanguageHints) == 0 && opts.EnableITN == nil && len(opts.Vocabulary) == 0 {
		return nil
	}
	return opts
}

func batchSystemText(req asr.BatchRequest, modelCfg config.ModelConfig) string {
	if req.Hotwords != "" {
		return req.Hotwords
	}
	return modelCfg.Prompt
}

func buildAudioDataURI(contentType string, audio []byte) string {
	mime := strings.TrimSpace(strings.SplitN(contentType, ";", 2)[0])
	if mime == "" {
		mime = "audio/wav"
	}
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(audio)
}

func detectAudioFormat(filename, contentType string) string {
	mime := strings.ToLower(strings.TrimSpace(strings.SplitN(contentType, ";", 2)[0]))
	switch mime {
	case "audio/wav", "audio/x-wav", "audio/wave":
		return "wav"
	case "audio/ogg", "audio/opus":
		return "ogg"
	case "audio/mpeg", "audio/mp3":
		return "mp3"
	case "audio/flac":
		return "flac"
	case "audio/mp4", "audio/m4a", "audio/aac":
		return "m4a"
	case "audio/webm":
		return "webm"
	}
	lower := strings.ToLower(strings.TrimSpace(filename))
	if idx := strings.LastIndex(lower, "."); idx >= 0 && idx+1 < len(lower) {
		switch ext := lower[idx+1:]; ext {
		case "wav", "ogg", "opus", "mp3", "flac", "m4a", "webm", "pcm":
			return ext
		}
	}
	return "wav"
}

type nativeRequest struct {
	Model      string       `json:"model"`
	Input      nativeInput  `json:"input"`
	Parameters nativeParams `json:"parameters"`
}

type nativeInput struct {
	Messages []nativeMessage `json:"messages"`
}

type nativeMessage struct {
	Role    string              `json:"role"`
	Content []nativeContentItem `json:"content"`
}

type nativeContentItem struct {
	Type       string            `json:"type"`
	Text       string            `json:"text,omitempty"`
	InputAudio *nativeInputAudio `json:"input_audio,omitempty"`
}

type nativeInputAudio struct {
	Data string `json:"data"`
}

type nativeParams struct {
	Format        string         `json:"format"`
	EnableITN     *bool          `json:"enable_itn,omitempty"`
	LanguageHints []string       `json:"language_hints,omitempty"`
	Vocabulary    map[string]int `json:"vocabulary,omitempty"`
}

type nativeResponse struct {
	Code     string `json:"code"`
	Sentence *struct {
		Text string `json:"text"`
	} `json:"sentence"`
	Output *struct {
		Text     string `json:"text"`
		Sentence *struct {
			Text string `json:"text"`
		} `json:"sentence"`
		Choices []struct {
			Message struct {
				Content json.RawMessage `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	} `json:"output"`
}

func (c *Client) transcribeNative(parentCtx, reqCtx context.Context, req asr.BatchRequest, modelCfg config.ModelConfig) (asr.BatchResult, error) {
	endpoint, err := joinEndpointURL(c.state.cfg.Upstream.BaseHTTP, nativeBatchPath)
	if err != nil {
		return asr.BatchResult{}, err
	}

	var messages []nativeMessage
	if prompt := strings.TrimSpace(batchSystemText(req, modelCfg)); prompt != "" {
		messages = append(messages, nativeMessage{
			Role:    "user",
			Content: []nativeContentItem{{Type: "input_text", Text: prompt}},
		})
	}
	messages = append(messages, nativeMessage{
		Role: "user",
		Content: []nativeContentItem{{
			Type:       "input_audio",
			InputAudio: &nativeInputAudio{Data: buildAudioDataURI(req.ContentType, req.Audio)},
		}},
	})

	var langHints []string
	if req.Language != "" {
		langHints = []string{req.Language}
	} else if len(modelCfg.LanguageHints) > 0 {
		langHints = modelCfg.LanguageHints
	} else if modelCfg.Language != "" {
		langHints = []string{modelCfg.Language}
	}

	params := nativeParams{
		Format:        detectAudioFormat(req.Filename, req.ContentType),
		EnableITN:     modelCfg.EnableITN,
		LanguageHints: langHints,
	}
	if len(modelCfg.Vocabulary) > 0 {
		params.Vocabulary = modelCfg.Vocabulary
	}

	payload := nativeRequest{
		Model:      req.Model,
		Input:      nativeInput{Messages: messages},
		Parameters: params,
	}

	status, respBody, err := c.doBatchJSONPost(parentCtx, reqCtx, endpoint, payload)
	if err != nil {
		return asr.BatchResult{}, err
	}

	// DashScope returns HTTP 400 with ASR_RESPONSE_HAVE_NO_WORDS for silence / no speech.
	if status == http.StatusBadRequest && containsNoWordsMessage(respBody) {
		return asr.BatchResult{Text: ""}, nil
	}
	if status < 200 || status >= 300 {
		return asr.BatchResult{}, classifyHTTPStatus(status, extractHTTPErrorMessage(respBody))
	}

	var parsed nativeResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return asr.BatchResult{}, fmt.Errorf("%w: invalid native batch JSON: %v", asr.ErrUpstreamProtocol, err)
	}
	if parsed.Code == noWordsMarker {
		return asr.BatchResult{Text: ""}, nil
	}
	switch {
	case parsed.Sentence != nil && parsed.Sentence.Text != "":
		return asr.BatchResult{Text: parsed.Sentence.Text}, nil
	case parsed.Output != nil && parsed.Output.Sentence != nil && parsed.Output.Sentence.Text != "":
		return asr.BatchResult{Text: parsed.Output.Sentence.Text}, nil
	case parsed.Output != nil && parsed.Output.Text != "":
		return asr.BatchResult{Text: parsed.Output.Text}, nil
	case parsed.Output != nil && len(parsed.Output.Choices) > 0:
		return asr.BatchResult{Text: extractFlexibleContent(parsed.Output.Choices[0].Message.Content)}, nil
	case parsed.Output != nil || parsed.Sentence != nil:
		return asr.BatchResult{Text: ""}, nil
	default:
		return asr.BatchResult{}, fmt.Errorf("%w: native batch response missing output", asr.ErrUpstreamProtocol)
	}
}

func extractFlexibleContent(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return ""
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err == nil {
		return s
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(trimmed, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			sb.WriteString(p.Text)
		}
		return sb.String()
	}
	return ""
}

type compatRequest struct {
	Model      string           `json:"model"`
	Messages   []compatMessage  `json:"messages"`
	Stream     bool             `json:"stream"`
	ASROptions *batchASROptions `json:"asr_options,omitempty"`
}

type compatMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type compatContentPart struct {
	Type       string            `json:"type"`
	InputAudio *compatInputAudio `json:"input_audio,omitempty"`
}

type compatInputAudio struct {
	Data string `json:"data"`
}

type compatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

func (c *Client) transcribeCompat(parentCtx, reqCtx context.Context, req asr.BatchRequest, modelCfg config.ModelConfig) (asr.BatchResult, error) {
	endpoint, err := joinEndpointURL(c.state.cfg.Upstream.BaseHTTP, compatBatchPath)
	if err != nil {
		return asr.BatchResult{}, err
	}

	var messages []compatMessage
	if sys := batchSystemText(req, modelCfg); sys != "" {
		messages = append(messages, compatMessage{
			Role:    "system",
			Content: sys,
		})
	}
	messages = append(messages, compatMessage{
		Role: "user",
		Content: []compatContentPart{
			{
				Type: "input_audio",
				InputAudio: &compatInputAudio{
					Data: buildAudioDataURI(req.ContentType, req.Audio),
				},
			},
		},
	})

	payload := compatRequest{
		Model:      req.Model,
		Messages:   messages,
		Stream:     false,
		ASROptions: buildBatchASROptions(req, modelCfg),
	}

	status, respBody, err := c.doBatchJSONPost(parentCtx, reqCtx, endpoint, payload)
	if err != nil {
		return asr.BatchResult{}, err
	}
	if status < 200 || status >= 300 {
		return asr.BatchResult{}, classifyHTTPStatus(status, extractHTTPErrorMessage(respBody))
	}

	var parsed compatResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return asr.BatchResult{}, fmt.Errorf("%w: invalid compat batch JSON: %v", asr.ErrUpstreamProtocol, err)
	}
	if len(parsed.Choices) == 0 {
		return asr.BatchResult{}, fmt.Errorf("%w: compat batch response missing choices", asr.ErrUpstreamProtocol)
	}
	return asr.BatchResult{Text: parsed.Choices[0].Message.Content}, nil
}

func (c *Client) doBatchJSONPost(parentCtx, reqCtx context.Context, endpoint string, body any) (int, []byte, error) {
	encoded, err := json.Marshal(body)
	if err != nil {
		return 0, nil, fmt.Errorf("%w: marshal batch request: %v", asr.ErrInvalidConfig, err)
	}

	httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(encoded))
	if err != nil {
		return 0, nil, fmt.Errorf("%w: build batch request: %v", asr.ErrInvalidConfig, err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.state.cfg.Upstream.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.state.cfg.Upstream.APIKey)
	}

	resp, err := c.state.httpClient.Do(httpReq)
	if err != nil {
		if parentCtx.Err() != nil {
			return 0, nil, parentCtx.Err()
		}
		if errors.Is(err, context.DeadlineExceeded) {
			return 0, nil, fmt.Errorf("%w: batch request timeout: %v", asr.ErrUpstreamUnavailable, err)
		}
		return 0, nil, fmt.Errorf("%w: batch request failed: %v", asr.ErrUpstreamUnavailable, err)
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(io.LimitReader(resp.Body, maxWSMessageBytes))
	if err != nil {
		if parentCtx.Err() != nil {
			return 0, nil, parentCtx.Err()
		}
		return 0, nil, fmt.Errorf("%w: read batch response: %v", asr.ErrUpstreamUnavailable, err)
	}
	return resp.StatusCode, respBody, nil
}

type upstreamErrorEnvelope struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Error   *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func extractHTTPErrorMessage(body []byte) string {
	var env upstreamErrorEnvelope
	if err := json.Unmarshal(body, &env); err == nil {
		if env.Message != "" {
			if env.Code != "" {
				return env.Code + ": " + env.Message
			}
			return env.Message
		}
		if env.Error != nil && env.Error.Message != "" {
			if env.Error.Code != "" {
				return env.Error.Code + ": " + env.Error.Message
			}
			return env.Error.Message
		}
	}
	return strings.TrimSpace(string(body))
}

func containsNoWordsMessage(body []byte) bool {
	var env upstreamErrorEnvelope
	if err := json.Unmarshal(body, &env); err != nil {
		return false
	}
	if strings.Contains(env.Message, noWordsMarker) {
		return true
	}
	if env.Error != nil && strings.Contains(env.Error.Message, noWordsMarker) {
		return true
	}
	return false
}
