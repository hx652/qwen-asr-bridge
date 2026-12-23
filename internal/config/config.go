package config

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"
	"time"

	"github.com/pelletier/go-toml/v2"

	"qwen-asr-bridge/internal/asr"
)

const (
	defaultListenAddr        = "0.0.0.0:8080"
	defaultShutdownTimeout   = 10 * time.Second
	defaultBaseHTTP          = "https://maas.qianwenaiapi.com"
	defaultBaseWS            = "wss://maas.qianwenaiapi.com"
	defaultDialTimeout       = 5 * time.Second
	defaultInitTimeout       = 5 * time.Second
	defaultFinishTimeout     = 15 * time.Second
	defaultBatchTimeout      = 60 * time.Second
	defaultEmitMode          = "final"
	defaultAudioBufferChunks = 80
	defaultMaxConcurrent     = 8
	defaultPrewarmModel      = "qwen3-asr-flash-realtime"
	defaultPrewarmIdleTTL    = 180 * time.Second
	defaultPrewarmPing       = 20 * time.Second
	defaultMaxAudioBytes     = 25 << 20 // 25 MiB
	defaultLogLevel          = "info"
)

func builtInModels() map[string]ModelConfig {
	return map[string]ModelConfig{
		// Streaming models
		"qwen3-asr-flash-realtime": {
			Protocol: asr.ProtocolRealtime,
			Entry:    asr.EntryStreaming,
			BuiltIn:  true,
		},
		"qwen-audio-3.1-asr-flash-streaming": {
			Protocol: asr.ProtocolInference,
			Entry:    asr.EntryStreaming,
			BuiltIn:  true,
		},
		"qwen-audio-3.1-asr-flash-message": {
			Protocol: asr.ProtocolInference,
			Entry:    asr.EntryStreaming,
			BuiltIn:  true,
		},
		"fun-asr-realtime": {
			Protocol: asr.ProtocolInference,
			Entry:    asr.EntryStreaming,
			BuiltIn:  true,
		},
		"paraformer-realtime-v2": {
			Protocol: asr.ProtocolInference,
			Entry:    asr.EntryStreaming,
			BuiltIn:  true,
		},
		// Batch models
		"qwen-audio-3.1-asr-flash": {
			Protocol: asr.ProtocolNative,
			Entry:    asr.EntryBatch,
			BuiltIn:  true,
		},
		"fun-asr-flash-2026-06-15": {
			Protocol: asr.ProtocolNative,
			Entry:    asr.EntryBatch,
			BuiltIn:  true,
		},
		"qwen-audio-3.0-asr-flash": {
			Protocol: asr.ProtocolNative,
			Entry:    asr.EntryBatch,
			BuiltIn:  true,
		},
		"qwen3-asr-flash": {
			Protocol: asr.ProtocolCompat,
			Entry:    asr.EntryBatch,
			BuiltIn:  true,
		},
	}
}

func defaultConfig() *Config {
	return &Config{
		Server: ServerConfig{
			ListenAddr:      defaultListenAddr,
			APIKey:          "",
			ShutdownTimeout: defaultShutdownTimeout,
		},
		Upstream: UpstreamConfig{
			BaseHTTP:      defaultBaseHTTP,
			BaseWS:        defaultBaseWS,
			DialTimeout:   defaultDialTimeout,
			InitTimeout:   defaultInitTimeout,
			FinishTimeout: defaultFinishTimeout,
			BatchTimeout:  defaultBatchTimeout,
		},
		Streaming: StreamingConfig{
			DefaultEmitMode:   defaultEmitMode,
			AudioBufferChunks: defaultAudioBufferChunks,
			MaxConcurrent:     defaultMaxConcurrent,
		},
		Prewarm: PrewarmConfig{
			Mode:             PrewarmFollow,
			Model:            defaultPrewarmModel,
			IdleTTL:          defaultPrewarmIdleTTL,
			PingInterval:     defaultPrewarmPing,
			DeepRealtimeInit: false,
		},
		Batch: BatchConfig{
			MaxAudioBytes: defaultMaxAudioBytes,
		},
		Logging: LoggingConfig{
			Level: defaultLogLevel,
		},
		Models: builtInModels(),
	}
}

func loadConfig(path string) (*Config, error) {
	cfg := defaultConfig()

	if path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil, fmt.Errorf("%w: %s", ErrConfigNotFound, path)
			}
			return nil, fmt.Errorf("%w: read %s: %v", ErrConfigInvalid, path, err)
		}

		var raw rawConfig
		dec := toml.NewDecoder(bytes.NewReader(data))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&raw); err != nil && !errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("%w: decode %s: %v", ErrConfigInvalid, path, err)
		}

		if err := applyRawConfig(cfg, &raw); err != nil {
			return nil, err
		}
	}

	resolveEnv(cfg)

	if err := validateConfig(cfg); err != nil {
		return nil, err
	}
	return cfg, nil
}

func (c *Config) resolveModel(model string, expectedEntry asr.EntryKind) (ModelConfig, error) {
	if c == nil || c.Models == nil {
		return ModelConfig{}, fmt.Errorf("%w: %q", asr.ErrUnknownModel, model)
	}
	mc, ok := c.Models[model]
	if !ok {
		return ModelConfig{}, fmt.Errorf("%w: %q", asr.ErrUnknownModel, model)
	}
	if mc.Entry != expectedEntry {
		return ModelConfig{}, fmt.Errorf("%w: model %q has entry %q, want %q", asr.ErrEntryMismatch, model, mc.Entry, expectedEntry)
	}
	return cloneModelConfig(mc), nil
}

func (c *Config) buildStreamParams(model string) (asr.StreamParams, error) {
	mc, err := c.resolveModel(model, asr.EntryStreaming)
	if err != nil {
		return asr.StreamParams{}, err
	}
	return asr.StreamParams{
		Model:                model,
		Protocol:             mc.Protocol,
		Language:             mc.Language,
		LanguageHints:        slices.Clone(mc.LanguageHints),
		CorpusText:           mc.CorpusText,
		Vocabulary:           maps.Clone(mc.Vocabulary),
		VocabularyID:         mc.VocabularyID,
		EnableITN:            clonePtr(mc.EnableITN),
		TurnDetection:        mc.TurnDetection,
		VADThreshold:         clonePtr(mc.VADThreshold),
		VADSilenceDurationMS: clonePtr(mc.VADSilenceDurationMS),
		MaxSentenceSilenceMS: clonePtr(mc.MaxSentenceSilenceMS),
	}, nil
}

// TOML decoding schema using pointers so omitted fields remain at defaults.
type rawConfig struct {
	Server    rawServerConfig           `toml:"server"`
	Upstream  rawUpstreamConfig         `toml:"upstream"`
	Streaming rawStreamingConfig        `toml:"streaming"`
	Prewarm   rawPrewarmConfig          `toml:"prewarm"`
	Batch     rawBatchConfig            `toml:"batch"`
	Logging   rawLoggingConfig          `toml:"logging"`
	Models    map[string]rawModelConfig `toml:"models"`
}

type rawServerConfig struct {
	ListenAddr      *string `toml:"listen_addr"`
	APIKey          *string `toml:"api_key"`
	ShutdownTimeout *string `toml:"shutdown_timeout"`
}

type rawUpstreamConfig struct {
	BaseHTTP      *string `toml:"base_http"`
	BaseWS        *string `toml:"base_ws"`
	APIKey        *string `toml:"api_key"`
	APIKeyEnv     *string `toml:"api_key_env"`
	DialTimeout   *string `toml:"dial_timeout"`
	InitTimeout   *string `toml:"init_timeout"`
	FinishTimeout *string `toml:"finish_timeout"`
	BatchTimeout  *string `toml:"batch_timeout"`
}

type rawStreamingConfig struct {
	DefaultEmitMode   *string `toml:"default_emit_mode"`
	AudioBufferChunks *int    `toml:"audio_buffer_chunks"`
	MaxConcurrent     *int    `toml:"max_concurrent"`
}

type rawPrewarmConfig struct {
	Mode             *string `toml:"mode"`
	Model            *string `toml:"model"`
	IdleTTL          *string `toml:"idle_ttl"`
	PingInterval     *string `toml:"ping_interval"`
	DeepRealtimeInit *bool   `toml:"deep_realtime_init"`
}

type rawBatchConfig struct {
	MaxAudioBytes *int64 `toml:"max_audio_bytes"`
}

type rawLoggingConfig struct {
	Level *string `toml:"level"`
}

type rawModelConfig struct {
	Protocol             *string        `toml:"protocol"`
	Entry                *string        `toml:"entry"`
	Language             *string        `toml:"language"`
	LanguageHints        *[]string      `toml:"language_hints"`
	CorpusText           *string        `toml:"corpus_text"`
	Vocabulary           map[string]int `toml:"vocabulary"`
	VocabularyID         *string        `toml:"vocabulary_id"`
	EnableITN            *bool          `toml:"enable_itn"`
	TurnDetection        *string        `toml:"turn_detection"`
	VADThreshold         *float64       `toml:"vad_threshold"`
	VADSilenceDurationMS *int           `toml:"vad_silence_duration_ms"`
	MaxSentenceSilenceMS *int           `toml:"max_sentence_silence_ms"`
	Prompt               *string        `toml:"prompt"`
}

func applyRawConfig(cfg *Config, raw *rawConfig) error {
	if raw.Server.ListenAddr != nil {
		cfg.Server.ListenAddr = *raw.Server.ListenAddr
	}
	if raw.Server.APIKey != nil {
		cfg.Server.APIKey = *raw.Server.APIKey
	}
	if err := applyDuration(&cfg.Server.ShutdownTimeout, raw.Server.ShutdownTimeout, "server.shutdown_timeout"); err != nil {
		return err
	}

	if raw.Upstream.BaseHTTP != nil {
		cfg.Upstream.BaseHTTP = *raw.Upstream.BaseHTTP
	}
	if raw.Upstream.BaseWS != nil {
		cfg.Upstream.BaseWS = *raw.Upstream.BaseWS
	}
	if raw.Upstream.APIKey != nil {
		cfg.Upstream.APIKey = *raw.Upstream.APIKey
	}
	if raw.Upstream.APIKeyEnv != nil {
		cfg.Upstream.APIKeyEnv = *raw.Upstream.APIKeyEnv
	}
	if err := applyDuration(&cfg.Upstream.DialTimeout, raw.Upstream.DialTimeout, "upstream.dial_timeout"); err != nil {
		return err
	}
	if err := applyDuration(&cfg.Upstream.InitTimeout, raw.Upstream.InitTimeout, "upstream.init_timeout"); err != nil {
		return err
	}
	if err := applyDuration(&cfg.Upstream.FinishTimeout, raw.Upstream.FinishTimeout, "upstream.finish_timeout"); err != nil {
		return err
	}
	if err := applyDuration(&cfg.Upstream.BatchTimeout, raw.Upstream.BatchTimeout, "upstream.batch_timeout"); err != nil {
		return err
	}

	if raw.Streaming.DefaultEmitMode != nil {
		cfg.Streaming.DefaultEmitMode = *raw.Streaming.DefaultEmitMode
	}
	if raw.Streaming.AudioBufferChunks != nil {
		cfg.Streaming.AudioBufferChunks = *raw.Streaming.AudioBufferChunks
	}
	if raw.Streaming.MaxConcurrent != nil {
		cfg.Streaming.MaxConcurrent = *raw.Streaming.MaxConcurrent
	}

	if raw.Prewarm.Mode != nil {
		cfg.Prewarm.Mode = PrewarmMode(*raw.Prewarm.Mode)
	}
	if raw.Prewarm.Model != nil {
		cfg.Prewarm.Model = *raw.Prewarm.Model
	}
	if err := applyDuration(&cfg.Prewarm.IdleTTL, raw.Prewarm.IdleTTL, "prewarm.idle_ttl"); err != nil {
		return err
	}
	if err := applyDuration(&cfg.Prewarm.PingInterval, raw.Prewarm.PingInterval, "prewarm.ping_interval"); err != nil {
		return err
	}
	if raw.Prewarm.DeepRealtimeInit != nil {
		cfg.Prewarm.DeepRealtimeInit = *raw.Prewarm.DeepRealtimeInit
	}

	if raw.Batch.MaxAudioBytes != nil {
		cfg.Batch.MaxAudioBytes = *raw.Batch.MaxAudioBytes
	}

	if raw.Logging.Level != nil {
		cfg.Logging.Level = *raw.Logging.Level
	}

	for name, rm := range raw.Models {
		if name == "" {
			return fmt.Errorf("%w: model name cannot be empty", ErrConfigInvalid)
		}
		if existing, ok := cfg.Models[name]; ok && existing.BuiltIn {
			// Built-in models allow parameter overrides but lock Protocol and Entry.
			if rm.Protocol != nil && asr.Protocol(*rm.Protocol) != existing.Protocol {
				return fmt.Errorf("%w: models.%s: cannot override protocol of built-in model (got %q, built-in %q)", ErrConfigInvalid, name, *rm.Protocol, existing.Protocol)
			}
			if rm.Entry != nil && asr.EntryKind(*rm.Entry) != existing.Entry {
				return fmt.Errorf("%w: models.%s: cannot override entry of built-in model (got %q, built-in %q)", ErrConfigInvalid, name, *rm.Entry, existing.Entry)
			}
			applyModelOverrides(&existing, rm)
			cfg.Models[name] = existing
			continue
		}

		// Custom models must declare a valid protocol; entry is derived from it.
		if rm.Protocol == nil || *rm.Protocol == "" {
			return fmt.Errorf("%w: models.%s: custom model must specify protocol", ErrConfigInvalid, name)
		}
		proto := asr.Protocol(*rm.Protocol)
		derivedEntry, ok := entryForProtocol(proto)
		if !ok {
			return fmt.Errorf("%w: models.%s: unknown protocol %q", ErrConfigInvalid, name, *rm.Protocol)
		}
		if rm.Entry != nil && *rm.Entry != "" && asr.EntryKind(*rm.Entry) != derivedEntry {
			return fmt.Errorf("%w: models.%s: entry %q does not match protocol %q (expected %q)", ErrConfigInvalid, name, *rm.Entry, proto, derivedEntry)
		}
		mc := ModelConfig{
			Protocol: proto,
			Entry:    derivedEntry,
			BuiltIn:  false,
		}
		applyModelOverrides(&mc, rm)
		cfg.Models[name] = mc
	}

	return nil
}

func applyModelOverrides(dst *ModelConfig, rm rawModelConfig) {
	if rm.Language != nil {
		dst.Language = *rm.Language
	}
	if rm.LanguageHints != nil {
		dst.LanguageHints = slices.Clone(*rm.LanguageHints)
	}
	if rm.CorpusText != nil {
		dst.CorpusText = *rm.CorpusText
	}
	if rm.Vocabulary != nil {
		dst.Vocabulary = maps.Clone(rm.Vocabulary)
	}
	if rm.VocabularyID != nil {
		dst.VocabularyID = *rm.VocabularyID
	}
	if rm.EnableITN != nil {
		dst.EnableITN = clonePtr(rm.EnableITN)
	}
	if rm.TurnDetection != nil {
		dst.TurnDetection = asr.TurnDetectionMode(*rm.TurnDetection)
	}
	if rm.VADThreshold != nil {
		dst.VADThreshold = clonePtr(rm.VADThreshold)
	}
	if rm.VADSilenceDurationMS != nil {
		dst.VADSilenceDurationMS = clonePtr(rm.VADSilenceDurationMS)
	}
	if rm.MaxSentenceSilenceMS != nil {
		dst.MaxSentenceSilenceMS = clonePtr(rm.MaxSentenceSilenceMS)
	}
	if rm.Prompt != nil {
		dst.Prompt = *rm.Prompt
	}
}

func applyDuration(dst *time.Duration, raw *string, field string) error {
	if raw == nil {
		return nil
	}
	d, err := time.ParseDuration(*raw)
	if err != nil {
		return fmt.Errorf("%w: %s: invalid duration %q: %v", ErrConfigInvalid, field, *raw, err)
	}
	*dst = d
	return nil
}

func resolveEnv(cfg *Config) {
	if cfg.Upstream.APIKey == "" {
		if cfg.Upstream.APIKeyEnv != "" {
			cfg.Upstream.APIKey = os.Getenv(cfg.Upstream.APIKeyEnv)
		} else if key := os.Getenv("DASHSCOPE_API_KEY"); key != "" {
			cfg.Upstream.APIKey = key
		} else {
			cfg.Upstream.APIKey = os.Getenv("QWEN_API_KEY")
		}
	}
	if cfg.Server.APIKey == "" {
		cfg.Server.APIKey = os.Getenv("BRIDGE_API_KEY")
	}
}

// validateConfig checks all enum values, positive durations/limits, and model catalog invariants.
func validateConfig(cfg *Config) error {
	if cfg.Server.ListenAddr == "" {
		return fmt.Errorf("%w: server.listen_addr must not be empty", ErrConfigInvalid)
	}
	if cfg.Server.ShutdownTimeout <= 0 {
		return fmt.Errorf("%w: server.shutdown_timeout must be positive", ErrConfigInvalid)
	}

	if cfg.Upstream.BaseHTTP == "" {
		return fmt.Errorf("%w: upstream.base_http must not be empty", ErrConfigInvalid)
	}
	if cfg.Upstream.BaseWS == "" {
		return fmt.Errorf("%w: upstream.base_ws must not be empty", ErrConfigInvalid)
	}
	if cfg.Upstream.DialTimeout <= 0 {
		return fmt.Errorf("%w: upstream.dial_timeout must be positive", ErrConfigInvalid)
	}
	if cfg.Upstream.InitTimeout <= 0 {
		return fmt.Errorf("%w: upstream.init_timeout must be positive", ErrConfigInvalid)
	}
	if cfg.Upstream.FinishTimeout <= 0 {
		return fmt.Errorf("%w: upstream.finish_timeout must be positive", ErrConfigInvalid)
	}
	if cfg.Upstream.BatchTimeout <= 0 {
		return fmt.Errorf("%w: upstream.batch_timeout must be positive", ErrConfigInvalid)
	}

	switch cfg.Streaming.DefaultEmitMode {
	case "final", "sentence":
	default:
		return fmt.Errorf("%w: streaming.default_emit_mode %q must be \"final\" or \"sentence\"", ErrConfigInvalid, cfg.Streaming.DefaultEmitMode)
	}
	if cfg.Streaming.AudioBufferChunks <= 0 {
		return fmt.Errorf("%w: streaming.audio_buffer_chunks must be positive", ErrConfigInvalid)
	}
	if cfg.Streaming.MaxConcurrent <= 0 {
		return fmt.Errorf("%w: streaming.max_concurrent must be positive", ErrConfigInvalid)
	}

	switch cfg.Prewarm.Mode {
	case PrewarmFollow, PrewarmFixed, PrewarmOff:
	default:
		return fmt.Errorf("%w: prewarm.mode %q must be \"follow\", \"fixed\", or \"off\"", ErrConfigInvalid, cfg.Prewarm.Mode)
	}
	if cfg.Prewarm.IdleTTL <= 0 {
		return fmt.Errorf("%w: prewarm.idle_ttl must be positive", ErrConfigInvalid)
	}
	if cfg.Prewarm.PingInterval <= 0 {
		return fmt.Errorf("%w: prewarm.ping_interval must be positive", ErrConfigInvalid)
	}
	if cfg.Prewarm.Mode != PrewarmOff {
		if cfg.Prewarm.Model == "" {
			return fmt.Errorf("%w: prewarm.model must not be empty when prewarm.mode is %q", ErrConfigInvalid, cfg.Prewarm.Mode)
		}
		mc, ok := cfg.Models[cfg.Prewarm.Model]
		if !ok {
			return fmt.Errorf("%w: prewarm.model %q is not registered in models", ErrConfigInvalid, cfg.Prewarm.Model)
		}
		if mc.Entry != asr.EntryStreaming {
			return fmt.Errorf("%w: prewarm.model %q must be a streaming model (got entry %q)", ErrConfigInvalid, cfg.Prewarm.Model, mc.Entry)
		}
	}

	if cfg.Batch.MaxAudioBytes <= 0 {
		return fmt.Errorf("%w: batch.max_audio_bytes must be positive", ErrConfigInvalid)
	}

	switch cfg.Logging.Level {
	case "debug", "info", "warn", "error":
	default:
		return fmt.Errorf("%w: logging.level %q must be \"debug\", \"info\", \"warn\", or \"error\"", ErrConfigInvalid, cfg.Logging.Level)
	}

	for name, mc := range cfg.Models {
		if name == "" {
			return fmt.Errorf("%w: model name cannot be empty", ErrConfigInvalid)
		}
		expectedEntry, ok := entryForProtocol(mc.Protocol)
		if !ok {
			return fmt.Errorf("%w: models.%s: invalid protocol %q", ErrConfigInvalid, name, mc.Protocol)
		}
		if mc.Entry != expectedEntry {
			return fmt.Errorf("%w: models.%s: entry %q does not match protocol %q", ErrConfigInvalid, name, mc.Entry, mc.Protocol)
		}
		switch mc.TurnDetection {
		case asr.TurnDetectionDefault, asr.TurnDetectionServerVAD, asr.TurnDetectionManual:
		default:
			return fmt.Errorf("%w: models.%s: invalid turn_detection %q", ErrConfigInvalid, name, mc.TurnDetection)
		}
		if mc.VADSilenceDurationMS != nil && *mc.VADSilenceDurationMS < 0 {
			return fmt.Errorf("%w: models.%s: vad_silence_duration_ms must be non-negative", ErrConfigInvalid, name)
		}
		if mc.MaxSentenceSilenceMS != nil && *mc.MaxSentenceSilenceMS < 0 {
			return fmt.Errorf("%w: models.%s: max_sentence_silence_ms must be non-negative", ErrConfigInvalid, name)
		}
	}

	return nil
}

func entryForProtocol(p asr.Protocol) (asr.EntryKind, bool) {
	switch p {
	case asr.ProtocolRealtime, asr.ProtocolInference:
		return asr.EntryStreaming, true
	case asr.ProtocolNative, asr.ProtocolCompat:
		return asr.EntryBatch, true
	default:
		return "", false
	}
}

func cloneModelConfig(mc ModelConfig) ModelConfig {
	mc.LanguageHints = slices.Clone(mc.LanguageHints)
	mc.Vocabulary = maps.Clone(mc.Vocabulary)
	mc.EnableITN = clonePtr(mc.EnableITN)
	mc.VADThreshold = clonePtr(mc.VADThreshold)
	mc.VADSilenceDurationMS = clonePtr(mc.VADSilenceDurationMS)
	mc.MaxSentenceSilenceMS = clonePtr(mc.MaxSentenceSilenceMS)
	return mc
}

func clonePtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}
