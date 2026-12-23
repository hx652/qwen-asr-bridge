// Package config loads, merges, validates, and exposes an immutable runtime
// configuration snapshot and explicit model catalog for qwen-asr-bridge.
package config

import (
	"errors"
	"time"

	"qwen-asr-bridge/internal/asr"
)

var (
	// ErrConfigNotFound indicates the explicitly requested config file does not exist.
	ErrConfigNotFound = errors.New("config: file not found")
	// ErrConfigInvalid indicates a syntax, schema, or validation error in configuration.
	ErrConfigInvalid = errors.New("config: invalid configuration")
)

// PrewarmMode selects how the upstream streaming prewarmer chooses its standby target.
type PrewarmMode string

const (
	// PrewarmFollow prewarms the configured initial model at startup and then
	// follows the most recently started streaming model.
	PrewarmFollow PrewarmMode = "follow"
	// PrewarmFixed always prewarms the single configured target model.
	PrewarmFixed PrewarmMode = "fixed"
	// PrewarmOff disables upstream connection prewarming.
	PrewarmOff PrewarmMode = "off"
)

// Config is an immutable runtime snapshot produced at startup.
// All fields are read-only after Load or Default returns and safe to share concurrently.
type Config struct {
	Server    ServerConfig
	Upstream  UpstreamConfig
	Streaming StreamingConfig
	Prewarm   PrewarmConfig
	Batch     BatchConfig
	Logging   LoggingConfig
	Models    map[string]ModelConfig
}

type ServerConfig struct {
	ListenAddr      string
	APIKey          string
	ShutdownTimeout time.Duration
}

type UpstreamConfig struct {
	BaseHTTP      string
	BaseWS        string
	APIKey        string
	APIKeyEnv     string
	DialTimeout   time.Duration
	InitTimeout   time.Duration
	FinishTimeout time.Duration
	BatchTimeout  time.Duration
}

type StreamingConfig struct {
	DefaultEmitMode   string // "final" or "sentence"
	AudioBufferChunks int    // bounded channel capacity in 50ms chunks
	MaxConcurrent     int    // maximum concurrent streaming dictations
}

type PrewarmConfig struct {
	Mode             PrewarmMode
	Model            string
	IdleTTL          time.Duration
	PingInterval     time.Duration
	DeepRealtimeInit bool
}

type BatchConfig struct {
	MaxAudioBytes int64
}

type LoggingConfig struct {
	Level string // "debug", "info", "warn", "error"
}

// ModelConfig describes one explicitly registered upstream model and its native parameters.
type ModelConfig struct {
	Protocol             asr.Protocol
	Entry                asr.EntryKind
	BuiltIn              bool
	Language             string
	LanguageHints        []string
	CorpusText           string
	Vocabulary           map[string]int
	VocabularyID         string
	EnableITN            *bool
	TurnDetection        asr.TurnDetectionMode
	VADThreshold         *float64
	VADSilenceDurationMS *int
	MaxSentenceSilenceMS *int
	Prompt               string
}

// Default returns a validated baseline Config populated with built-in Qwen ASR
// models and sensible defaults (without requiring a config file on disk).
func Default() *Config {
	panic("not implemented: config.Default")
}

// Load reads a TOML file at path (if path is empty, starts from defaults only),
// merges user overrides with the built-in model catalog, resolves environment
// variables (such as DASHSCOPE_API_KEY / QWEN_API_KEY), and validates all fields.
//
// Validation rules:
//   - Built-in models may have their parameters overridden, but their Protocol and Entry cannot be altered.
//   - Custom models must explicitly declare a valid Protocol; Entry is derived from Protocol.
//   - Returns ErrConfigNotFound if a non-empty path does not exist, or ErrConfigInvalid on validation failure.
func Load(path string) (*Config, error) {
	panic("not implemented: config.Load")
}

// ResolveModel looks up model in the catalog and verifies it matches expectedEntry.
// Returns asr.ErrUnknownModel if not registered, or asr.ErrEntryMismatch if Entry differs.
func (c *Config) ResolveModel(model string, expectedEntry asr.EntryKind) (ModelConfig, error) {
	panic("not implemented: Config.ResolveModel")
}

// BuildStreamParams resolves model as a streaming model and constructs an
// immutable asr.StreamParams snapshot from its configured native parameters.
func (c *Config) BuildStreamParams(model string) (asr.StreamParams, error) {
	panic("not implemented: Config.BuildStreamParams")
}
