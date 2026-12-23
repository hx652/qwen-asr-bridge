package config_test

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"qwen-asr-bridge/internal/asr"
	"qwen-asr-bridge/internal/config"
)

func writeTempTOML(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.toml")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write temp toml: %v", err)
	}
	return path
}

func clearKeyEnvs(t *testing.T) {
	t.Helper()
	t.Setenv("DASHSCOPE_API_KEY", "")
	t.Setenv("QWEN_API_KEY", "")
	t.Setenv("BRIDGE_API_KEY", "")
}

func findBuiltInModel(t *testing.T, cfg *config.Config, entry asr.EntryKind, proto asr.Protocol) string {
	t.Helper()
	keys := make([]string, 0, len(cfg.Models))
	for k := range cfg.Models {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		m := cfg.Models[k]
		if m.BuiltIn && m.Entry == entry && (proto == "" || m.Protocol == proto) {
			return k
		}
	}
	t.Fatalf("no built-in model found with entry=%q protocol=%q", entry, proto)
	return ""
}

func TestDefaultModelsAndDeepCopy(t *testing.T) {
	c1 := config.Default()
	c2 := config.Default()

	if len(c1.Models) != 9 {
		t.Fatalf("expected 9 built-in models, got %d", len(c1.Models))
	}

	var streamingCount, batchCount int
	for name, m := range c1.Models {
		if !m.BuiltIn {
			t.Errorf("model %q expected BuiltIn=true", name)
		}
		if m.Protocol == "" {
			t.Errorf("model %q has empty Protocol", name)
		}
		switch m.Entry {
		case asr.EntryStreaming:
			streamingCount++
		case asr.EntryBatch:
			batchCount++
		default:
			t.Errorf("model %q has unexpected Entry %q", name, m.Entry)
		}
	}
	if streamingCount != 5 || batchCount != 4 {
		t.Fatalf("expected 5 streaming and 4 batch models, got streaming=%d batch=%d", streamingCount, batchCount)
	}

	// Mutate c1 and verify c2 is unaffected.
	c1.Server.ListenAddr = "127.0.0.1:0"
	if c2.Server.ListenAddr == "127.0.0.1:0" {
		t.Fatalf("mutating Server.ListenAddr leaked into second Default() snapshot")
	}

	streamModel := findBuiltInModel(t, c1, asr.EntryStreaming, "")
	orig := c2.Models[streamModel]
	mutated := c1.Models[streamModel]
	mutated.Language = "mutated-lang"
	mutated.LanguageHints = append(mutated.LanguageHints, "zz")
	if mutated.Vocabulary == nil {
		mutated.Vocabulary = make(map[string]int)
	}
	mutated.Vocabulary["mutated"] = 99
	b := false
	mutated.EnableITN = &b
	c1.Models[streamModel] = mutated
	delete(c1.Models, findBuiltInModel(t, c1, asr.EntryBatch, ""))

	if len(c2.Models) != 9 {
		t.Fatalf("deleting from c1.Models affected c2.Models (len=%d)", len(c2.Models))
	}
	after := c2.Models[streamModel]
	if after.Language != orig.Language {
		t.Errorf("Language leaked: got %q want %q", after.Language, orig.Language)
	}
	if len(after.LanguageHints) != len(orig.LanguageHints) {
		t.Errorf("LanguageHints leaked: got %v want %v", after.LanguageHints, orig.LanguageHints)
	}
	if _, exists := after.Vocabulary["mutated"]; exists {
		t.Errorf("Vocabulary leaked into second snapshot")
	}
	if orig.EnableITN != nil && after.EnableITN != nil && *after.EnableITN != *orig.EnableITN {
		t.Errorf("EnableITN leaked: got %v want %v", *after.EnableITN, *orig.EnableITN)
	}
}

func TestLoadEmptyPathEnvFallback(t *testing.T) {
	t.Run("dashscope api key", func(t *testing.T) {
		clearKeyEnvs(t)
		t.Setenv("DASHSCOPE_API_KEY", "sk-dashscope-test")

		cfg, err := config.Load("")
		if err != nil {
			t.Fatalf("Load(\"\") failed: %v", err)
		}
		if cfg.Upstream.APIKey != "sk-dashscope-test" {
			t.Errorf("Upstream.APIKey = %q, want %q", cfg.Upstream.APIKey, "sk-dashscope-test")
		}
	})

	t.Run("qwen api key", func(t *testing.T) {
		clearKeyEnvs(t)
		t.Setenv("QWEN_API_KEY", "sk-qwen-test")

		cfg, err := config.Load("")
		if err != nil {
			t.Fatalf("Load(\"\") failed: %v", err)
		}
		if cfg.Upstream.APIKey != "sk-qwen-test" {
			t.Errorf("Upstream.APIKey = %q, want %q", cfg.Upstream.APIKey, "sk-qwen-test")
		}
	})

	t.Run("bridge api key", func(t *testing.T) {
		clearKeyEnvs(t)
		t.Setenv("BRIDGE_API_KEY", "bridge-secret")

		cfg, err := config.Load("")
		if err != nil {
			t.Fatalf("Load(\"\") failed: %v", err)
		}
		if cfg.Server.APIKey != "bridge-secret" {
			t.Errorf("Server.APIKey = %q, want %q", cfg.Server.APIKey, "bridge-secret")
		}
	})
}

func TestLoadNonexistentFile(t *testing.T) {
	clearKeyEnvs(t)
	missing := filepath.Join(t.TempDir(), "does-not-exist.toml")
	_, err := config.Load(missing)
	if !errors.Is(err, config.ErrConfigNotFound) {
		t.Fatalf("Load(missing) err = %v, want errors.Is ErrConfigNotFound", err)
	}
}

func TestLoadValidTOMLOverridesAndCustomModels(t *testing.T) {
	clearKeyEnvs(t)
	base := config.Default()
	streamModel := findBuiltInModel(t, base, asr.EntryStreaming, asr.ProtocolRealtime)

	tomlContent := fmt.Sprintf(`
[streaming]
default_emit_mode = "sentence"
audio_buffer_chunks = 64
max_concurrent = 4

[prewarm]
mode = "fixed"
model = %q
idle_ttl = "90s"
ping_interval = "20s"
deep_realtime_init = true

[models.%q]
language = "zh"
language_hints = ["zh", "en"]
corpus_text = "custom corpus"
enable_itn = true
turn_detection = "manual"
vad_threshold = 0.5
vad_silence_duration_ms = 800
vocabulary = { "Qwen" = 5, "Bridge" = 3 }

[models."custom-stream-rt"]
protocol = "realtime"
language = "en"

[models."custom-batch-native"]
protocol = "native"
prompt = "transcribe clearly"
`, streamModel, streamModel)

	cfg, err := config.Load(writeTempTOML(t, tomlContent))
	if err != nil {
		t.Fatalf("Load valid TOML failed: %v", err)
	}

	if cfg.Streaming.DefaultEmitMode != "sentence" {
		t.Errorf("DefaultEmitMode = %q, want %q", cfg.Streaming.DefaultEmitMode, "sentence")
	}
	if cfg.Streaming.AudioBufferChunks != 64 {
		t.Errorf("AudioBufferChunks = %d, want 64", cfg.Streaming.AudioBufferChunks)
	}
	if cfg.Prewarm.Mode != config.PrewarmFixed || cfg.Prewarm.Model != streamModel {
		t.Errorf("Prewarm = (%q, %q), want (%q, %q)", cfg.Prewarm.Mode, cfg.Prewarm.Model, config.PrewarmFixed, streamModel)
	}

	overridden, ok := cfg.Models[streamModel]
	if !ok {
		t.Fatalf("overridden model %q missing", streamModel)
	}
	if !overridden.BuiltIn {
		t.Errorf("overridden built-in model should keep BuiltIn=true")
	}
	if overridden.Language != "zh" {
		t.Errorf("Language = %q, want %q", overridden.Language, "zh")
	}
	if overridden.CorpusText != "custom corpus" {
		t.Errorf("CorpusText = %q, want %q", overridden.CorpusText, "custom corpus")
	}
	if overridden.EnableITN == nil || !*overridden.EnableITN {
		t.Errorf("EnableITN = %v, want true", overridden.EnableITN)
	}
	if overridden.TurnDetection != asr.TurnDetectionManual {
		t.Errorf("TurnDetection = %q, want %q", overridden.TurnDetection, asr.TurnDetectionManual)
	}
	if overridden.Vocabulary["Qwen"] != 5 || overridden.Vocabulary["Bridge"] != 3 {
		t.Errorf("Vocabulary = %v, want map[Qwen:5 Bridge:3]", overridden.Vocabulary)
	}

	cs, ok := cfg.Models["custom-stream-rt"]
	if !ok {
		t.Fatalf("custom-stream-rt missing")
	}
	if cs.BuiltIn {
		t.Errorf("custom-stream-rt should have BuiltIn=false")
	}
	if cs.Protocol != asr.ProtocolRealtime || cs.Entry != asr.EntryStreaming {
		t.Errorf("custom-stream-rt protocol/entry = (%q, %q), want (%q, %q)", cs.Protocol, cs.Entry, asr.ProtocolRealtime, asr.EntryStreaming)
	}

	cb, ok := cfg.Models["custom-batch-native"]
	if !ok {
		t.Fatalf("custom-batch-native missing")
	}
	if cb.BuiltIn {
		t.Errorf("custom-batch-native should have BuiltIn=false")
	}
	if cb.Protocol != asr.ProtocolNative || cb.Entry != asr.EntryBatch {
		t.Errorf("custom-batch-native protocol/entry = (%q, %q), want (%q, %q)", cb.Protocol, cb.Entry, asr.ProtocolNative, asr.EntryBatch)
	}
	if cb.Prompt != "transcribe clearly" {
		t.Errorf("custom-batch-native Prompt = %q, want %q", cb.Prompt, "transcribe clearly")
	}
}

func TestLoadValidationErrors(t *testing.T) {
	clearKeyEnvs(t)
	base := config.Default()
	streamRT := findBuiltInModel(t, base, asr.EntryStreaming, asr.ProtocolRealtime)
	batchModel := findBuiltInModel(t, base, asr.EntryBatch, "")

	cases := []struct {
		name string
		toml string
	}{
		{
			name: "unknown top-level field",
			toml: `unknown_field = true`,
		},
		{
			name: "unknown section field",
			toml: "[server]\nno_such_key = 123\n",
		},
		{
			name: "change built-in model protocol",
			toml: fmt.Sprintf("[models.%q]\nprotocol = %q\n", streamRT, asr.ProtocolNative),
		},
		{
			name: "custom model missing protocol",
			toml: "[models.\"my-custom\"]\nlanguage = \"en\"\n",
		},
		{
			name: "invalid protocol enum",
			toml: "[models.\"my-custom\"]\nprotocol = \"grpc\"\n",
		},
		{
			name: "invalid emit mode enum",
			toml: "[streaming]\ndefault_emit_mode = \"token\"\n",
		},
		{
			name: "invalid prewarm mode enum",
			toml: "[prewarm]\nmode = \"random\"\n",
		},
		{
			name: "invalid log level enum",
			toml: "[logging]\nlevel = \"verbose\"\n",
		},
		{
			name: "invalid duration syntax",
			toml: "[upstream]\ndial_timeout = \"not-a-duration\"\n",
		},
		{
			name: "negative duration",
			toml: "[upstream]\ninit_timeout = \"-5s\"\n",
		},
		{
			name: "batch model as prewarm.model when mode follow",
			toml: fmt.Sprintf("[prewarm]\nmode = \"follow\"\nmodel = %q\n", batchModel),
		},
		{
			name: "batch model as prewarm.model when mode fixed",
			toml: fmt.Sprintf("[prewarm]\nmode = \"fixed\"\nmodel = %q\n", batchModel),
		},
		{
			name: "unknown prewarm.model when mode fixed",
			toml: "[prewarm]\nmode = \"fixed\"\nmodel = \"no-such-model\"\n",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := config.Load(writeTempTOML(t, tc.toml))
			if !errors.Is(err, config.ErrConfigInvalid) {
				t.Fatalf("Load(%s) err = %v, want errors.Is ErrConfigInvalid", tc.name, err)
			}
		})
	}
}

func TestResolveModelAndBuildStreamParams(t *testing.T) {
	clearKeyEnvs(t)
	base := config.Default()
	streamModel := findBuiltInModel(t, base, asr.EntryStreaming, asr.ProtocolRealtime)
	batchModel := findBuiltInModel(t, base, asr.EntryBatch, "")

	tomlContent := fmt.Sprintf(`
[models.%q]
language_hints = ["zh", "en"]
vocabulary = { "alpha" = 2 }
enable_itn = true
vad_threshold = 0.4
vad_silence_duration_ms = 500
max_sentence_silence_ms = 900
`, streamModel)

	cfg, err := config.Load(writeTempTOML(t, tomlContent))
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}

	// Unknown model.
	if _, err := cfg.ResolveModel("does-not-exist", asr.EntryStreaming); !errors.Is(err, asr.ErrUnknownModel) {
		t.Errorf("ResolveModel unknown err = %v, want asr.ErrUnknownModel", err)
	}
	if _, err := cfg.BuildStreamParams("does-not-exist"); !errors.Is(err, asr.ErrUnknownModel) {
		t.Errorf("BuildStreamParams unknown err = %v, want asr.ErrUnknownModel", err)
	}

	// Entry mismatch.
	if _, err := cfg.ResolveModel(batchModel, asr.EntryStreaming); !errors.Is(err, asr.ErrEntryMismatch) {
		t.Errorf("ResolveModel batch-as-streaming err = %v, want asr.ErrEntryMismatch", err)
	}
	if _, err := cfg.ResolveModel(streamModel, asr.EntryBatch); !errors.Is(err, asr.ErrEntryMismatch) {
		t.Errorf("ResolveModel streaming-as-batch err = %v, want asr.ErrEntryMismatch", err)
	}
	if _, err := cfg.BuildStreamParams(batchModel); !errors.Is(err, asr.ErrEntryMismatch) {
		t.Errorf("BuildStreamParams batch err = %v, want asr.ErrEntryMismatch", err)
	}

	// Deep copy check on ResolveModel.
	m, err := cfg.ResolveModel(streamModel, asr.EntryStreaming)
	if err != nil {
		t.Fatalf("ResolveModel(%q) failed: %v", streamModel, err)
	}
	m.LanguageHints[0] = "MUTATED"
	m.Vocabulary["alpha"] = 999
	*m.EnableITN = false
	*m.VADThreshold = 0.99
	*m.VADSilenceDurationMS = 1
	*m.MaxSentenceSilenceMS = 1

	// BuildStreamParams must still see original unmutated values.
	p, err := cfg.BuildStreamParams(streamModel)
	if err != nil {
		t.Fatalf("BuildStreamParams(%q) failed: %v", streamModel, err)
	}
	if p.Model != streamModel {
		t.Errorf("p.Model = %q, want %q", p.Model, streamModel)
	}
	if p.Protocol != asr.ProtocolRealtime {
		t.Errorf("p.Protocol = %q, want %q", p.Protocol, asr.ProtocolRealtime)
	}
	if len(p.LanguageHints) != 2 || p.LanguageHints[0] != "zh" {
		t.Errorf("p.LanguageHints = %v, want [zh en]", p.LanguageHints)
	}
	if p.Vocabulary["alpha"] != 2 {
		t.Errorf("p.Vocabulary[alpha] = %d, want 2", p.Vocabulary["alpha"])
	}
	if p.EnableITN == nil || !*p.EnableITN {
		t.Errorf("p.EnableITN = %v, want true", p.EnableITN)
	}
	if p.VADThreshold == nil || *p.VADThreshold != 0.4 {
		t.Errorf("p.VADThreshold = %v, want 0.4", p.VADThreshold)
	}
	if p.VADSilenceDurationMS == nil || *p.VADSilenceDurationMS != 500 {
		t.Errorf("p.VADSilenceDurationMS = %v, want 500", p.VADSilenceDurationMS)
	}
	if p.MaxSentenceSilenceMS == nil || *p.MaxSentenceSilenceMS != 900 {
		t.Errorf("p.MaxSentenceSilenceMS = %v, want 900", p.MaxSentenceSilenceMS)
	}

	// Mutating BuildStreamParams result must not affect subsequent calls.
	p.LanguageHints[1] = "XX"
	p.Vocabulary["beta"] = 7
	*p.EnableITN = false
	*p.VADThreshold = 0.01
	*p.VADSilenceDurationMS = 2
	*p.MaxSentenceSilenceMS = 2

	p2, err := cfg.BuildStreamParams(streamModel)
	if err != nil {
		t.Fatalf("second BuildStreamParams(%q) failed: %v", streamModel, err)
	}
	if p2.LanguageHints[1] != "en" {
		t.Errorf("p2.LanguageHints leaked: %v", p2.LanguageHints)
	}
	if _, exists := p2.Vocabulary["beta"]; exists {
		t.Errorf("p2.Vocabulary leaked: %v", p2.Vocabulary)
	}
	if p2.EnableITN == nil || !*p2.EnableITN {
		t.Errorf("p2.EnableITN leaked: %v", p2.EnableITN)
	}
	if p2.VADThreshold == nil || *p2.VADThreshold != 0.4 {
		t.Errorf("p2.VADThreshold leaked: %v", p2.VADThreshold)
	}
	if p2.VADSilenceDurationMS == nil || *p2.VADSilenceDurationMS != 500 {
		t.Errorf("p2.VADSilenceDurationMS leaked: %v", p2.VADSilenceDurationMS)
	}
	if p2.MaxSentenceSilenceMS == nil || *p2.MaxSentenceSilenceMS != 900 {
		t.Errorf("p2.MaxSentenceSilenceMS leaked: %v", p2.MaxSentenceSilenceMS)
	}
}
