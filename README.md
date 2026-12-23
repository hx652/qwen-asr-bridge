# qwen-asr-bridge

Lightweight Go proxy/bridge connecting [`whisrs`](https://github.com/...) (`v0.3.0`) to Alibaba Qwen / DashScope ASR (`maas.qianwenaiapi.com`), supporting both streaming WebSocket and synchronous HTTP batch models.

## Features

- **Streaming (`[openai-compatible-realtime]`)**: routes by model name to `/api-ws/v1/realtime` (`qwen3-asr-flash-realtime`) or `/api-ws/v1/inference` (`qwen-audio-3.1-asr-flash-streaming`, `qwen-audio-3.1-asr-flash-message`, `fun-asr-realtime`, `paraformer-realtime-v2`).
- **Batch (`[asr-sidecar]`)**: routes by model name to Native multimodal generation (`qwen-audio-3.1-asr-flash`, `fun-asr-flash-2026-06-15`, `qwen-audio-3.0-asr-flash`) or Compat (`qwen3-asr-flash`).
- **Low-latency defaults**: streams audio while speaking, delivers one merged transcript on release (`final + lemonade`), optional single-slot standby prewarming (`follow` / `fixed` / `off`), and silent handling of empty audio / no-speech errors.
- **Extensible via TOML**: register future Qwen model snapshots and native hotword/VAD parameters without recompiling.

## Quick Start (Docker)

All Docker assets live under `docker/`.

```bash
cp docker/config.example.toml docker/config.toml
export DASHSCOPE_API_KEY="sk-..."
# Optional LAN Bearer auth:
# export BRIDGE_API_KEY="your-local-token"

docker compose -f docker/compose.yaml up -d --build
```

Verify readiness:

```bash
curl http://127.0.0.1:8080/healthz
```

## Recommended `whisrs` Configuration

### Streaming (default: `final + lemonade`)

```toml
[general]
backend = "openai-compatible-realtime"

[openai-compatible-realtime]
url = "ws://127.0.0.1:8080/v1/realtime/lemonade"
profile = "lemonade"
model = "qwen3-asr-flash-realtime"
# api_key = "your-local-token" # only if BRIDGE_API_KEY is set
```

To switch to another streaming model (e.g. `qwen-audio-3.1-asr-flash-streaming` or `fun-asr-realtime`), change `model` in `whisrs` directly—no bridge restart needed.

For sentence-by-sentence streaming output, use `profile = "llamacpp"` with `url = "ws://127.0.0.1:8080/v1/realtime/llamacpp"`.

### Synchronous Batch (`[asr-sidecar]`)

```toml
[general]
backend = "asr-sidecar"

[input]
paste = true

[asr-sidecar]
url = "http://127.0.0.1:8080/v1/transcriptions"
model = "qwen-audio-3.1-asr-flash"
# api_key = "your-local-token" # only if BRIDGE_API_KEY is set
```
