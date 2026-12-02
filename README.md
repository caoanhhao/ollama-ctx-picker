# ollama-ctx-picker

A lightweight proxy in front of Ollama that selects a model variant for each request based on its estimated context size (`num_ctx`).

Models whose names end in `NNNk` are grouped into *families* under their base name. For example `saluki100k`, `saluki130k`, `saluki150k` and plain `saluki` form one family, each variant using a different `num_ctx` from its Modelfile. The agent always calls the base name (`saluki`); the proxy estimates the token usage and picks the smallest variant that fits. Smaller variants keep more GPU layers, so inference is faster. Models that do not belong to a family pass through unchanged.

If the estimate was too low, Ollama replies 400 with the real token count; the proxy retries on a larger variant and adjusts its chars-per-token ratio.

## Tier policy

Tiers (the variants of a family, ordered by context size) are **sticky per session**, to avoid reloading models repeatedly:

- **Upgrade** to a larger variant only when the estimated need (`prompt + output`) exceeds `ctx * (1 - headroom)` of the current variant. With the default `SALUKI_AUTO_UPGRADE_HEADROOM=0.10`, a request switches up only when it comes within 10% of the current model's context size.
- **Downgrade** only when the need drops below `SALUKI_AUTO_DOWNGRADE_RATIO` (default `0.6`) of the current variant's context.
- **Single-model mode** (`SALUKI_AUTO_SINGLE_MODEL=1`) runs only one variant per family at a time. The active variant stays sticky until it cannot fit the request or until the idle timeout (`SALUKI_AUTO_IDLE_TIMEOUT`) passes, after which it is unloaded (`/api/generate` with `keep_alive: 0`) and the next request re-selects.

Legacy: `SALUKI_AUTO_FILL_RATIO` is still honoured when `SALUKI_AUTO_UPGRADE_HEADROOM` is not set (headroom = `1 - fill ratio`).

`reasoning_effort`: `high`/`xhigh`/`max` are dropped by default (template uses `xhigh`). `minimal`/`none` map to `low`.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `SALUKI_AUTO_LISTEN` | `127.0.0.1:11435` | Proxy listen address |
| `SALUKI_AUTO_UPSTREAM` | `http://127.0.0.1:11434` | Upstream Ollama API (trailing slash stripped) |
| `SALUKI_AUTO_UPGRADE_HEADROOM` | `0.10` | Upgrade only when need > `ctx * (1 - headroom)`; clamped to 0.0–0.99. Falls back to `1 - SALUKI_AUTO_FILL_RATIO` if only the legacy variable is set |
| `SALUKI_AUTO_FILL_RATIO` | – | Legacy; maps to headroom `1 - fill` when `SALUKI_AUTO_UPGRADE_HEADROOM` is unset |
| `SALUKI_AUTO_DOWNGRADE_RATIO` | `0.6` | Downgrade when need falls below this fraction of the current context |
| `SALUKI_AUTO_OUTPUT_RESERVE` | `16384` | Output tokens reserved when `max_tokens` is omitted |
| `SALUKI_AUTO_CHARS_PER_TOKEN` | `3.0` | Initial chars per token; adapts from actual usage |
| `SALUKI_AUTO_MODELS_CACHE_SECONDS` | `60` | Seconds before the model list is refreshed |
| `SALUKI_AUTO_IMAGE_TOKENS` | `2048` | Tokens counted per image (base64 is not counted as text) |
| `SALUKI_AUTO_DEFAULT_CTX` | `4096` | Default `num_ctx` when the Modelfile is silent |
| `SALUKI_AUTO_SINGLE_MODEL` | `0` | `1` to keep a single active variant per family |
| `SALUKI_AUTO_IDLE_TIMEOUT` | `300` | Seconds of inactivity before the active model is unloaded and re-selected |
| `SALUKI_AUTO_DEBUG` | `0` | `1` for debug logging |

## Build and install

```bash
cargo install --path .
```

This installs the binary to `~/.cargo/bin/ollama-ctx-picker`.

## Usage

### Start / enable (systemd user unit)
```bash
mkdir -p ~/.config/systemd/user
cp ollama-ctx-picker.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ollama-ctx-picker
```

### Restart after editing
```bash
systemctl --user restart ollama-ctx-picker
```

### Status and logs
```bash
systemctl --user status ollama-ctx-picker
journalctl --user -u ollama-ctx-picker -f
```

### Disable
```bash
systemctl --user disable --now ollama-ctx-picker
```

### Run in the foreground
```bash
SALUKI_AUTO_DEBUG=1 ollama-ctx-picker
```

### OpenCode plugin
Copy `opencode-plugin.js` to `~/.config/opencode/plugins/ollama-ctx-picker-discovery.js` (keep the original copy elsewhere).

### Base URL
`http://127.0.0.1:11435/v1`

## Integration

- **omp** provider `@opencode/ai/providers/openai-compatible` (`discovery: openai-models-list`) reads `/v1/models`.
- **opencode** plugin loads the model list every 60 s and reloads the provider when needed.
- `GET /v1/models` returns each family's base name plus all other models; includes `context_length`, `input_modalities`, `output_modalities: ["embedding"]`.

## How it works

1. Discover models via upstream `/api/tags` (cached, see `SALUKI_AUTO_MODELS_CACHE_SECONDS`).
2. For each request, estimate token usage (`estimate::estimate_tokens`).
3. Pick a tier with `picker::pick_tier`, where `need = prompt + output`, using the session's remembered tier.
4. If overflow is detected (400), retry on the next larger variant until success or give up.
5. Update the session tier memory and relay the response (streamed).

Configuration is via environment variables only. See [PORTING.md](PORTING.md) for how this maps to the original Python implementation.

## Project

- Remote GitHub: <https://github.com/caoanhhao/ollama-ctx-picker>
