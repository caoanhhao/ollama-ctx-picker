# Porting notes: Python `ollama_context_optimize.py` -> Rust `ollama-ctx-picker`

## API mapping

| Python | Rust |
|---|---|
| `estimate_tokens` | `estimate::estimate_tokens` |
| `_strip_images` | `estimate::strip_images` |
| `session_key` | `estimate::session_key` |
| `learn_ratio` | `CharsPerToken::learn` |
| `pick_tier` | `picker::pick_tier` + `TierMemory` |
| `families` / `family_of` / `show` / `ollama_models` | `ollama` module |
| `Handler` (HTTP handler) | `proxy` module |
| `main` | `main.rs` |
| environment variable parsing | `config::Config::from_env` |

Environment variable names are unchanged, except that the old README listed wrong names (`MODELS_CACHE_SECONDS`, `IMAGE_TOKENS`, `OLLAMA_DEFAULT_CTX`); the real names carry the `SALUKI_AUTO_` prefix.

## Deliberate differences

1. **Headroom policy replaces `FILL_RATIO`, and tiers are sticky.** A session only upgrades to a larger variant when the need comes within 10% of the current variant's context (`SALUKI_AUTO_UPGRADE_HEADROOM`, default `0.10`). The legacy `SALUKI_AUTO_FILL_RATIO` maps to `1 - fill`.
2. **Single-model unload uses `/api/generate` with `keep_alive: 0`.** Python called `/api/delete`, which deleted the model from disk. The Rust version only unloads it from memory.
3. **Single-model idle timeout is real.** The Python idle check compared the context size against a time value (a bug). Rust compares elapsed time against `SALUKI_AUTO_IDLE_TIMEOUT`.
4. **Single-model and normal mode share one picker.** No separate code path; single-model mode is a restriction applied on top of the same `pick_tier` logic.
5. **Character counts use a Python-json-compatible length function**, so estimates match the Python version for non-ASCII and escaped content.
6. **Responses are streamed with chunked transfer encoding** instead of HTTP/1.0 with connection close.
7. **The session-key hash differs from Python.** Keys are never persisted, so this is harmless; sessions simply start fresh after upgrading.
8. **Models cache duration is configurable** via `SALUKI_AUTO_MODELS_CACHE_SECONDS` (default 60).

## Verification

- `cargo test`: 20 unit + 5 integration tests pass.
- `cargo clippy --all-targets -- -D warnings`: clean.
- Live (2026-12-02, Ollama 0.40.19): Python service disabled, `ollama-ctx-picker.service` enabled; `/v1/models` lists `saluki` (234000 = 260000 * 0.9) plus non-family models; `saluki` chat routed to `saluki30k`; SSE stream relayed to `[DONE]`; `/api/version` passed through.
