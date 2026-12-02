//! Configuration read from environment variables (names kept from the Python version).

use std::time::Duration;

/// Runtime configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// `SALUKI_AUTO_LISTEN`, default `127.0.0.1:11435`.
    pub listen: String,
    /// `SALUKI_AUTO_UPSTREAM`, default `http://127.0.0.1:11434` (no trailing slash).
    pub upstream: String,
    /// `SALUKI_AUTO_UPGRADE_HEADROOM`, default `0.10`: upgrade to a larger variant only when
    /// the estimated need exceeds `ctx * (1 - headroom)` of the current variant.
    /// Falls back to `1 - SALUKI_AUTO_FILL_RATIO` when only the legacy variable is set.
    pub headroom: f64,
    /// `SALUKI_AUTO_DOWNGRADE_RATIO`, default `0.6`.
    pub downgrade_ratio: f64,
    /// `SALUKI_AUTO_OUTPUT_RESERVE`, default `16384`.
    pub output_reserve: u64,
    /// `SALUKI_AUTO_CHARS_PER_TOKEN`, default `3.0`.
    pub initial_chars_per_token: f64,
    /// `SALUKI_AUTO_MODELS_CACHE_SECONDS`, default `60`.
    pub models_cache: Duration,
    /// `SALUKI_AUTO_IMAGE_TOKENS`, default `2048`.
    pub image_tokens: u64,
    /// `SALUKI_AUTO_DEFAULT_CTX`, default `4096`.
    pub default_ctx: u64,
    /// `SALUKI_AUTO_DEBUG=1`.
    pub debug: bool,
    /// `SALUKI_AUTO_SINGLE_MODEL=1`.
    pub single_model: bool,
    /// `SALUKI_AUTO_IDLE_TIMEOUT` seconds, default `300`.
    pub idle_timeout: Duration,
}

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

impl Config {
    /// Reads the configuration from the process environment.
    pub fn from_env() -> Self {
        let headroom = std::env::var("SALUKI_AUTO_UPGRADE_HEADROOM")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .or_else(|| {
                std::env::var("SALUKI_AUTO_FILL_RATIO")
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .map(|fill| 1.0 - fill)
            })
            .unwrap_or(0.10_f64)
            .clamp(0.0, 0.99);
        Self {
            listen: env_or("SALUKI_AUTO_LISTEN", "127.0.0.1:11435".to_owned()),
            upstream: env_or("SALUKI_AUTO_UPSTREAM", "http://127.0.0.1:11434".to_owned())
                .trim_end_matches('/')
                .to_owned(),
            headroom,
            downgrade_ratio: env_or("SALUKI_AUTO_DOWNGRADE_RATIO", 0.6),
            output_reserve: env_or("SALUKI_AUTO_OUTPUT_RESERVE", 16384),
            initial_chars_per_token: env_or("SALUKI_AUTO_CHARS_PER_TOKEN", 3.0),
            models_cache: Duration::from_secs(env_or("SALUKI_AUTO_MODELS_CACHE_SECONDS", 60)),
            image_tokens: env_or("SALUKI_AUTO_IMAGE_TOKENS", 2048),
            default_ctx: env_or("SALUKI_AUTO_DEFAULT_CTX", 4096),
            debug: std::env::var("SALUKI_AUTO_DEBUG").as_deref() == Ok("1"),
            single_model: std::env::var("SALUKI_AUTO_SINGLE_MODEL").as_deref() == Ok("1"),
            idle_timeout: Duration::from_secs_f64(env_or("SALUKI_AUTO_IDLE_TIMEOUT", 300.0)),
        }
    }

    /// Usable fraction of a variant's context: `1 - headroom`.
    pub fn fill_ratio(&self) -> f64 {
        1.0 - self.headroom
    }
}
