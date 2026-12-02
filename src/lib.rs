//! Ollama context picker: OpenAI-compatible proxy in front of Ollama that routes each
//! chat request of a model family (`saluki` -> `saluki100k`, `saluki130k`, ...) to the
//! smallest variant whose context still fits, upgrading only when the request comes
//! within the configured headroom (default 10%) of the current variant's context size.

pub mod config;
pub mod estimate;
pub mod log;
pub mod ollama;
pub mod picker;
pub mod proxy;
