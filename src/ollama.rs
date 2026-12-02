//! Upstream Ollama client: model list cache, `/api/show` cache, family grouping, unload.
//! Owned by the "proxy" sub-session.

use crate::picker::Tier;
use regex::Regex;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

/// Timeout for Ollama management API calls (`/api/tags`, `/api/show`, `/api/generate` unload).
const API_TIMEOUT: Duration = Duration::from_secs(30);

/// `<base>NNNk` / `<base>-NNNk` / `<base>_NNNk` (after stripping `:latest`).
static SUFFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(.+?)[-_]?(\d+)k$").expect("valid suffix regex"));

/// Families keyed by base name; each tier list is sorted by context ascending and non-empty.
pub type Families = BTreeMap<String, Vec<Tier>>;

/// Error talking to Ollama (connection failure or non-2xx from `/api/tags` / unload).
#[derive(Debug, Clone)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<reqwest::Error> for Error {
    fn from(e: reqwest::Error) -> Self {
        Self(e.to_string())
    }
}

/// What `/api/show` tells us about a model.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShowInfo {
    /// `num_ctx` from the Modelfile `parameters`, or `0` when not set.
    pub num_ctx: u64,
    /// Ollama capabilities, e.g. `completion`, `vision`, `embedding`.
    pub capabilities: Vec<String>,
}

impl ShowInfo {
    /// Whether `cap` is among the capabilities.
    pub fn has(&self, cap: &str) -> bool {
        self.capabilities.iter().any(|c| c == cap)
    }
}

#[derive(Debug, Default)]
struct Cache {
    models: Option<(Instant, Arc<Vec<String>>)>,
    show: HashMap<String, Option<ShowInfo>>,
}

/// Async client for the upstream Ollama management API.
#[derive(Debug)]
pub struct Ollama {
    http: reqwest::Client,
    upstream: String,
    models_ttl: Duration,
    cache: Mutex<Cache>,
}

/// `name` without a trailing `:latest`.
pub fn stem(name: &str) -> &str {
    name.strip_suffix(":latest").unwrap_or(name)
}

/// Context size encoded in a `NNNk` suffix (`saluki130k` -> `Some(("saluki", 130000))`).
pub fn suffix_ctx(name: &str) -> Option<(&str, u64)> {
    let caps = SUFFIX_RE.captures(stem(name))?;
    let base = caps.get(1)?.as_str();
    let k: u64 = caps.get(2)?.as_str().parse().ok()?;
    Some((base, k.checked_mul(1000)?))
}

/// Parses `num_ctx N` from the `/api/show` `parameters` text; `0` when absent.
fn parse_num_ctx(parameters: &str) -> u64 {
    parameters
        .lines()
        .find_map(|line| {
            let mut it = line.split_whitespace();
            (it.next() == Some("num_ctx")).then(|| it.next()).flatten()
        })
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

impl Ollama {
    /// Client for `upstream` (no trailing slash), re-reading the model list after `models_ttl`.
    pub fn new(http: reqwest::Client, upstream: impl Into<String>, models_ttl: Duration) -> Self {
        Self {
            http,
            upstream: upstream.into(),
            models_ttl,
            cache: Mutex::new(Cache::default()),
        }
    }

    fn cache(&self) -> std::sync::MutexGuard<'_, Cache> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    async fn post_json(&self, path: &str, body: &Value) -> Result<reqwest::Response, Error> {
        Ok(self
            .http
            .post(format!("{}{path}", self.upstream))
            .timeout(API_TIMEOUT)
            .json(body)
            .send()
            .await?)
    }

    /// Model names from `/api/tags`, cached for `models_ttl`. A refresh clears the show cache
    /// (a model may have been re-created with a different `num_ctx`).
    pub async fn models(&self) -> Result<Arc<Vec<String>>, Error> {
        if let Some((at, names)) = &self.cache().models
            && at.elapsed() <= self.models_ttl
        {
            return Ok(Arc::clone(names));
        }
        let resp = self
            .http
            .get(format!("{}/api/tags", self.upstream))
            .timeout(API_TIMEOUT)
            .send()
            .await?
            .error_for_status()?;
        let tags: Value = resp.json().await?;
        let names: Vec<String> = tags
            .get("models")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|m| m.get("name")?.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let names = Arc::new(names);
        let mut cache = self.cache();
        cache.models = Some((Instant::now(), Arc::clone(&names)));
        cache.show.clear();
        Ok(names)
    }

    /// `/api/show` info for `name`, cached. `None` when Ollama answers non-2xx (broken model);
    /// connection errors propagate and are not cached.
    pub async fn show(&self, name: &str) -> Result<Option<ShowInfo>, Error> {
        if let Some(info) = self.cache().show.get(name) {
            return Ok(info.clone());
        }
        let resp = self
            .post_json("/api/show", &json!({ "model": name }))
            .await?;
        let info = if resp.status().is_success() {
            let v: Value = resp.json().await?;
            let num_ctx = v
                .get("parameters")
                .and_then(Value::as_str)
                .map_or(0, parse_num_ctx);
            let capabilities = v
                .get("capabilities")
                .and_then(Value::as_array)
                .map(|caps| {
                    caps.iter()
                        .filter_map(|c| c.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            Some(ShowInfo {
                num_ctx,
                capabilities,
            })
        } else {
            None
        };
        self.cache().show.insert(name.to_owned(), info.clone());
        Ok(info)
    }

    /// Families of models with an `NNNk` suffix, plus the bare base model when its Modelfile
    /// sets a nonzero `num_ctx`. Tiers are sorted by context ascending.
    pub async fn families(&self) -> Result<Families, Error> {
        let names = self.models().await?;
        let mut fams = Families::new();
        for name in names.iter() {
            if let Some((base, ctx)) = suffix_ctx(name) {
                fams.entry(base.to_owned()).or_default().push(Tier {
                    name: name.clone(),
                    ctx,
                });
            }
        }
        for name in names.iter() {
            let s = stem(name);
            let Some(base) = fams.keys().find(|b| b.eq_ignore_ascii_case(s)).cloned() else {
                continue;
            };
            let ctx = self.show(name).await?.map_or(0, |i| i.num_ctx);
            if ctx > 0
                && let Some(tiers) = fams.get_mut(&base)
            {
                tiers.push(Tier {
                    name: name.clone(),
                    ctx,
                });
            }
        }
        for tiers in fams.values_mut() {
            tiers.sort_by_key(|t| t.ctx);
        }
        Ok(fams)
    }

    /// Base name and tiers when `model` (e.g. `saluki`, `Saluki:latest`) names a family.
    pub async fn family_of(&self, model: &str) -> Result<Option<(String, Vec<Tier>)>, Error> {
        let s = stem(model);
        Ok(self
            .families()
            .await?
            .into_iter()
            .find(|(b, _)| b.eq_ignore_ascii_case(s)))
    }

    /// Unloads `name` from memory (`keep_alive: 0`). Never deletes the model from disk.
    pub async fn unload(&self, name: &str) -> Result<(), Error> {
        self.post_json("/api/generate", &json!({ "model": name, "keep_alive": 0 }))
            .await?
            .error_for_status()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_parsing() {
        assert_eq!(suffix_ctx("saluki130k"), Some(("saluki", 130_000)));
        assert_eq!(suffix_ctx("saluki-100K:latest"), Some(("saluki", 100_000)));
        assert_eq!(suffix_ctx("qwen_32k"), Some(("qwen", 32_000)));
        assert_eq!(suffix_ctx("saluki"), None);
        assert_eq!(suffix_ctx("saluki130k:q4"), None);
    }

    #[test]
    fn num_ctx_parsing() {
        assert_eq!(
            parse_num_ctx("stop \"<eos>\"\nnum_ctx                        200000\n"),
            200_000
        );
        assert_eq!(parse_num_ctx("temperature 0.7"), 0);
        assert_eq!(parse_num_ctx(""), 0);
    }
}
