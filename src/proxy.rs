//! HTTP proxy server (axum): `/v1/models`, family routing for `/v1/chat/completions`,
//! overflow retry, streaming relay with usage-based calibration, generic pass-through.
//! Owned by the "proxy" sub-session.

use crate::config::Config;
use crate::estimate::{CharsPerToken, estimate_tokens, session_key};
use crate::log;
use crate::ollama::{self, Ollama, ShowInfo, suffix_ctx};
use crate::picker::{Policy, Tier, TierMemory, pick_tier};
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use regex::bytes::Regex;
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

/// Upstream read timeout for proxied requests (long generations).
const UPSTREAM_TIMEOUT: Duration = Duration::from_secs(7200);
/// Bytes of the response tail kept to find `usage.prompt_tokens`.
const TAIL_BYTES: usize = 8192;

const HOP_BY_HOP: [&str; 10] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
];

static OVERFLOW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"request \((\d+) tokens\) exceeds the available context size").expect("valid regex")
});
static PROMPT_TOKENS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""prompt_tokens"\s*:\s*(\d+)"#).expect("valid regex"));

/// Shared proxy state.
#[derive(Debug)]
pub struct AppState {
    cfg: Config,
    ollama: Ollama,
    http: reqwest::Client,
    cpt: CharsPerToken,
    memory: Mutex<TierMemory>,
}

impl AppState {
    /// Builds the state (HTTP clients, caches) for `cfg`.
    pub fn new(cfg: Config) -> Arc<Self> {
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .read_timeout(UPSTREAM_TIMEOUT)
            .build()
            .expect("HTTP client builds with static settings");
        Arc::new(Self {
            ollama: Ollama::new(http.clone(), cfg.upstream.clone(), cfg.models_cache),
            cpt: CharsPerToken::new(cfg.initial_chars_per_token),
            memory: Mutex::new(TierMemory::new()),
            http,
            cfg,
        })
    }

    /// The upstream Ollama client.
    pub fn ollama(&self) -> &Ollama {
        &self.ollama
    }

    /// The configuration in use.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn memory(&self) -> std::sync::MutexGuard<'_, TierMemory> {
        self.memory.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Router with a single fallback handler for every method and path.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .fallback(handle)
        .layer(DefaultBodyLimit::disable())
        .with_state(state)
}

fn upstream_error(e: impl std::fmt::Display) -> Response {
    (StatusCode::BAD_GATEWAY, format!("upstream error: {e}")).into_response()
}

fn json_response(status: StatusCode, value: &Value) -> Response {
    (
        status,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        )],
        value.to_string(),
    )
        .into_response()
}

fn is_hop_by_hop(name: &str) -> bool {
    HOP_BY_HOP.iter().any(|h| name.eq_ignore_ascii_case(h))
}

fn filter_headers(headers: &HeaderMap) -> HeaderMap {
    headers
        .iter()
        .filter(|(k, _)| !is_hop_by_hop(k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

async fn handle(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path();
    let path_query = parts
        .uri
        .path_and_query()
        .map_or(path, |pq| pq.as_str())
        .to_owned();

    if parts.method == Method::GET && path.trim_end_matches('/') == "/v1/models" {
        return models(&st).await.unwrap_or_else(upstream_error);
    }

    let raw = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("cannot read request body: {e}"),
            )
                .into_response();
        }
    };

    if parts.method == Method::POST
        && path.starts_with("/v1/chat/completions")
        && let Ok(Value::Object(body)) = serde_json::from_slice::<Value>(&raw)
        && let Some(model) = body.get("model").and_then(Value::as_str)
    {
        match st.ollama.family_of(model).await {
            Err(e) => return upstream_error(e),
            Ok(Some((base, tiers))) if !tiers.is_empty() => {
                return route_family(&st, &parts.headers, &path_query, base, tiers, body).await;
            }
            Ok(_) => {}
        }
    }

    match send_upstream(&st, parts.method, &path_query, &parts.headers, raw).await {
        Ok(resp) => relay(&st, resp, 0),
        Err(e) => upstream_error(e),
    }
}

async fn send_upstream(
    st: &AppState,
    method: Method,
    path_query: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<reqwest::Response, reqwest::Error> {
    let mut req = st
        .http
        .request(method, format!("{}{path_query}", st.cfg.upstream))
        .headers(filter_headers(headers));
    if !body.is_empty() {
        req = req.body(body);
    }
    req.send().await
}

/// One `/v1/models` entry with the metadata agents read (`context_length`, modalities).
fn model_entry(id: &str, info: Option<&ShowInfo>, ctx: u64) -> Value {
    let info = info.cloned().unwrap_or_default();
    let input = if info.has("vision") {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let mut entry = json!({
        "id": id,
        "object": "model",
        "created": 0,
        "owned_by": "ollama-context-optimize",
        "context_length": ctx,
        "input_modalities": input,
    });
    if info.has("embedding") && !info.has("completion") {
        entry["output_modalities"] = json!(["embedding"]);
    }
    entry
}

fn scaled(ctx: u64, ratio: f64) -> u64 {
    (ctx as f64 * ratio) as u64
}

/// One entry per family (context = usable part of the largest tier, or of the remembered
/// active tier in single-model mode), then every other readable model.
async fn models(st: &AppState) -> Result<Response, ollama::Error> {
    let fams = st.ollama.families().await?;
    let fill = st.cfg.fill_ratio();
    let grouped: HashSet<&str> = fams.values().flatten().map(|t| t.name.as_str()).collect();
    let mut entries = Vec::new();
    for (base, tiers) in &fams {
        let active = if st.cfg.single_model {
            let name = st.memory().get(base).map(str::to_owned);
            name.and_then(|n| tiers.iter().find(|t| t.name == n))
        } else {
            None
        };
        let Some(tier) = active.or_else(|| tiers.last()) else {
            continue;
        };
        let info = st.ollama.show(&tier.name).await?;
        entries.push(model_entry(base, info.as_ref(), scaled(tier.ctx, fill)));
    }
    for name in st.ollama.models().await?.iter() {
        if grouped.contains(name.as_str()) {
            continue;
        }
        let Some(info) = st.ollama.show(name).await? else {
            continue;
        };
        let ctx = match suffix_ctx(name) {
            Some((_, c)) => c,
            None if info.num_ctx > 0 => info.num_ctx,
            None => st.cfg.default_ctx,
        };
        entries.push(model_entry(name, Some(&info), ctx));
    }
    Ok(json_response(
        StatusCode::OK,
        &json!({ "object": "list", "data": entries }),
    ))
}

/// Maps `reasoning_effort` to values the chat template accepts.
fn map_reasoning_effort(body: &mut Map<String, Value>) {
    match body.get("reasoning_effort").and_then(Value::as_str) {
        Some("high" | "xhigh" | "max") => {
            body.remove("reasoning_effort");
        }
        Some("minimal" | "none") => {
            body.insert("reasoning_effort".to_owned(), json!("low"));
        }
        _ => {}
    }
}

/// Remembers `name` for `key`; in single-model mode unloads the previously active model.
fn remember(st: &Arc<AppState>, key: &str, name: &str, now: Instant) {
    let prev = st.memory().set(key, name, now);
    if st.cfg.single_model
        && let Some(prev) = prev
        && prev != name
    {
        let st = Arc::clone(st);
        tokio::spawn(async move {
            match st.ollama.unload(&prev).await {
                Ok(()) => log!("unloaded {prev}"),
                Err(e) => log!("failed to unload model {prev}: {e}"),
            }
        });
    }
}

async fn route_family(
    st: &Arc<AppState>,
    headers: &HeaderMap,
    path_query: &str,
    base: String,
    tiers: Vec<Tier>,
    mut body: Map<String, Value>,
) -> Response {
    let est = estimate_tokens(
        &Value::Object(body.clone()),
        st.cpt.get(),
        st.cfg.image_tokens,
        st.cfg.output_reserve,
    );
    let need = est.need();
    if st.cfg.debug {
        let fields: Map<String, Value> = body
            .iter()
            .filter(|(k, _)| *k != "messages" && *k != "tools")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        log!("request fields: {}", Value::Object(fields));
    }
    map_reasoning_effort(&mut body);

    let (key, policy, idle) = if st.cfg.single_model {
        (
            base.clone(),
            Policy {
                headroom: st.cfg.headroom,
                downgrade_ratio: None,
            },
            Some(st.cfg.idle_timeout),
        )
    } else {
        let key = session_key(&base, &Value::Object(body.clone()));
        (
            key,
            Policy {
                headroom: st.cfg.headroom,
                downgrade_ratio: Some(st.cfg.downgrade_ratio),
            },
            None,
        )
    };

    let now = Instant::now();
    let current = st.memory().current(&key, &tiers, now, idle);
    let pick = pick_tier(&tiers, current, need, policy);
    let mut idx = pick.idx.min(tiers.len() - 1);
    remember(st, &key, &tiers[idx].name, now);
    log!(
        "{base}: ~{} prompt + {} output tokens -> {}{}",
        est.prompt,
        est.output,
        tiers[idx].name,
        if pick.overflow {
            " (exceeds the largest variant)"
        } else {
            ""
        }
    );

    // When Ollama reports a context overflow, resend to a variant that is large enough.
    loop {
        body.insert("model".to_owned(), json!(tiers[idx].name));
        let payload = Bytes::from(Value::Object(body.clone()).to_string());
        let resp = match send_upstream(st, Method::POST, path_query, headers, payload).await {
            Ok(r) => r,
            Err(e) => return upstream_error(e),
        };
        if resp.status() != reqwest::StatusCode::BAD_REQUEST {
            return relay(st, resp, est.chars);
        }
        let status = resp.status();
        let resp_headers = filter_headers(resp.headers());
        let err = match resp.bytes().await {
            Ok(b) => b,
            Err(e) => return upstream_error(e),
        };
        let tokens = OVERFLOW_RE.captures(&err).and_then(|c| {
            std::str::from_utf8(c.get(1)?.as_bytes())
                .ok()?
                .parse::<u64>()
                .ok()
        });
        let bigger = tokens.and_then(|tokens| {
            st.cpt.learn(est.chars, tokens, true);
            (idx + 1..tiers.len()).find(|&i| tokens + est.output <= tiers[i].ctx)
        });
        let Some(bigger) = bigger else {
            if let Some(tokens) = tokens {
                log!(
                    "{base}: {tokens} prompt tokens exceed even the largest variant; returning the error to the agent"
                );
            }
            let mut out = Response::new(Body::from(err));
            *out.status_mut() = status;
            *out.headers_mut() = resp_headers;
            return out;
        };
        log!(
            "{base}: actual {} prompt tokens (underestimated) -> resending to {}",
            tokens.unwrap_or_default(),
            tiers[bigger].name
        );
        idx = bigger;
        remember(st, &key, &tiers[idx].name, Instant::now());
    }
}

/// Relays status, headers and body chunk by chunk. With `chars > 0`, the last
/// `"prompt_tokens"` in the response tail calibrates the chars-per-token ratio.
/// Dropping the returned body (client disconnect) drops the upstream response.
fn relay(st: &Arc<AppState>, resp: reqwest::Response, chars: u64) -> Response {
    let status = resp.status();
    let headers = filter_headers(resp.headers());
    let body = if chars > 0 {
        Body::from_stream(calibrating(
            Arc::clone(st),
            Box::pin(resp.bytes_stream()),
            chars,
        ))
    } else {
        Body::from_stream(resp.bytes_stream())
    };
    let mut out = Response::new(body);
    *out.status_mut() = status;
    *out.headers_mut() = headers;
    out
}

struct Tail<S> {
    inner: S,
    tail: Vec<u8>,
    st: Arc<AppState>,
    chars: u64,
}

fn calibrating<S>(
    st: Arc<AppState>,
    inner: S,
    chars: u64,
) -> impl Stream<Item = Result<Bytes, reqwest::Error>>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    futures_util::stream::unfold(
        Some(Tail {
            inner,
            tail: Vec::new(),
            st,
            chars,
        }),
        |state| async move {
            let mut s = state?;
            match s.inner.next().await {
                Some(Ok(chunk)) => {
                    s.tail.extend_from_slice(&chunk);
                    if s.tail.len() > TAIL_BYTES {
                        s.tail.drain(..s.tail.len() - TAIL_BYTES);
                    }
                    Some((Ok(chunk), Some(s)))
                }
                Some(Err(e)) => Some((Err(e), None)),
                None => {
                    let found = PROMPT_TOKENS_RE
                        .captures_iter(&s.tail)
                        .last()
                        .and_then(|c| {
                            std::str::from_utf8(c.get(1)?.as_bytes())
                                .ok()?
                                .parse::<u64>()
                                .ok()
                        });
                    if let Some(n) = found {
                        s.st.cpt.learn(s.chars, n, false);
                    }
                    None
                }
            }
        },
    )
}
