//! End-to-end tests of the proxy against a tiny fake Ollama.

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use ollama_ctx_picker::config::Config;
use ollama_ctx_picker::proxy::{AppState, router};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::Notify;

#[derive(Default)]
struct Fake {
    /// `model` of every `/v1/chat/completions` request received, in order.
    chat_models: Mutex<Vec<String>>,
    /// Paths of pass-through requests other than chat.
    other_paths: Mutex<Vec<String>>,
    /// Released by the test to let the streaming response send its second chunk.
    release: Notify,
}

async fn tags() -> Response {
    axum::Json(json!({ "models": [
        { "name": "fam100k:latest" },
        { "name": "fam130k:latest" },
        { "name": "fam:latest" },
        { "name": "other:latest" },
        { "name": "emb:latest" },
        { "name": "broken:latest" },
    ]}))
    .into_response()
}

async fn show(axum::Json(body): axum::Json<Value>) -> Response {
    let info = match body["model"].as_str().unwrap_or_default() {
        "fam:latest" => {
            json!({ "parameters": "stop \"<eos>\"\nnum_ctx                        200000", "capabilities": ["completion", "vision"] })
        }
        "fam100k:latest" | "fam130k:latest" => json!({ "capabilities": ["completion", "vision"] }),
        "other:latest" => {
            json!({ "parameters": "temperature 0.7", "capabilities": ["completion", "vision"] })
        }
        "emb:latest" => json!({ "parameters": "num_ctx 8192", "capabilities": ["embedding"] }),
        _ => return (StatusCode::INTERNAL_SERVER_ERROR, "cannot load model").into_response(),
    };
    axum::Json(info).into_response()
}

async fn chat(State(fake): State<Arc<Fake>>, axum::Json(body): axum::Json<Value>) -> Response {
    let model = body["model"].as_str().unwrap_or_default().to_owned();
    fake.chat_models.lock().unwrap().push(model.clone());
    let text = body["messages"].to_string();
    if text.contains("OVERFLOW") && model == "fam100k:latest" {
        let err = json!({ "error": { "message": "request (120000 tokens) exceeds the available context size (100000 tokens), try increasing it" } });
        return (StatusCode::BAD_REQUEST, axum::Json(err)).into_response();
    }
    if body["stream"] == json!(true) {
        let stream = futures_util::stream::unfold(0u8, move |step| {
            let fake = Arc::clone(&fake);
            async move {
                let chunk = match step {
                    0 => "data: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n",
                    1 => {
                        fake.release.notified().await;
                        "data: {\"choices\":[{\"delta\":{\"content\":\"two\"}}],\"usage\":{\"prompt_tokens\":12}}\n\ndata: [DONE]\n\n"
                    }
                    _ => return None,
                };
                Some((
                    Ok::<_, std::io::Error>(Bytes::from_static(chunk.as_bytes())),
                    step + 1,
                ))
            }
        });
        return (
            [("content-type", "text/event-stream")],
            Body::from_stream(stream),
        )
            .into_response();
    }
    axum::Json(json!({ "model": model, "choices": [], "usage": { "prompt_tokens": 7 } }))
        .into_response()
}

async fn version(State(fake): State<Arc<Fake>>, uri: axum::http::Uri) -> Response {
    fake.other_paths.lock().unwrap().push(uri.to_string());
    axum::Json(json!({ "version": "0.0.0-fake" })).into_response()
}

async fn spawn(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

fn config(upstream: String) -> Config {
    Config {
        listen: "127.0.0.1:0".to_owned(),
        upstream,
        headroom: 0.10,
        downgrade_ratio: 0.6,
        output_reserve: 16384,
        initial_chars_per_token: 3.0,
        models_cache: Duration::from_secs(60),
        image_tokens: 2048,
        default_ctx: 4096,
        debug: false,
        single_model: false,
        idle_timeout: Duration::from_secs(300),
    }
}

/// Starts the fake Ollama and the proxy; returns (fake state, proxy base URL).
async fn setup() -> (Arc<Fake>, String) {
    let fake = Arc::new(Fake::default());
    let ollama = Router::new()
        .route("/api/tags", get(tags))
        .route("/api/show", post(show))
        .route("/v1/chat/completions", post(chat))
        .route("/api/version", get(version))
        .with_state(Arc::clone(&fake));
    let upstream = spawn(ollama).await;
    let proxy = spawn(router(AppState::new(config(upstream)))).await;
    (fake, proxy)
}

fn chat_body(model: &str, content: &str) -> Value {
    json!({ "model": model, "max_tokens": 100, "messages": [{ "role": "user", "content": content }] })
}

#[tokio::test]
async fn models_lists_families_then_other_models() {
    let (_fake, proxy) = setup().await;
    let resp: Value = reqwest::get(format!("{proxy}/v1/models/"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let data = resp["data"].as_array().unwrap();
    let ids: Vec<&str> = data.iter().map(|e| e["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["fam", "other:latest", "emb:latest"]);

    assert_eq!(data[0]["context_length"], json!(180_000)); // 200000 (Modelfile) * 0.9
    assert_eq!(data[0]["owned_by"], json!("ollama-context-optimize"));
    assert_eq!(data[0]["input_modalities"], json!(["text", "image"]));
    assert_eq!(data[1]["context_length"], json!(4096)); // default_ctx
    assert_eq!(data[2]["context_length"], json!(8192));
    assert_eq!(data[2]["input_modalities"], json!(["text"]));
    assert_eq!(data[2]["output_modalities"], json!(["embedding"]));
    assert!(data[1].get("output_modalities").is_none());
}

#[tokio::test]
async fn family_request_goes_to_smallest_tier() {
    let (fake, proxy) = setup().await;
    let resp = reqwest::Client::new()
        .post(format!("{proxy}/v1/chat/completions"))
        .json(&chat_body("Fam", "hello"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["model"], json!("fam100k:latest"));
    assert_eq!(*fake.chat_models.lock().unwrap(), ["fam100k:latest"]);
}

#[tokio::test]
async fn context_overflow_is_retried_on_a_larger_tier() {
    let (fake, proxy) = setup().await;
    let resp = reqwest::Client::new()
        .post(format!("{proxy}/v1/chat/completions"))
        .json(&chat_body("fam", "OVERFLOW please"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["model"], json!("fam130k:latest"));
    assert_eq!(
        *fake.chat_models.lock().unwrap(),
        ["fam100k:latest", "fam130k:latest"]
    );
}

#[tokio::test]
async fn non_family_models_and_other_paths_pass_through() {
    let (fake, proxy) = setup().await;
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{proxy}/v1/chat/completions"))
        .json(&chat_body("other", "hi"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let resp = client
        .post(format!("{proxy}/v1/chat/completions"))
        .json(&chat_body("fam130k:latest", "hi"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        *fake.chat_models.lock().unwrap(),
        ["other", "fam130k:latest"]
    );

    let resp = client
        .get(format!("{proxy}/api/version?x=1"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.json::<Value>().await.unwrap()["version"],
        json!("0.0.0-fake")
    );
    assert_eq!(*fake.other_paths.lock().unwrap(), ["/api/version?x=1"]);
}

#[tokio::test]
async fn streaming_chunks_are_relayed_as_they_arrive() {
    let (fake, proxy) = setup().await;
    let mut body = chat_body("fam", "stream me");
    body["stream"] = json!(true);
    let mut resp = reqwest::Client::new()
        .post(format!("{proxy}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["content-type"], "text/event-stream");

    // The fake holds the second chunk until released, so the first must arrive on its own.
    let first = tokio::time::timeout(Duration::from_secs(5), resp.chunk())
        .await
        .expect("first chunk not buffered");
    let first = String::from_utf8(first.unwrap().unwrap().to_vec()).unwrap();
    assert!(first.contains("\"one\""), "{first}");
    assert!(!first.contains("\"two\""), "{first}");

    fake.release.notify_one();
    let mut rest = Vec::new();
    while let Some(chunk) = tokio::time::timeout(Duration::from_secs(5), resp.chunk())
        .await
        .unwrap()
        .unwrap()
    {
        rest.extend_from_slice(&chunk);
    }
    let rest = String::from_utf8(rest).unwrap();
    assert!(
        rest.contains("\"two\"") && rest.ends_with("data: [DONE]\n\n"),
        "{rest}"
    );
}
