//! Binary entry point. Owned by the "proxy" sub-session.

use ollama_ctx_picker::config::Config;
use ollama_ctx_picker::log;
use ollama_ctx_picker::ollama::stem;
use ollama_ctx_picker::proxy::{AppState, router};

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let cfg = Config::from_env();
    let state = AppState::new(cfg.clone());
    let found = match state.ollama().families().await {
        Ok(fams) => fams
            .iter()
            .map(|(base, tiers)| {
                let tiers: Vec<String> = tiers
                    .iter()
                    .map(|t| format!("{}({})", stem(&t.name), t.ctx))
                    .collect();
                format!("{base} = {}", tiers.join(" < "))
            })
            .collect::<Vec<_>>()
            .join("; "),
        Err(e) => format!("(cannot read Ollama yet: {e})"),
    };
    log!(
        "ollama-ctx-picker {} -> {}; {found}",
        cfg.listen,
        cfg.upstream
    );
    let listener = tokio::net::TcpListener::bind(&cfg.listen).await?;
    axum::serve(listener, router(state)).await
}
