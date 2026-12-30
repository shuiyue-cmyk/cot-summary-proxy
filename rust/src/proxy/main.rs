mod cache;
mod chunk;
mod config;
mod forward;
mod stream;
mod summary;

use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, Query, State},
    http::{Method, StatusCode},
    response::{IntoResponse, Response},
    routing::{any, get},
};
use chrono::Utc;
use config::{Config, resolve};
use cot_proxy_native::*;
use serde_json::{Value as V, json};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

fn now() -> f64 {
    Utc::now().timestamp_millis() as f64 / 1000.0
}
fn ms(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 10000.).round() / 10.
}
fn seconds(t: f64) -> Duration {
    Duration::from_secs_f64(t.clamp(0.001, 86400.))
}
#[derive(Default)]
struct Metrics {
    active: u64,
    requests: u64,
    last: f64,
    model: String,
    profile: String,
    error: String,
    traces: VecDeque<V>,
}
struct Shared {
    cfg: Mutex<Config>,
    cache: Mutex<cache::Cache>,
    metrics: Mutex<Metrics>,
    http: reqwest::Client,
    start: Instant,
    replay: bool,
    logs: Option<PathBuf>,
    rejected: Mutex<HashMap<String, u8>>,
}
type App = Arc<Shared>;
impl Shared {
    fn error(&self, e: impl ToString) {
        self.metrics.lock().unwrap().error = e.to_string()
    }
    fn record(&self, trace: V, signature: &str) {
        if self.replay {
            let result = self.cache.lock().unwrap().store(
                text(&trace, "raw_thinking"),
                text(&trace, "emitted_summary"),
                signature,
            );
            if let Err(e) = result {
                self.error(e)
            }
        }
        let mut m = self.metrics.lock().unwrap();
        if let Some(dir) = &self.logs {
            let log = || -> Result<()> {
                fs::create_dir_all(dir)?;
                let mut f = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join(Utc::now().format("traces-%Y-%m-%d.jsonl").to_string()))?;
                writeln!(f, "{trace}")?;
                Ok(())
            };
            if let Err(e) = log() {
                m.error = e.to_string()
            }
        }
        m.traces.push_front(trace);
        m.traces.truncate(50);
    }
    fn status(&self, health: bool) -> V {
        let config = self.cfg.lock().unwrap().clone();
        let c = &config.data;
        let p = config.active();
        let (size, hits, misses) = {
            let db = self.cache.lock().unwrap();
            (db.size(), db.hits, db.misses)
        };
        if health {
            return json!({"status":"ok","implementation":"rust","active_profile":p["name"],"summarizer_mode":c["summarizer_mode"],
            "summarizer_base_url":c["summarizer_base_url"],"summarizer_model":c["summarizer_model"],"summary_style":c["summary_style"],"thinking_model":c["thinking_model"],
            "upstream_anthropic_url":p["anthropic_base_url"],"upstream_openai_url":p["openai_base_url"],"enable_shadow_replay":self.replay,"shadow_cache_size":size,
            "chunker":{"min_chars":c["chunk_min_chars"],"soft_chars":c["chunk_soft_chars"],"hard_chars":c["chunk_hard_chars"],
            "idle_flush_sec":number("CHUNK_IDLE_FLUSH_SEC",2.),"final_flush_timeout_sec":c["final_flush_timeout_sec"]}});
        }
        let ready = !resolve(p).is_empty();
        let m = self.metrics.lock().unwrap();
        let recent = m.traces.iter().take(20);
        let sum = |key: &str| recent.clone().filter_map(|v| v[key].as_f64()).sum::<f64>();
        let n = recent
            .clone()
            .filter(|v| v["first_summary_latency_ms"].is_number())
            .count();
        let chars = sum("summary_chars");
        json!({"status":"ok","implementation":"rust","uptime_sec":self.start.elapsed().as_secs_f64(),"active_streams":m.active,"total_requests":m.requests,
            "total_traces":recent.clone().count(),"shadow_cache_size":size,"shadow_hits":hits,"shadow_misses":misses,
            "avg_compression_ratio":(chars>0.).then(||(sum("raw_chars")*100./chars).round()/100.),
            "avg_first_summary_latency_ms":(n>0).then(||(sum("first_summary_latency_ms")*10./n as f64).round()/10.),
            "last_model":m.model,"last_profile":m.profile,"last_request_at":m.last,"last_error":m.error,"key_ready":ready,"config":config.public()})
    }
}
fn failure(code: StatusCode, e: impl ToString) -> Response {
    (code, Json(json!({"detail":e.to_string()}))).into_response()
}
async fn admin(
    State(app): State<App>,
    Path(path): Path<String>,
    Query(q): Query<HashMap<String, String>>,
    method: Method,
    bytes: Bytes,
) -> Response {
    let body: V = if bytes.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(v) => v,
            Err(e) => return failure(StatusCode::BAD_REQUEST, e),
        }
    };
    let mut code = StatusCode::BAD_REQUEST;
    let result: Result<V> = async {
        let change=|act,name:&str|app.cfg.lock().unwrap().change(act,name,&body);
        let cfg=app.cfg.lock().unwrap().clone();
        let p=cfg.active();
        match (method,path.as_str()){
            (Method::GET,"health"|"status")=>Ok(app.status(path=="health")),
            (Method::GET,"config")=>Ok(cfg.public()),
            (Method::GET,"traces")=>{
                let count=q.get("limit").and_then(|s|s.parse::<usize>().ok()).unwrap_or(20).clamp(1,50);
                let m=app.metrics.lock().unwrap();
                Ok(json!({"traces":m.traces.iter().take(count).collect::<Vec<_>>() }))
            }
            (Method::POST,"config")=>change("config",""),
            (Method::POST,"profiles")=>change("save",text(&body,"name").trim()),
            (Method::POST,s) if s.starts_with("profiles/")&&s.ends_with("/activate")=>{
                code=StatusCode::NOT_FOUND;change("activate",s[9..].strip_suffix("/activate").unwrap_or(""))
            }
            (Method::DELETE,s) if s.starts_with("profiles/")=>change("delete",&s[9..]),
            (Method::POST,"sync-opencode")=>{ensure!(body["models"].is_array(),"models required");code=StatusCode::INTERNAL_SERVER_ERROR;config::sync(&body)}
            (Method::GET,"models")=>{
                let key=resolve(p);ensure!(!key.is_empty(),"尚未配置上游密钥");
                code=StatusCode::BAD_GATEWAY;
                let data:V=app.http.get(format!("{}/v1/models",text(p,"openai_base_url").trim_end_matches('/')))
                    .timeout(Duration::from_secs(15)).bearer_auth(key).header("x-opencode-session",text(p,"session_id")).send().await?.error_for_status()?.json().await?;
                let models: Vec<_> = list(&data, "data")
                    .iter()
                    .filter(|m| !text(m, "id").is_empty())
                    .map(|m| json!({"id":m["id"], "name":m.get("name").unwrap_or(&m["id"])}))
                    .collect();
                Ok(json!({"profile":p["name"],"models":models}))
            }
            (Method::POST,"test")=>{
                code=StatusCode::BAD_GATEWAY;
                let start=Instant::now();
                let sample = body["sample_cot"].as_str().unwrap_or(concat!(
                    "Let me inspect auth_middleware.py to see how JWT expiration timestamps are validated. ",
                    "Wait, the server compares milliseconds against seconds!"
                ));
                let mut ctx=summary::Context::new(app.clone(),cfg.data.clone(),resolve(p),text(p,"session_id").into(),"Debug JWT auth validation".into());
                let mut output=String::new();
                ctx.summarize(sample,false,|s|output.push_str(s)).await?;
                Ok(json!({"ok":!output.is_empty(),"output":output,"latency_ms":ms(start),"profile":p["name"],"summarizer_model":cfg.data["summarizer_model"],"summary_style":cfg.data["summary_style"]}))
            }
            _=>{code=StatusCode::NOT_FOUND;anyhow::bail!("unknown endpoint")}
        }
    }
    .await;
    match result {
        Ok(v) => Json(v).into_response(),
        Err(e) => {
            if code.is_server_error() {
                app.error(&e)
            }
            failure(code, e)
        }
    }
}
#[tokio::main]
async fn main() -> Result<()> {
    initialize()?;
    let listener = tokio::net::TcpListener::bind(address())
        .await
        .context("代理端口不可用")?;
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(seconds(number("UPSTREAM_TIMEOUT_SEC", 600.)))
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()?;
    let app = Arc::new(Shared {
        cfg: Mutex::new(Config::load()?),
        cache: Mutex::new(cache::Cache::open(std::path::Path::new(&setting(
            "SHADOW_CACHE_DB",
            "shadow_cache.db",
        )))?),
        http,
        start: Instant::now(),
        replay: flag("ENABLE_SHADOW_REPLAY", true),
        logs: flag("TRACE_ENABLED", true).then(|| setting("TRACE_LOG_DIR", "traces").into()),
        metrics: Mutex::default(),
        rejected: Mutex::default(),
    });
    let router = Router::new()
        .route("/_proxy/{*path}", any(admin))
        .route("/", get(|| async { "CoT Proxy" }))
        .fallback(forward::handle)
        .with_state(app);
    println!("CoT Proxy · Rust · {}", listener.local_addr()?);
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
