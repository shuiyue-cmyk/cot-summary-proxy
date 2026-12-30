use super::*;
use axum::{
    body::{Body, to_bytes},
    extract::Request,
    http::{HeaderMap, header},
};
use futures_util::StreamExt;

fn intent(body: &V) -> String {
    for msg in list(body, "messages")
        .iter()
        .rev()
        .filter(|v| v["role"] == "user")
    {
        let parts = list(msg, "content")
            .iter()
            .filter_map(|v| {
                if v["type"] == "text" {
                    v["text"].as_str()
                } else {
                    v.as_str()
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        let s = msg["content"].as_str().unwrap_or(&parts);
        if !s.is_empty() {
            return s
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(280)
                .collect();
        }
    }
    String::new()
}
fn strip(headers: &mut HeaderMap) {
    if let Some(value) = headers.get("connection").cloned()
        && let Ok(names) = value.to_str()
    {
        for name in names.split(',') {
            headers.remove(name.trim());
        }
    }
    for k in [
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "te",
        "trailer",
        "upgrade",
        "proxy-authorization",
        "proxy-authenticate",
        "x-cot-proxy-mode",
    ] {
        headers.remove(k);
    }
}
fn header_str<'a>(headers: &'a HeaderMap, k: &str) -> &'a str {
    headers
        .get(k)
        .and_then(|s| s.to_str().ok())
        .unwrap_or_default()
        .trim()
}
pub async fn handle(State(app): State<App>, request: Request) -> Response {
    let path = request.uri().path().to_string();
    let (anthropic, sub) = if let Some(s) = path.strip_prefix("/anthropic/") {
        (true, s)
    } else if let Some(s) = path.strip_prefix("/openai/") {
        (false, s)
    } else if path == "/v1/messages" || path.starts_with("/v1/messages/") {
        (true, &path[1..])
    } else if matches!(path.as_str(), "/v1/chat/completions" | "/v1/models") {
        (false, &path[1..])
    } else {
        return failure(StatusCode::NOT_FOUND, "unknown route");
    };
    match proxy(app.clone(), request, anthropic, sub).await {
        Ok(resp) => resp,
        Err(e) => {
            app.error(&e);
            failure(StatusCode::BAD_GATEWAY, e)
        }
    }
}
async fn proxy(app: App, request: Request, anthropic: bool, sub: &str) -> Result<Response> {
    let cfg = app.cfg.lock().unwrap().clone();
    let c = &cfg.data;
    let p = cfg.active();
    let base = text(
        p,
        if anthropic {
            "anthropic_base_url"
        } else {
            "openai_base_url"
        },
    );
    let mut url = format!(
        "{}/{}",
        base.trim_end_matches('/'),
        sub.trim_start_matches('/')
    );
    if let Some(query) = request.uri().query() {
        url.push('?');
        url.push_str(query)
    }
    let target = sub.trim_end_matches('/').ends_with(if anthropic {
        "messages"
    } else {
        "chat/completions"
    });
    let (parts, body) = request.into_parts();
    let mut h = parts.headers;
    let pass = c["summarizer_mode"] == "passthrough"
        || header_str(&h, "x-cot-proxy-mode").eq_ignore_ascii_case("passthrough");
    strip(&mut h);
    h.insert(header::ACCEPT_ENCODING, "identity".parse()?);
    let auth = header_str(&h, "authorization");
    let mut key = if auth.to_ascii_lowercase().starts_with("bearer ") {
        auth[7..].trim()
    } else {
        header_str(&h, "x-api-key")
    }
    .to_owned();
    if matches!(
        key.to_lowercase().as_str(),
        "" | "cot-proxy-local" | "dummy" | "none" | "local"
    ) {
        let fallback = resolve(p);
        if !fallback.is_empty() {
            key = fallback;
            h.remove("x-api-key");
            h.insert(header::AUTHORIZATION, format!("Bearer {key}").parse()?);
        }
    }
    if !h.contains_key("x-opencode-session") && !text(p, "session_id").is_empty() {
        h.insert("x-opencode-session", text(p, "session_id").parse()?);
    }
    let session = header_str(&h, "x-opencode-session").to_owned();
    let mut bytes = to_bytes(body, usize::MAX).await?;
    let mut model = "unknown".to_string();
    let mut user = String::new();
    let mut streaming = false;
    if parts.method == Method::POST
        && let Ok(mut data @ V::Object(_)) = serde_json::from_slice::<V>(&bytes)
    {
        let mut changed = false;
        if target {
            if c["thinking_model_override"] == true && !text(c, "thinking_model").trim().is_empty()
            {
                data["model"] = c["thinking_model"].clone();
                changed = true
            }
            let effort = text(c, "reasoning_effort_override");
            if !matches!(effort, "auto" | "") {
                if !anthropic {
                    data["reasoning_effort"] = json!(if effort == "off" { "none" } else { effort });
                    changed = true
                } else if effort == "off" {
                    data.as_object_mut().unwrap().remove("thinking");
                    changed = true
                }
            }
            if app.replay {
                changed |= app.cache.lock().unwrap().restore(&mut data, anthropic)?
            }
        }
        user = intent(&data);
        model = data["model"].as_str().unwrap_or("unknown").to_owned();
        streaming = target && data["stream"] == true;
        if changed {
            bytes = Bytes::from(serde_json::to_vec(&data)?)
        }
    }
    {
        let mut m = app.metrics.lock().unwrap();
        m.requests += 1;
        m.last = now();
        m.profile = text(p, "name").into();
        if model != "unknown" {
            m.model = model.clone()
        }
    }
    let resp = app
        .http
        .request(parts.method, url)
        .headers(h)
        .body(bytes)
        .send()
        .await?;
    let status = resp.status();
    let mut headers = resp.headers().clone();
    strip(&mut headers);
    let sse = streaming
        && status.is_success()
        && header_str(&headers, "content-type")
            .to_ascii_lowercase()
            .contains("text/event-stream");
    let body = if !sse {
        if status.is_client_error() || status.is_server_error() {
            app.error(format!("上游返回 {status}"))
        }
        Body::from_stream(resp.bytes_stream())
    } else {
        headers.insert(header::CACHE_CONTROL, "no-cache".parse()?);
        headers.insert("x-accel-buffering", "no".parse()?);
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        let guard = Active::start(app.clone());
        tokio::spawn(async move {
            let _guard = guard;
            let run = async {
                if pass {
                    let mut upstream = resp.bytes_stream();
                    while let Some(chunk) = upstream.next().await {
                        tx.send(Ok(chunk?)).await?;
                    }
                    Ok(())
                } else {
                    let ctx = summary::Context::new(app.clone(), cfg.data, key, session, user);
                    stream::transform(resp, tx.clone(), ctx, anthropic, model).await
                }
            };
            tokio::select! {
                _=tx.closed()=>{},
                result=run=>if let Err(e)=result{app.error(&e);let _=tx.send(Err(std::io::Error::other(e.to_string()))).await;},
            }
        });
        Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx))
    };
    let mut out = Response::new(body);
    *out.status_mut() = status;
    *out.headers_mut() = headers;
    Ok(out)
}
struct Active(App);
impl Active {
    fn start(app: App) -> Self {
        app.metrics.lock().unwrap().active += 1;
        Self(app)
    }
}
impl Drop for Active {
    fn drop(&mut self) {
        self.0.metrics.lock().unwrap().active -= 1
    }
}
