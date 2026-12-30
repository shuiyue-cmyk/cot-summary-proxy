use anyhow::{Context, Result, ensure};
use cot_proxy_native::*;
use serde_json::{Value as Json, json};
use std::path::PathBuf;

pub fn profile(name: &str) -> Json {
    json!({"name":name,"api_key":setting("UPSTREAM_API_KEY","from-claude-settings"),
"session_id":setting("DEFAULT_OPENCODE_SESSION",SESSION),"openai_base_url":setting("UPSTREAM_OPENAI_URL",OPENAI),
"anthropic_base_url":setting("UPSTREAM_ANTHROPIC_URL",ANTHROPIC)})
}

pub fn resolve(p: &Json) -> String {
    let key = text(p, "api_key").trim();
    match key.to_ascii_lowercase().as_str() {
        "passthrough" => String::new(),
        "from-claude-settings" => home()
            .and_then(|h| read_json(&h.join(".claude/settings.json")))
            .ok()
            .and_then(|v| {
                ["ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"]
                    .iter()
                    .map(|k| text(&v["env"], k))
                    .find(|v| !v.is_empty())
                    .map(|v| v.trim().to_owned())
            })
            .unwrap_or_default(),
        _ => key.to_owned(),
    }
}
fn mask(key: &str) -> String {
    let k = key.trim();
    if k.is_empty() {
        return "(empty)".into();
    }
    if matches!(k, "from-claude-settings" | "inherit" | "passthrough") {
        return k.to_owned();
    }
    let n = k.chars().count();
    if n <= 10 {
        return format!("{}****", k.chars().take(2).collect::<String>());
    }
    format!(
        "{}...{}",
        k.chars().take(6).collect::<String>(),
        k.chars().skip(n - 4).collect::<String>()
    )
}
fn update(cfg: &mut Json, patch: &Json) -> Result<()> {
    ensure!(patch.is_object(), "需要配置对象");
    for (k, default) in defaults().as_object().unwrap() {
        let v = &patch[k];
        if v.is_null() {
            continue;
        }
        ensure!(
            (v.is_string() && default.is_string())
                || (v.is_boolean() && default.is_boolean())
                || (v.is_number() && default.is_number()),
            "无效字段 {k}"
        );
        cfg[k] = match k.as_str() {
            "chunk_min_chars" | "chunk_soft_chars" | "chunk_hard_chars" => {
                json!(v.as_u64().context("需要正整数")?.max(40))
            }
            "final_flush_timeout_sec" => json!(v.as_f64().context("需要秒数")?.clamp(0.2, 3600.0)),
            _ => v.clone(),
        };
    }
    ensure!(
        MODES.contains(&text(cfg, "summarizer_mode"))
            && STYLES.contains(&text(cfg, "summary_style")),
        "不支持的模式或风格"
    );
    Ok(())
}

#[derive(Clone)]
pub struct Config {
    pub data: Json,
    path: PathBuf,
}
impl Config {
    pub fn load() -> Result<Self> {
        let path = PathBuf::from(setting("STATE_FILE", "proxy_state.json"));
        let mut data = defaults();
        data["active_profile"] = json!("default");
        data["profiles"] = json!([profile("default")]);
        if path.exists() {
            let saved = read_json(&path)?;
            update(&mut data, &saved)?;
            let mut profiles = vec![];
            for p in list(&saved, "profiles") {
                let name = text(p, "name");
                if name.is_empty() {
                    continue;
                }
                let mut prof = profile(name);
                for (k, v) in prof.as_object_mut().unwrap() {
                    if p[k].is_string() {
                        *v = p[k].clone()
                    }
                }
                profiles.push(prof);
            }
            if !profiles.is_empty() {
                data["active_profile"] = profiles
                    .iter()
                    .find(|p| p["name"] == saved["active_profile"])
                    .unwrap_or(&profiles[0])["name"]
                    .clone();
                data["profiles"] = Json::Array(profiles);
            }
        }
        Ok(Self { data, path })
    }
    pub fn active(&self) -> &Json {
        list(&self.data, "profiles")
            .iter()
            .find(|p| p["name"] == self.data["active_profile"])
            .expect("active profile")
    }
    pub fn public(&self) -> Json {
        let mut out = self.data.clone();
        out["summarizer_api_key_masked"] = json!(mask(text(&out, "summarizer_api_key")));
        out.as_object_mut().unwrap().remove("summarizer_api_key");
        for p in out["profiles"].as_array_mut().unwrap() {
            p["api_key_masked"] = json!(mask(text(p, "api_key")));
            p.as_object_mut().unwrap().remove("api_key");
        }
        out["active_profile_detail"] = list(&out, "profiles")
            .iter()
            .find(|p| p["name"] == out["active_profile"])
            .cloned()
            .unwrap_or_default();
        out
    }
    pub fn change(&mut self, action: &str, name: &str, body: &Json) -> Result<Json> {
        let mut data = self.data.clone();
        let mut active = text(&data, "active_profile").to_owned();
        let profiles = data["profiles"].as_array_mut().unwrap();
        let pos = profiles.iter().position(|p| p["name"] == name);
        match action {
            "save" => {
                ensure!(
                    !name.is_empty() && !name.contains('/'),
                    "请填写有效配置名称"
                );
                let mut p = profile(name);
                for k in ["session_id", "openai_base_url", "anthropic_base_url"] {
                    let val = text(body, k).trim();
                    if !val.is_empty() {
                        p[k] = json!(val)
                    }
                }
                let key = text(body, "api_key").trim();
                p["api_key"] = json!(if key.is_empty() {
                    pos.map(|i| text(&profiles[i], "api_key"))
                        .unwrap_or_default()
                } else {
                    key
                });
                if let Some(i) = pos {
                    profiles[i] = p
                } else {
                    profiles.push(p)
                }
                if body["activate"] == true {
                    active = name.to_owned()
                }
            }
            "activate" => {
                ensure!(pos.is_some(), "配置不存在");
                active = name.to_owned()
            }
            "delete" => {
                ensure!(profiles.len() > 1, "至少保留一项密钥配置");
                profiles.remove(pos.context("配置不存在")?);
                if name == active {
                    active = text(&profiles[0], "name").to_owned()
                }
            }
            _ => update(&mut data, body)?,
        }
        data["active_profile"] = json!(active);
        save_json(&self.path, &data)?;
        self.data = data;
        Ok(self.public())
    }
}
pub fn sync(body: &Json) -> Result<Json> {
    let path = home()?.join(".config/opencode/opencode.jsonc");
    let mut data = read_json(&path)?;
    ensure!(
        data.is_object() && (data["providers"].is_null() || data["providers"].is_object()),
        "无法解析 OpenCode 配置"
    );
    let mut ids = vec![];
    for id in list(body, "models")
        .iter()
        .filter_map(Json::as_str)
        .map(str::trim)
    {
        if !id.is_empty() && !ids.contains(&id) {
            ids.push(id)
        }
    }
    if ids.is_empty() {
        ids.push(DEFAULT_MODEL)
    }
    let variants: Vec<_> = EFFORTS[1..]
        .iter()
        .map(|id| json!({"id":id,"settings":{"reasoningEffort":id}}))
        .collect();
    let compat = json!({"reasoningField":"reasoning_content","maxTokensField":"max_tokens"});
    let mut models = json!({});
    for id in &ids {
        models[*id] = json!({"name":format!("{id} (Live Summary)"),"capabilities":{"tools":true,"input":["text","image"],"output":["text"],"reasoning":{"supported":true}},
            "compatibility":compat,"limit":{"context":1000000,"output":384000},"variants":variants});
    }
    data["providers"]["opencode-go-summary"] = json!({"name":"OpenCode Go · CoT Summary","package":"@opencode/ai/providers/openai-compatible",
        "settings":{"baseURL":format!("{}/openai/v1",base()),"apiKey":"cot-proxy-local","headerTimeout":600000,"chunkTimeout":600000},
        "compatibility":compat,"models":models});
    save_json(&path, &data)?;
    Ok(json!({"ok":true,"models":ids,"path":path}))
}
