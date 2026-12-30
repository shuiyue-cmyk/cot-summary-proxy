use anyhow::{Context, Result};
use serde_json::{Value as Json, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub const OPENAI: &str = "https://opencode.ai/inference/go/openai";
pub const ANTHROPIC: &str = "https://opencode.ai/inference/go/anthropic";
pub const SESSION: &str = "ses_cot_proxy_local";
pub const DEFAULT_MODEL: &str = "deepseek-v4.1-flash";
pub const EFFORTS: [&str; 7] = ["auto", "off", "low", "medium", "high", "xhigh", "max"];
pub const STYLES: [&str; 4] = ["zh_hybrid", "zh_wozai", "zh_outline", "en_im"];
pub const MODES: [&str; 3] = ["llm", "passthrough", "mock"];

pub fn initialize() -> Result<()> {
    let exe = env::current_exe()?;
    if let Some(dir) = exe
        .parent()
        .filter(|dir| dir.join("launch_tui.cmd").is_file())
    {
        env::set_current_dir(dir)?;
    } else if Path::new("../launch_tui.cmd").is_file() && Path::new("Cargo.toml").exists() {
        env::set_current_dir("..")?;
    }
    if Path::new(".env").exists() {
        let data = fs::read_to_string(".env")?;
        let vars = parse_env(&data)?;
        let _ = VARS.set(vars);
    }
    Ok(())
}

type Variables = std::collections::HashMap<String, String>;
static VARS: std::sync::OnceLock<Variables> = std::sync::OnceLock::new();

fn parse_env(data: &str) -> Result<Variables> {
    // Python dotenv leaves single Windows path separators intact.
    let mut paths = Variables::new();
    let mut rest = String::new();
    for line in data.trim_start_matches('\u{feff}').lines() {
        if let Some((k, value)) = line.split_once('=') {
            let key = k.trim().to_uppercase();
            if matches!(
                key.as_str(),
                "LLAMA_SERVER_BIN"
                    | "LOCAL_MODEL_1B_PATH"
                    | "LOCAL_MODEL_2B_PATH"
                    | "TRACE_LOG_DIR"
                    | "SHADOW_CACHE_DB"
                    | "STATE_FILE"
            ) && value.contains('\\')
            {
                let value = value
                    .split(" #")
                    .next()
                    .unwrap_or_default()
                    .trim()
                    .trim_matches(['"', '\'']);
                paths.insert(key, value.into());
                continue;
            }
        }
        rest.push_str(line);
        rest.push('\n');
    }
    for (i, item) in dotenvy::from_read_iter(rest.as_bytes()).enumerate() {
        let (key, value) =
            item.map_err(|_| anyhow::anyhow!("无法读取 .env 中的第 {} 项", i + 1))?;
        paths.insert(key.to_uppercase(), value);
    }
    Ok(paths)
}
fn variable(k: &str) -> Option<String> {
    env::var(k).ok().or_else(|| VARS.get()?.get(k).cloned())
}
pub fn setting(k: &str, default: &str) -> String {
    variable(k).unwrap_or_else(|| default.into())
}
pub fn number<T: std::str::FromStr>(k: &str, default: T) -> T {
    variable(k).and_then(|s| s.parse().ok()).unwrap_or(default)
}
pub fn flag(k: &str, default: bool) -> bool {
    variable(k)
        .map(|s| matches!(s.to_lowercase().as_str(), "true" | "yes" | "on" | "1"))
        .unwrap_or(default)
}
#[test]
fn windows_paths() {
    let data=parse_env("LLAMA_SERVER_BIN=D:\\new folder\\test.exe\nLOCAL_MODEL_1B_PATH=C:\\user\\model.gguf\nPROXY_PORT=18765").unwrap();
    assert_eq!(data["LLAMA_SERVER_BIN"], r"D:\new folder\test.exe");
    assert_eq!(data["LOCAL_MODEL_1B_PATH"], r"C:\user\model.gguf");
    assert_eq!(data["PROXY_PORT"], "18765");
}
pub fn address() -> String {
    format!(
        "{}:{}",
        setting("PROXY_HOST", "127.0.0.1"),
        number("PROXY_PORT", 18765u16)
    )
}
pub fn base() -> String {
    format!("http://{}", address().replace("0.0.0.0:", "127.0.0.1:"))
}
pub fn local_port() -> u16 {
    number("LOCAL_SUMMARIZER_PORT", 8081)
}
pub fn local() -> String {
    format!("http://127.0.0.1:{}", local_port())
}
pub fn home() -> Result<PathBuf> {
    env::home_dir().context("无法定位用户目录")
}
pub fn text<'a>(v: &'a Json, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
pub fn list<'a>(v: &'a Json, k: &str) -> &'a [Json] {
    v[k].as_array().map(Vec::as_slice).unwrap_or_default()
}
pub fn read_json(path: &Path) -> Result<Json> {
    let contents =
        fs::read_to_string(path).with_context(|| format!("无法读取 {}", path.display()))?;
    Ok(serde_json::from_str(
        contents.trim_start_matches('\u{feff}'),
    )?)
}
pub fn save_json(path: &Path, data: &Json) -> Result<()> {
    use std::io::Write;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut f = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut f, data)?;
    writeln!(f)?;
    f.as_file().sync_all()?;
    f.persist(path)?;
    Ok(())
}
pub fn defaults() -> Json {
    json!({"thinking_model":DEFAULT_MODEL,"thinking_model_override":false,"reasoning_effort_override":"auto",
        "summary_style":setting("SUMMARY_STYLE","zh_hybrid"),"summarizer_mode":setting("SUMMARIZER_MODE","llm"),
        "summarizer_model":setting("SUMMARIZER_MODEL","minicpm5-1b-cot-summary"),
        "summarizer_base_url":setting("SUMMARIZER_BASE_URL","http://127.0.0.1:8081/v1"),
        "summarizer_api_key":setting("SUMMARIZER_API_KEY","local"),
        "summarizer_disable_thinking":flag("SUMMARIZER_DISABLE_THINKING",true),
        "summarizer_reasoning_effort":setting("SUMMARIZER_REASONING_EFFORT",""),
        "chunk_min_chars":number("CHUNK_MIN_CHARS",160usize),"chunk_soft_chars":number("CHUNK_SOFT_CHARS",360usize),
        "chunk_hard_chars":number("CHUNK_HARD_CHARS",1200usize),"final_flush_timeout_sec":number("FINAL_FLUSH_TIMEOUT_SEC",0.8_f64)})
}
