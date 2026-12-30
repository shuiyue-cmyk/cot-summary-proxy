use super::{App, seconds};
use anyhow::Result;
use cot_proxy_native::*;
use regex::Regex;
use serde_json::{Value as V, json};
use std::{
    collections::{HashSet, VecDeque},
    sync::LazyLock,
};

static WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z0-9_']+|[\u4e00-\u9fff]+").unwrap());
static THINK: LazyLock<Regex> = LazyLock::new(|| Regex::new("(?is)<think>.*?</think>").unwrap());
fn tokens(s: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let s = s
        .trim_start_matches("我正在")
        .trim_start_matches("我在")
        .trim_start_matches("正在");
    for m in WORD.find_iter(&s.to_lowercase()) {
        let w = m.as_str();
        if w.is_ascii() || w.chars().count() == 1 {
            if !matches!(
                w,
                "i'm"
                    | "im"
                    | "the"
                    | "a"
                    | "an"
                    | "to"
                    | "of"
                    | "in"
                    | "on"
                    | "for"
                    | "and"
                    | "with"
                    | "that"
                    | "this"
            ) {
                out.insert(w.into());
            }
        } else {
            for pair in w.chars().collect::<Vec<_>>().windows(2) {
                out.insert(pair.iter().collect());
            }
        }
    }
    out
}
fn prefix(s: &str, en: bool) -> String {
    if en {
        let lower = s.to_ascii_lowercase();
        for p in ["i'm ", "i am ", "im "] {
            if lower.starts_with(p) {
                return format!("I'm {}", &s[p.len()..]);
            }
        }
        let first = lower.split_whitespace().next().unwrap_or("");
        if first.ends_with("ing") {
            return format!("I'm {first}{}", &s[first.len()..]);
        }
        return s.into();
    }
    format!(
        "我在{}",
        s.trim_start_matches("我正在")
            .trim_start_matches("正在")
            .trim_start_matches("我在")
    )
}
fn clean(s: &str) -> &str {
    s.trim_start_matches(|c: char| c.is_whitespace() || "-*•>\"'“”‘’\u{60}".contains(c))
}
fn skip(s: &str) -> bool {
    let t = s.trim().to_ascii_lowercase();
    t.contains("[skip]") || t.trim_matches(['[', ']', '.', ' ']) == "skip"
}
#[derive(Clone)]
pub struct Context {
    pub app: App,
    pub cfg: V,
    key: String,
    session: String,
    pub user: String,
    stage: String,
    recent: VecDeque<String>,
    steps: usize,
}
impl Context {
    pub fn new(app: App, cfg: V, key: String, session: String, user: String) -> Self {
        Self {
            app,
            cfg,
            key,
            session,
            user,
            stage: String::new(),
            recent: VecDeque::new(),
            steps: 99,
        }
    }
    fn remember(&mut self, h: &str, s: &str) {
        if !h.is_empty() {
            self.stage = h.into();
            self.steps = 0
        } else {
            self.steps += 1
        }
        self.recent.push_back(s.to_owned());
        if self.recent.len() > 5 {
            self.recent.pop_front();
        }
    }
    fn normalize(&mut self, raw: &str, allow_skip: bool) -> String {
        let style = text(&self.cfg, "summary_style");
        let en = style == "en_im";
        let filtered = THINK.replace_all(raw, "");
        let mut lines = filtered
            .split("<think>")
            .next()
            .unwrap_or("")
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty());
        let mut line = lines.next().unwrap_or("");
        if skip(line) {
            return String::new();
        }
        let mut header = "";
        if !en && line.starts_with("**") && line.ends_with("**") {
            let h = line.trim_matches(['*', '#', '：', ':', ' ']);
            if self.stage != h
                && (h.starts_with("转折") || self.steps >= number("MIN_STEPS_BETWEEN_HEADERS", 2))
            {
                header = h
            }
            line = lines.next().unwrap_or("");
        }
        line = clean(line).trim_end_matches(['*', '"', '”', '\u{60}']);
        let mut sentence = String::new();
        if !line.is_empty() && !skip(line) {
            let first = if en {
                line
            } else {
                line.split_inclusive(['。', '！', '？'])
                    .next()
                    .unwrap_or("")
            };
            sentence = prefix(&first.split_whitespace().collect::<Vec<_>>().join(" "), en);
            if !sentence.ends_with(['。', '！', '？', '.', '!', '?']) {
                sentence.push(if en { '.' } else { '。' })
            }
            let candidate = tokens(&sentence);
            if candidate.is_empty()
                || allow_skip
                    && self.recent.iter().any(|prev| {
                        let t = tokens(prev);
                        candidate.intersection(&t).count() * 100 >= candidate.union(&t).count() * 72
                    })
            {
                sentence.clear()
            }
        }
        let mut result = String::new();
        if !header.is_empty() && matches!(style, "zh_hybrid" | "zh_outline") {
            result = format!("**{header}**")
        }
        if style != "zh_outline" && !sentence.is_empty() {
            if !result.is_empty() {
                result.push_str("\n\n")
            }
            result.push_str(&sentence);
        }
        if !result.is_empty() {
            self.remember(
                header,
                if sentence.is_empty() {
                    &result
                } else {
                    &sentence
                },
            )
        }
        result
    }
    fn mock(&self, s: &str, allow_skip: bool) -> String {
        let low = s.to_ascii_lowercase();
        let has = |items: &[&str]| items.iter().any(|i| low.contains(i));
        if allow_skip && s.chars().count() < 120 && !has(&["wait", "error"]) {
            return String::new();
        }
        let (h, zh, en) = if has(&["wait", "actually", "wrong", "reconsider"]) {
            (
                "转折：修正排查方向",
                "我在重新评估之前的假设，因为发现了一个潜在边界问题。",
                "I'm reconsidering my earlier assumption after spotting a potential edge case.",
            )
        } else if has(&["test", "assert"]) {
            (
                "验证与测试方案",
                "我在确认如何用针对性测试来验证当前改动。",
                "I'm checking how to verify the implementation with targeted tests.",
            )
        } else if has(&["error", "bug", "fail", "exception"]) {
            (
                "定位异常根因",
                "我在定位报错的根本原因。",
                "I'm tracing the root cause of the reported failure.",
            )
        } else if has(&["pool", "file", "read", "grep"]) {
            (
                "检查相关配置与代码",
                "我在检查相关代码配置和上下文引用。",
                "I'm checking the relevant files and settings.",
            )
        } else {
            (
                "分析核心逻辑",
                "我在分析当前逻辑的实现细节。",
                "I'm analyzing the current step.",
            )
        };
        if self.cfg["summary_style"] == "en_im" {
            en.into()
        } else {
            format!("**{h}**\n{zh}")
        }
    }
    fn prompt(&self, chunk: &str, allow_skip: bool, hybrid: bool, en: bool) -> V {
        let system = if en {
            include_str!("en.txt")
        } else if hybrid {
            include_str!("hybrid.txt")
        } else {
            include_str!("zh.txt")
        };
        let mut lines = Vec::new();
        if !self.user.is_empty() {
            lines.push(format!(
                "{}{}",
                if en { "Task: " } else { "用户任务：" },
                self.user
            ))
        }
        if hybrid {
            lines.push(format!(
                "当前阶段：{}",
                if self.stage.is_empty() {
                    "（尚未开始）"
                } else {
                    &self.stage
                }
            ))
        }
        lines.push(
            match (en, self.recent.is_empty()) {
                (true, true) => "Previous updates: (none)",
                (true, false) => "Previous updates:",
                (false, true) => "之前进度：（无）",
                (false, false) => "之前进度：",
            }
            .to_string(),
        );
        lines.extend(self.recent.iter().map(|s| format!("- {s}")));
        lines.push(
            if en {
                "Latest reasoning chunk:"
            } else {
                "最新思考片段："
            }
            .into(),
        );
        lines.push(chunk.into());
        if !allow_skip {
            lines.push(if en{"Instruction: Do not output [SKIP]. Summarize the core step in one sentence starting with I'm ."}
            else if hybrid{"要求：不要输出 [SKIP]，请输出当前阶段标题（如需要）和一句以「我在」开头的简短中文进度。"}
            else{"要求：不要输出 [SKIP]，请用一句以「我在」开头的简短中文概括核心步骤。"}.into())
        }
        json!({"model":self.cfg["summarizer_model"],"messages":[{"role":"system","content":system},{"role":"user","content":lines.join("\n")}],
            "max_tokens":number("SUMMARIZER_MAX_TOKENS",110u32),"temperature":number("SUMMARIZER_TEMPERATURE",0.1),"stream":!hybrid})
    }
    pub async fn summarize(
        &mut self,
        chunk: &str,
        allow_skip: bool,
        mut emit: impl FnMut(&str),
    ) -> Result<()> {
        if self.cfg["summarizer_mode"] == "mock" {
            let out = self.normalize(&self.mock(chunk, allow_skip), allow_skip);
            if !out.is_empty() {
                emit(&out)
            }
            return Ok(());
        }
        let en = self.cfg["summary_style"] == "en_im";
        let model = text(&self.cfg, "summarizer_model").to_lowercase();
        let hybrid = !en
            && (self.cfg["summary_style"] != "zh_wozai"
                || model.contains("minicpm5")
                || model.contains("cot-summary"));
        let base = text(&self.cfg, "summarizer_base_url").trim_end_matches('/');
        let key = text(&self.cfg, "summarizer_api_key").trim();
        let auth = if key.eq_ignore_ascii_case("inherit") {
            &self.key
        } else {
            key
        };
        let mut payload = self.prompt(chunk, allow_skip, hybrid, en);
        let mut rejected = *self.app.rejected.lock().unwrap().get(base).unwrap_or(&0);
        let response = loop {
            let template = self.cfg["summarizer_disable_thinking"] == true && rejected & 1 == 0;
            let effort =
                !text(&self.cfg, "summarizer_reasoning_effort").is_empty() && rejected & 2 == 0;
            if template {
                payload["chat_template_kwargs"] = json!({"enable_thinking":false})
            }
            if effort {
                payload["reasoning_effort"] = self.cfg["summarizer_reasoning_effort"].clone()
            }
            let mut req = self
                .app
                .http
                .post(format!("{base}/chat/completions"))
                .json(&payload)
                .timeout(seconds(number("SUMMARIZER_TIMEOUT_SEC", 12.)));
            if !auth.is_empty() {
                req = req.bearer_auth(auth)
            }
            if !self.session.is_empty() {
                req = req.header("x-opencode-session", &self.session)
            }
            let reply = req.send().await?;
            if matches!(reply.status().as_u16(), 400 | 422) && (template || effort) {
                rejected |= if template { 1 } else { 2 };
                payload.as_object_mut().unwrap().remove(if template {
                    "chat_template_kwargs"
                } else {
                    "reasoning_effort"
                });
                self.app
                    .rejected
                    .lock()
                    .unwrap()
                    .insert(base.into(), rejected);
                continue;
            }
            break reply.error_for_status()?;
        };
        let mut raw = String::new();
        let mut sent = String::new();
        if response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|t| t.contains("text/event-stream"))
        {
            let mut events = super::stream::Events::new(response);
            while let Some(event) = events.next().await? {
                if event.data == "[DONE]" {
                    break;
                }
                let Ok(v) = serde_json::from_str::<V>(&event.data) else {
                    continue;
                };
                let token = text(&v["choices"][0]["delta"], "content");
                if token.is_empty() {
                    continue;
                }
                raw.push_str(token);
                if hybrid {
                    continue;
                }
                let filtered = THINK.replace_all(&raw, "");
                let s = clean(&filtered);
                let low = s.to_ascii_lowercase();
                if low.contains("<think")
                    || low.starts_with('<')
                    || "[skip]".starts_with(&low)
                    || "skip".starts_with(&low)
                {
                    continue;
                }
                if skip(s) {
                    return Ok(());
                }
                if sent.is_empty() && s.chars().count() < (if en { 6 } else { 4 }) {
                    continue;
                }
                let first = s.lines().next().unwrap_or("");
                let sentence = if en {
                    first
                } else {
                    first
                        .split_inclusive(['。', '！', '？'])
                        .next()
                        .unwrap_or("")
                };
                let next = prefix(sentence, en);
                if let Some(tail) = next.strip_prefix(&sent)
                    && !tail.is_empty()
                {
                    emit(tail);
                    sent = next
                }
                if s.contains('\n') || !en && sentence.ends_with(['。', '！', '？']) {
                    break;
                }
            }
        } else {
            let v: V = response.json().await?;
            raw = text(&v["choices"][0]["message"], "content").into()
        }
        if sent.is_empty() {
            let out = self.normalize(&raw, allow_skip);
            if !out.is_empty() {
                emit(&out)
            }
        } else {
            if !sent.trim_end().ends_with(['。', '！', '？', '.', '!', '?']) {
                let end = if en { "." } else { "。" };
                emit(end);
                sent.push_str(end)
            }
            self.remember("", &sent);
        }
        Ok(())
    }
}
