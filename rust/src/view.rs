use super::*;
use Action::{Button as Btn, Field, Tab};
use chrono::{DateTime, Local};
use ratatui::{
    Frame,
    buffer::Buffer,
    layout::Rect,
    style::{Color, Style, Stylize},
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};
const BASE: Color = Color::Rgb(12, 17, 26);
const PANEL: Color = Color::Rgb(21, 30, 44);
const RAISED: Color = Color::Rgb(36, 51, 73);
const INK: Color = Color::Rgb(227, 234, 244);
const QUIET: Color = Color::Rgb(154, 173, 196);
const MINT: Color = Color::Rgb(98, 228, 195);
const SKY: Color = Color::Rgb(145, 187, 255);
const RED: Color = Color::Rgb(255, 153, 158);
const GOLD: Color = Color::Rgb(255, 202, 133);
const TINT: Color = Color::Rgb(28, 58, 65);

fn width(s: &str) -> u16 {
    s.width().min(65535) as u16
}
fn fit(s: &str, w: u16) -> String {
    let clean = s.replace(char::is_control, " ");
    if width(&clean) <= w {
        return clean;
    }
    let mut n = 0;
    let mut short = String::new();
    for ch in clean.chars() {
        n += ch.width().unwrap_or(0);
        if n >= w as usize {
            break;
        }
        short.push(ch);
    }
    short.push('…');
    short
}
fn time(s: &str) -> String {
    DateTime::parse_from_rfc3339(s)
        .map(|ts| ts.with_timezone(&Local).format("%H:%M:%S").to_string())
        .unwrap_or("—".into())
}
fn value(v: &V, k: &str) -> String {
    let s = selected(v, k);
    if s.is_empty() { "—".into() } else { s }
}
fn duration(seconds: f64) -> String {
    let n = seconds as u64;
    format!("{:02}:{:02}:{:02}", n / 3600, n / 60 % 60, n % 60)
}
fn latency(row: &V) -> String {
    match row["first_summary_latency_ms"].as_f64() {
        Some(t) if t >= 1000. => format!("{:.1}s", t / 1000.),
        Some(t) => format!("{t:.0}ms"),
        None => "—".into(),
    }
}
fn trend(traces: &[V], len: usize) -> String {
    let values: Vec<_> = traces
        .iter()
        .filter_map(|v| v["first_summary_latency_ms"].as_f64())
        .take(len)
        .collect();
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(0., f64::max);
    if values.is_empty() {
        return "—".into();
    }
    values
        .iter()
        .rev()
        .map(|v| {
            let i = if max > min {
                ((v - min) * 7. / (max - min)).round() as usize
            } else {
                3
            };
            ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'][i.min(7)]
        })
        .collect()
}
struct Paint {
    r: Rect,
    s: String,
    style: Style,
}
#[derive(Default)]
pub struct Layout {
    pub hits: Vec<(Rect, Action)>,
    pub order: Vec<(u16, Action)>,
    pub max: u16,
    pub height: u16,
}
struct Page<'a> {
    a: &'a App,
    ops: Vec<Paint>,
    buttons: Vec<(Rect, Action)>,
    w: u16,
    small: bool,
    stack: bool,
}
impl Page<'_> {
    fn paint(&mut self, r: Rect, s: impl Into<String>, style: Style) {
        self.ops.push(Paint {
            r,
            s: s.into(),
            style,
        })
    }
    fn panel(&mut self, x: u16, y: u16, w: u16, h: u16) {
        self.paint(Rect::new(x, y, w, h), "", Style::new().bg(PANEL))
    }
    fn label(&mut self, x: u16, y: u16, w: u16, s: impl Into<String>, color: Color) {
        self.paint(Rect::new(x, y, w, 1), s, Style::new().fg(color))
    }
    fn title(&mut self, x: u16, y: u16, w: u16, s: &str) {
        self.paint(Rect::new(x, y, w, 1), s, Style::new().fg(INK).bold())
    }
    fn control(&mut self, r: Rect, s: impl Into<String>, action: Action, style: Style) {
        self.buttons.push((r, action));
        let style = if self.a.focus == Some(action) {
            Style::new().bg(SKY).fg(BASE).bold()
        } else {
            style
        };
        self.paint(r, s, style)
    }
    fn btn(&mut self, x: u16, y: u16, s: &str, action: Action, fg: Color) -> u16 {
        let (fg, bg) = match fg {
            MINT => (BASE, MINT),
            SKY => (SKY, PANEL),
            RED => (RED, Color::Rgb(52, 37, 47)),
            _ => (INK, RAISED),
        };
        let label = format!(" {s} ");
        let w = width(&label);
        self.control(
            Rect::new(x, y, w, 1),
            label,
            action,
            Style::new().fg(fg).bg(bg),
        );
        w + 1
    }
    fn field(&mut self, x: u16, y: u16, w: u16, k: &'static str, label: &str) {
        let form = if self.a.tab == 2 {
            &self.a.profile
        } else {
            &self.a.form
        };
        let l = if self.small { 11 } else { 13 };
        self.label(x, y, l, label, QUIET);
        let mut s = selected(form, k);
        let mut color = INK;
        if k == "api_key" && !s.is_empty() {
            s = "•".repeat(s.chars().count().min(24))
        }
        if k == "thinking_model_override" {
            s = if s == "true" {
                "强制指定"
            } else {
                "跟随客户端"
            }
            .into()
        }
        if !options(k).is_empty() || k == "thinking_model_override" {
            s = format!("{}  ▸", localized(&s));
            color = SKY;
        }
        if s.is_empty() {
            s = match k {
                "api_key" if self.a.editing_profile => "留空保留原密钥",
                "name" => "例如 go-main",
                "api_key" => "输入密钥",
                _ => "点击填写",
            }
            .into();
            color = QUIET
        }
        self.control(
            Rect::new(x + l, y, w - l, 1),
            format!(" {s}"),
            Field(k),
            Style::new().bg(RAISED).fg(color),
        );
    }
    fn paragraphs(&mut self, x: u16, mut y: u16, w: u16, content: &str, color: Color) -> u16 {
        for line in textwrap::wrap(content, w as usize) {
            self.label(x, y, w, line.to_string(), color);
            y += 1;
        }
        y
    }
    fn pair(&self) -> (u16, u16) {
        if self.stack {
            (self.w, 0)
        } else {
            let w = (self.w - 2) / 2;
            (w, self.w - w)
        }
    }
    fn overview(&mut self) -> u16 {
        let a = self.a;
        let (w, right) = self.pair();
        let small = self.small;
        let h = if small { 5 } else { 6 };
        let pad = if small { 1 } else { 2 };
        let cfg = a.cfg();
        let uptime = duration(a.status["uptime_sec"].as_f64().unwrap_or_default());
        let size = if text(cfg, "summarizer_model").contains("2b") {
            "2B"
        } else {
            "1B"
        };
        for i in 0..2 {
            let proxy = i == 0;
            let x = if proxy { 0 } else { right };
            let y = if proxy || !self.stack { 0 } else { h + 1 };
            self.panel(x, y, w, h);
            let run = if proxy {
                a.online()
            } else {
                a.engine.is_some()
            };
            let title = if proxy {
                "本地代理"
            } else {
                "本地引擎"
            };
            self.title(x + pad, y + 1, 8, title);
            self.label(
                x + pad + 10,
                y + 1,
                7,
                if !a.checked {
                    "检查中"
                } else if run {
                    "● 在线"
                } else {
                    "○ 离线"
                },
                if run { MINT } else { QUIET },
            );
            let label = match (proxy, run) {
                (true, true) => "停止代理".into(),
                (true, false) => "启动代理".into(),
                (false, true) => "停止引擎".into(),
                _ => format!("启动 {size} 引擎"),
            };
            self.btn(
                x + w - pad - width(&label) - 2,
                y + 1,
                &label,
                Btn(if proxy { "proxy" } else { "engine" }),
                if run { RED } else { MINT },
            );
            self.label(
                x + pad,
                y + h - 3,
                w - 2 * pad,
                if proxy { base() } else { local() },
                INK,
            );
            let note = if proxy {
                if run {
                    format!("已运行  {uptime}")
                } else {
                    "启动后可连接客户端".into()
                }
            } else {
                a.engine
                    .clone()
                    .unwrap_or_else(|| "使用远程摘要时无需启动".into())
            };
            self.label(x + pad, y + h - 2, w - 2 * pad, note, QUIET);
        }
        let mut y = if self.stack { 2 * (h + 1) } else { h + 1 };
        if !a.online() {
            self.panel(0, y, w, 9);
            self.title(pad, y + 1, w - 4, "开始使用");
            for (i, s) in [
                "启动本地代理",
                "在「密钥」页确认上游密钥",
                "选择摘要模型，回到总览测试",
            ]
            .iter()
            .enumerate()
            {
                let yy = y + 3 + 2 * i as u16;
                self.label(pad, yy, 3, format!("0{}", i + 1), MINT);
                self.label(pad + 4, yy, w - 6, *s, INK);
            }
            if self.stack {
                y += 10
            }
            self.panel(right, y, w, 9);
            self.title(right + pad, y + 1, w - 4, "客户端接入地址");
            for (i, (name, endpoint)) in [("OpenCode", "openai/v1"), ("Claude Code", "anthropic")]
                .iter()
                .enumerate()
            {
                let yy = y + 3 + i as u16 * 3;
                self.label(right + pad, yy, w - 4, *name, QUIET);
                self.label(
                    right + pad,
                    yy + 1,
                    w - 2 * pad,
                    format!("{}/{endpoint}", base()),
                    INK,
                )
            }
            return y + 9;
        }
        let columns = if self.w < 56 { 2 } else { 4 };
        for (i, (label, k, unit, col)) in [
            ("累计请求", "total_requests", "", INK),
            ("活跃流", "active_streams", "", INK),
            ("首句延迟", "avg_first_summary_latency_ms", " ms", MINT),
            ("压缩比", "avg_compression_ratio", "×", SKY),
        ]
        .into_iter()
        .enumerate()
        {
            let step = self.w / columns;
            let x = pad + i as u16 % columns * step;
            let yy = y + i as u16 / columns * 3;
            self.label(x, yy, step - 1, label, QUIET);
            let val = if a.status[k].is_null() {
                "—".into()
            } else {
                format!("{}{unit}", selected(&a.status, k))
            };
            self.paint(
                Rect::new(x, yy + 1, step - 1, 1),
                val,
                Style::new().fg(col).bold(),
            );
        }
        y += if columns == 2 { 6 } else { 3 };
        let h = if small { 9 } else { 13 };
        self.panel(0, y, w, h);
        self.title(pad, y + 1, 12, "当前配置");
        self.btn(w - pad - 12, y + 1, "模型设置 →", Tab(1), SKY);
        let step = if small { 1 } else { 2 };
        for (i, (label, k)) in [
            ("代理模式", "summarizer_mode"),
            ("播报风格", "summary_style"),
            ("摘要模型", "summarizer_model"),
            ("上游密钥", "active_profile"),
        ]
        .iter()
        .enumerate()
        {
            let yy = y + 2 + step * i as u16 + u16::from(!small);
            let gap = if small { 9 } else { 11 };
            self.label(pad, yy, gap, *label, QUIET);
            let mut content = localized(text(cfg, k)).to_owned();
            let missing = i == 3 && a.status["key_ready"] != true;
            if missing {
                content.push_str(" · 未配置")
            }
            self.label(
                pad + gap,
                yy,
                w - 2 * pad - gap - if i < 2 { 10 } else { 0 },
                content,
                if missing { GOLD } else { INK },
            );
            if i < 2 {
                self.btn(
                    w - pad - 10,
                    yy,
                    if i == 0 {
                        "切换模式"
                    } else {
                        "切换风格"
                    },
                    Btn(if i == 0 { "mode" } else { "style" }),
                    SKY,
                );
            }
        }
        self.btn(pad, y + h - 2, "测试摘要器", Btn("test"), MINT);
        self.btn(pad + 13, y + h - 2, "管理密钥", Tab(2), INK);
        if self.stack {
            y += h + 1
        }
        self.panel(right, y, w, h);
        let x = right + pad;
        self.title(x, y + 1, 12, "最近轨迹");
        self.btn(right + w - pad - 12, y + 1, "查看全部 →", Tab(3), SKY);
        if a.traces.is_empty() {
            let msg = if !a.traces_ok {
                "轨迹暂时不可用，将自动重试。"
            } else if a.status["key_ready"] != true {
                "请先在「密钥」中配置上游密钥。"
            } else {
                "从 OpenCode 或 Claude Code 发起请求后，这里会显示模型和首句延迟。"
            };
            self.paragraphs(x, y + 3, w - 2 * pad, msg, QUIET);
        } else {
            let off = if small { 2 } else { 3 };
            self.label(x, y + off, 9, "首句延迟", QUIET);
            let len = w - 2 * pad - 10;
            self.label(x + 10, y + off, len, trend(&a.traces, len as usize), MINT);
            for (i, t) in a.traces.iter().take(if small { 4 } else { 7 }).enumerate() {
                let yy = y + off + 2 + i as u16;
                self.label(x, yy, 8, time(text(t, "timestamp")), QUIET);
                self.label(x + 9, yy, w - 2 * pad - 16, value(t, "model"), INK);
                self.label(
                    right + w - pad - 7,
                    yy,
                    7,
                    format!("{:>7}", latency(t)),
                    SKY,
                );
            }
        }
        y += h + 1;
        if !text(&a.status, "last_error").is_empty() {
            y = self.paragraphs(
                pad,
                y,
                self.w - 4,
                &format!("最近异常  {}", text(&a.status, "last_error")),
                RED,
            ) + 1
        }
        self.title(pad, y, 22, "运行详情与缓存");
        y += 2;
        let prof = &cfg["active_profile_detail"];
        for (k, v) in [
            (
                "思考模型",
                format!(
                    "{}  ·  {}  ·  强度 {}",
                    text(cfg, "thinking_model"),
                    if cfg["thinking_model_override"] == true {
                        "强制指定"
                    } else {
                        "跟随客户端"
                    },
                    localized(text(cfg, "reasoning_effort_override"))
                ),
            ),
            (
                "最近请求",
                format!(
                    "{}  {}",
                    a.status["last_request_at"]
                        .as_f64()
                        .filter(|v| *v > 0.)
                        .and_then(|v| DateTime::from_timestamp(v as i64, 0))
                        .map(|v| v.with_timezone(&Local).format("%H:%M:%S").to_string())
                        .unwrap_or_default(),
                    value(&a.status, "last_model")
                ),
            ),
            (
                "缓存",
                format!(
                    "{} 条  ·  命中 {}  ·  未命中 {}",
                    value(&a.status, "shadow_cache_size"),
                    value(&a.status, "shadow_hits"),
                    value(&a.status, "shadow_misses")
                ),
            ),
            ("上游地址", value(prof, "openai_base_url")),
            ("上游密钥", value(prof, "api_key_masked")),
            ("摘要后端", value(cfg, "summarizer_base_url")),
        ] {
            self.label(pad, y, 11, k, QUIET);
            y = self.paragraphs(pad + 11, y, self.w - 15, &v, INK)
        }
        y
    }

    fn models(&mut self) -> u16 {
        let (w, right) = self.pair();
        let pad = if self.small { 1 } else { 2 };
        let inner = w - pad * 2;
        let h = if self.small { 16 } else { 19 };
        let top = h - 12;
        self.panel(0, 0, w, h);
        self.title(
            pad,
            1,
            inner,
            if self.a.dirty {
                "摘要与播报  ·  未保存"
            } else {
                "摘要与播报"
            },
        );
        let mut x = pad;
        for (label, id) in [("本地 1B", "1B"), ("本地 2B", "2B"), ("hy4-flash", "hy4")] {
            x += self.btn(x, if self.small { 2 } else { 3 }, label, Btn(id), INK);
        }
        self.label(
            pad,
            top - 1 - u16::from(!self.small),
            inner,
            "选择预设后，保存才会生效。",
            QUIET,
        );
        for (i, (key, label)) in [
            ("summarizer_mode", "代理模式"),
            ("summary_style", "播报风格"),
            ("summarizer_model", "摘要模型"),
            ("summarizer_base_url", "服务地址"),
            ("chunk_soft_chars", "分段字符数"),
            ("final_flush_timeout_sec", "收尾秒数"),
        ]
        .iter()
        .enumerate()
        {
            self.field(pad, top + 2 * i as u16, inner, key, label)
        }
        let y = if self.stack { h + 1 } else { 0 };
        self.panel(right, y, w, h);
        let x = right + pad;
        self.title(x, y + 1, inner, "上游思考模型");
        for (i, (key, label)) in [
            ("thinking_model", "模型名称"),
            ("thinking_model_override", "模型选择"),
            ("reasoning_effort_override", "思考强度"),
        ]
        .iter()
        .enumerate()
        {
            self.field(x, y + 3 + 2 * i as u16, inner, key, label);
        }
        self.title(x, y + h - 8, inner, "OpenCode 模型同步");
        self.field(x, y + h - 6, inner, "sync_models", "模型列表");
        self.label(x, y + h - 4, inner, "英文逗号分隔，含思考强度选项。", QUIET);
        self.btn(x, y + h - 2, "获取模型", Btn("fetch"), INK);
        self.btn(x + 11, y + h - 2, "同步到 OpenCode", Btn("sync"), INK);
        let row = y + h + 1;
        self.btn(pad, row, "保存并立即应用", Btn("save"), MINT);
        self.btn(pad + 17, row, "恢复当前配置", Btn("reset"), INK);
        if !self.a.models.is_empty() {
            self.paragraphs(pad, row + 2, self.w - 4, &self.a.models, SKY)
        } else {
            row + 1
        }
    }
    fn keys(&mut self) -> u16 {
        let a = self.a;
        let (w, right) = self.pair();
        let profiles = list(a.cfg(), "profiles");
        let h = 8 + profiles.len().min(1000) as u16;
        self.panel(0, 0, w, h);
        self.title(2, 1, w - 4, "密钥列表");
        self.label(
            2,
            3,
            w - 4,
            if a.online() {
                "点击一行编辑，密钥留空可保留。"
            } else {
                "启动代理后可读取和保存密钥。"
            },
            QUIET,
        );
        for (i, p) in profiles.iter().take(1000).enumerate() {
            let active = p["name"] == a.cfg()["active_profile"];
            let selected = a.editing_profile && p["name"] == a.profile["name"];
            let state = if active { "● 启用" } else { "○ 备用" };
            let name = fit(text(p, "name"), (w - 12) / 2);
            let s = format!(" {state}  {name}  {}", text(p, "api_key_masked"));
            self.control(
                Rect::new(2, 5 + i as u16, w - 4, 1),
                s,
                Action::Profile(i),
                Style::new()
                    .bg(if selected { TINT } else { PANEL })
                    .fg(if active { MINT } else { INK }),
            );
        }
        if a.editing_profile {
            self.btn(2, h - 2, "启用所选", Btn("activate"), INK);
            if profiles.len() > 1 {
                self.btn(13, h - 2, "删除所选", Btn("delete"), RED);
            }
        }
        let y = if self.stack { h + 1 } else { 0 };
        let x = right + 2;
        self.panel(right, y, w, 17);
        self.title(
            x,
            y + 1,
            w - 14,
            if a.editing_profile {
                "编辑密钥"
            } else {
                "新增密钥"
            },
        );
        self.btn(right + w - 10, y + 1, "+ 新增", Btn("new"), SKY);
        for (i, (key, label)) in [
            ("name", "配置名称"),
            ("api_key", "密钥"),
            ("openai_base_url", "OpenAI"),
            ("anthropic_base_url", "Anthropic"),
            ("session_id", "会话标识"),
        ]
        .iter()
        .enumerate()
        {
            self.field(x, y + 3 + 2 * i as u16, w - 4, key, label);
        }
        self.label(x, y + 13, w - 4, "可填 from-claude-settings", QUIET);
        self.btn(x, y + 15, "保存并启用", Btn("save-active"), MINT);
        self.btn(x + 13, y + 15, "仅保存", Btn("save-profile"), INK);
        h.max(y + 17)
    }
    fn traces(&mut self) -> u16 {
        let a = self.a;
        self.title(1, 0, self.w - 1, "请求轨迹");
        if a.traces.is_empty() {
            self.label(
                1,
                2,
                self.w - 1,
                if a.online() {
                    "等待客户端发起请求…"
                } else {
                    "代理离线，暂无轨迹。"
                },
                QUIET,
            );
            return 4;
        }
        let note = format!("最近 {} 条  ·  本地时间  ·  ↑ ↓ 切换", a.traces.len());
        self.label(1, 1, self.w - 1, note, QUIET);
        let n = a.traces.len().min(if self.small { 5 } else { 10 });
        let start = (a.trace / n) * n;
        let wide = self.w >= 74;
        let gap = if wide { self.w - 54 } else { self.w - 19 };
        for i in 0..=n {
            let idx = start + i.saturating_sub(1);
            let header = i == 0;
            if idx >= a.traces.len() {
                break;
            }
            let t = &a.traces[idx];
            let y = 3 + i as u16;
            let r = Rect::new(0, y, self.w, 1);
            if !header {
                self.buttons.push((r, Action::Trace(idx)))
            }
            let active = !header && idx == a.trace;
            let bg = if header {
                RAISED
            } else if active {
                TINT
            } else if i % 2 == 0 {
                PANEL
            } else {
                BASE
            };
            self.paint(r, "", Style::new().bg(bg));
            let color = if header {
                QUIET
            } else if active {
                MINT
            } else {
                INK
            };
            self.label(
                1,
                y,
                8,
                if header {
                    "时间".into()
                } else {
                    time(text(t, "timestamp"))
                },
                color,
            );
            self.label(
                11,
                y,
                gap - 1,
                if header { "模型" } else { text(t, "model") },
                color,
            );
            let x = 11 + gap;
            self.label(
                x,
                y,
                8,
                if header { "首句".into() } else { latency(t) },
                color,
            );
            if wide {
                let raw = t["raw_chars"].as_u64().unwrap_or_default();
                let sum = t["summary_chars"].as_u64().unwrap_or_default();
                self.label(
                    x + 9,
                    y,
                    14,
                    if header {
                        "原文/摘要".into()
                    } else {
                        format!("{raw}/{sum}")
                    },
                    color,
                );
                self.label(
                    x + 24,
                    y,
                    8,
                    if header {
                        "压缩比".into()
                    } else if sum == 0 {
                        "—".into()
                    } else {
                        format!("{:.1}×", raw as f64 / sum as f64)
                    },
                    color,
                );
                self.label(
                    x + 33,
                    y,
                    10,
                    if header {
                        "摘要/跳过".into()
                    } else {
                        format!(
                            "{}/{}",
                            value(t, "chunks_summarized"),
                            value(t, "chunks_skipped")
                        )
                    },
                    color,
                );
            }
        }
        let mut y = n as u16 + 4;
        self.btn(0, y, "上一条", Btn("prev"), SKY);
        self.label(
            10,
            y,
            12,
            format!("{} / {}", a.trace + 1, a.traces.len()),
            QUIET,
        );
        self.btn(23, y, "下一条", Btn("next"), SKY);
        y += 2;
        let (w, right) = self.pair();
        let t = &a.traces[a.trace];
        let mut bottom = y;
        for (x, key, name, count, col) in [
            (0, "emitted_summary", "播报摘要", "summary_chars", MINT),
            (right, "raw_thinking", "原始思考", "raw_chars", SKY),
        ] {
            let body = text(t, key);
            let mut preview = body.chars().take(3000).collect::<String>();
            if preview.len() < body.len() {
                preview.push_str("\n… 仅显示前 3000 字符")
            }
            if preview.is_empty() {
                preview = "—".into()
            }
            let lines = textwrap::wrap(&preview, (w - 4) as usize);
            let h = lines.len() as u16 + 4;
            self.panel(x, y, w, h);
            self.label(
                x + 2,
                y + 1,
                w - 4,
                format!("{name}  ·  {} 字符", value(t, count)),
                col,
            );
            for (i, line) in lines.iter().enumerate() {
                self.label(x + 2, y + 3 + i as u16, w - 4, line.to_string(), INK)
            }
            bottom = bottom.max(y + h);
            if self.stack {
                y = bottom + 1
            }
        }
        bottom
    }
}
fn put(b: &mut Buffer, x: u16, y: u16, w: u16, s: &str, style: Style) {
    if w == 0 || y >= b.area.height || x >= b.area.width {
        return;
    }
    b.set_stringn(x, y, fit(s, w), w as usize, style);
}
pub fn render(f: &mut Frame, a: &App) -> Layout {
    let area = f.area();
    let (w, h) = (area.width, area.height);
    let b = f.buffer_mut();
    b.set_style(area, Style::new().bg(BASE).fg(INK));
    let mut layout = Layout::default();
    if w < 40 || h < 12 {
        put(b, 0, 0, w, "请将窗口放大至 40 × 12", Style::new().fg(GOLD));
        return layout;
    }
    let small = w < 96 || h < 30;
    let pad = if small { 1 } else { 2 };
    let top = if small { 4 } else { 6 };
    let mast = if small { 0 } else { 1 };
    put(
        b,
        pad,
        mast,
        16,
        "▂▄▆  CoT Proxy",
        Style::new().fg(MINT).bold(),
    );
    let state = if !a.checked {
        "检查中"
    } else if a.online() {
        "● 代理在线"
    } else {
        "○ 代理离线"
    };
    put(
        b,
        w - if w < 60 { 13 } else { 24 },
        mast,
        12,
        state,
        Style::new().fg(if a.online() { MINT } else { GOLD }),
    );
    if w >= 60 {
        put(
            b,
            w - 10,
            mast,
            8,
            &Local::now().format("%H:%M:%S").to_string(),
            Style::new().fg(QUIET),
        )
    }
    let tabs = if w < 56 {
        ["总览", "模型", "密钥", "轨迹"]
    } else {
        ["总览", "模型与播报", "密钥", "请求轨迹"]
    };
    let mut x = pad;
    let tab_y = mast + 2;
    put(
        b,
        pad,
        tab_y + 1,
        w - pad * 2,
        &"━".repeat((w - pad * 2) as usize),
        Style::new().fg(RAISED),
    );
    for (i, t) in tabs.iter().enumerate() {
        let label = if w < 56 {
            format!(" {} {} ", i + 1, t)
        } else if small {
            format!(" {}  {} ", i + 1, t)
        } else {
            format!("   {}  {}   ", i + 1, t)
        };
        let len = width(&label);
        let r = Rect::new(x, tab_y, len, 1);
        layout.hits.push((r, Tab(i)));
        let style = if a.tab == i {
            put(
                b,
                x,
                tab_y + 1,
                len,
                &"━".repeat(len as usize),
                Style::new().fg(MINT),
            );
            Style::new().fg(MINT).bg(TINT).bold()
        } else {
            Style::new().fg(QUIET)
        };
        put(b, x, tab_y, len, &label, style);
        x += len;
    }
    let mut page = Page {
        a,
        ops: vec![],
        buttons: vec![],
        w: w - 2 * pad,
        small,
        stack: w < 76,
    };
    let len = match a.tab {
        0 => page.overview(),
        1 => page.models(),
        2 => page.keys(),
        _ => page.traces(),
    };
    let footer = if a.editor.is_some() || a.confirm.is_some() {
        2
    } else {
        1 + textwrap::wrap(&a.message, (w - 4) as usize)
            .len()
            .clamp(1, 4) as u16
    };
    let height = h - top - footer;
    layout.height = height;
    layout.max = len.saturating_sub(height);
    let scroll = a.scroll.min(layout.max);
    for Paint { r, s, style } in page.ops {
        if r.bottom() <= scroll || r.y >= scroll + height {
            continue;
        }
        let y = top + r.y.saturating_sub(scroll);
        let rect = Rect::new(
            pad + r.x,
            y,
            r.width,
            top + r.bottom().min(scroll + height) - scroll - y,
        );
        b.set_style(rect, style);
        if !s.is_empty() {
            put(b, rect.x, y, rect.width, &s, style)
        }
    }
    for (r, action) in page.buttons {
        layout.order.push((r.y, action));
        if r.y >= scroll && r.y < scroll + height {
            layout
                .hits
                .push((Rect::new(pad + r.x, top + r.y - scroll, r.width, 1), action))
        }
    }
    if let Some(offset) =
        (u32::from(height - 1) * u32::from(scroll)).checked_div(u32::from(layout.max))
    {
        let y = top + offset as u16;
        put(b, w - 1, y, 1, "┃", Style::new().fg(SKY))
    }
    b.set_style(
        Rect::new(0, h - footer, w, footer - 1),
        Style::new().bg(TINT),
    );
    b.set_style(Rect::new(0, h - 1, w, 1), Style::new().bg(PANEL).fg(QUIET));
    if let Some(e) = &a.editor {
        let mut left = 0;
        let chars = if e.key == "api_key" {
            vec!['•'; e.chars.len()]
        } else {
            e.chars.clone()
        };
        let mut cursor = chars[..e.pos]
            .iter()
            .map(|c| c.width().unwrap_or(0))
            .sum::<usize>();
        while cursor >= (w - 4) as usize {
            cursor -= chars[left].width().unwrap_or(0);
            left += 1
        }
        put(
            b,
            2,
            h - 2,
            w - 3,
            &chars[left..].iter().collect::<String>(),
            Style::new().fg(INK),
        );
        put(
            b,
            1,
            h - 1,
            w - 2,
            "Enter 填入   Esc 取消   Ctrl+U 清空",
            Style::new().fg(SKY),
        );
        f.set_cursor_position((2 + cursor as u16, h - 2));
    } else if let Some(id) = a.confirm {
        let title = match id {
            "proxy" => "停止本地代理？".into(),
            "engine" => "停止本地引擎？".into(),
            _ => format!("删除密钥配置「{}」？", text(&a.profile, "name")),
        };
        put(b, 2, h - 2, w - 4, &title, Style::new().fg(RED).bold());
        for (x, s, act) in [
            (1, " Enter 确认 ", Btn(id)),
            (16, " Esc 取消 ", Btn("cancel")),
        ] {
            put(b, x, h - 1, width(s), s, Style::new().fg(INK).bg(RAISED));
            layout.hits.push((Rect::new(x, h - 1, width(s), 1), act))
        }
    } else {
        for (i, s) in textwrap::wrap(&a.message, (w - 4) as usize)
            .iter()
            .take(4)
            .enumerate()
        {
            put(
                b,
                2,
                h - footer + i as u16,
                w - 4,
                s,
                Style::new().fg(if a.error { RED } else { SKY }),
            )
        }
        let mut x = 1;
        for (s, act) in [
            (" R 刷新 ", Btn("refresh")),
            (" Q 退出 ", Btn("quit")),
            (" T 测试摘要 ", Btn("test")),
            (" S 启动代理 ", Btn("proxy")),
            (" L 启动引擎 ", Btn("engine")),
        ] {
            if x + width(s) >= w
                || act == Btn("proxy") && a.online()
                || act == Btn("engine") && a.engine.is_some()
                || act == Btn("test") && !a.online()
            {
                continue;
            }
            put(b, x, h - 1, width(s), s, Style::default());
            layout.hits.push((Rect::new(x, h - 1, width(s), 1), act));
            x += width(s) + 1;
        }
        if x + 22 < w {
            put(
                b,
                w - 22,
                h - 1,
                21,
                "Tab 选择   2 秒刷新",
                Style::new().fg(QUIET),
            )
        }
    }
    layout
}
