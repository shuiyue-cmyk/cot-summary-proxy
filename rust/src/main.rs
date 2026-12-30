mod client;
mod view;

use anyhow::{Result, bail};
use client::{Job, Reply, Service};
use cot_proxy_native::*;
use crossterm::{
    event::{
        self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
        Event, KeyCode as Key, KeyModifiers as Mod, MouseButton, MouseEventKind,
    },
    execute,
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{Terminal, backend::CrosstermBackend};
use reqwest::Method;
use serde_json::{Value as V, json};
use std::{
    io::{self, IsTerminal},
    sync::mpsc::Sender,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Tab(usize),
    Button(&'static str),
    Field(&'static str),
    Profile(usize),
    Trace(usize),
}
struct Editor {
    key: &'static str,
    chars: Vec<char>,
    pos: usize,
}
impl Editor {
    fn insert(&mut self, s: &str) {
        let text: Vec<_> = s.chars().filter(|ch| !ch.is_control()).collect();
        let n = text.len();
        self.chars.splice(self.pos..self.pos, text);
        self.pos += n;
    }
}
fn empty_profile() -> V {
    json!({"name":"","api_key":"","openai_base_url":OPENAI,"anthropic_base_url":ANTHROPIC,"session_id":SESSION})
}
fn selected(v: &V, k: &str) -> String {
    match &v[k] {
        V::String(s) => s.clone(),
        V::Null => String::new(),
        other => other.to_string(),
    }
}
fn options(key: &str) -> &'static [&'static str] {
    match key {
        "summary_style" => &STYLES,
        "summarizer_mode" => &MODES,
        "reasoning_effort_override" => &EFFORTS,
        _ => &[],
    }
}
fn localized(s: &str) -> &str {
    match s {
        "llm" => "实时摘要",
        "passthrough" => "原文透传",
        "mock" => "模拟调试",
        "zh_hybrid" => "标题与短句",
        "zh_wozai" => "中文短句",
        "zh_outline" => "仅标题",
        "en_im" => "英文短句",
        "off" => "关闭思考",
        "auto" => "跟随客户端",
        _ => s,
    }
}
fn cycle(k: &str, v: &str) -> &'static str {
    let values = options(k);
    values[values
        .iter()
        .position(|s| *s == v)
        .map_or(0, |i| (i + 1) % values.len())]
}
struct App {
    tx: Sender<Job>,
    tab: usize,
    scroll: u16,
    focus: Option<Action>,
    status: V,
    checked: bool,
    engine: Option<String>,
    engine_size: &'static str,
    traces: Vec<V>,
    trace: usize,
    traces_ok: bool,
    form: V,
    dirty: bool,
    profile: V,
    editing_profile: bool,
    models: String,
    message: String,
    error: bool,
    busy: bool,
    editor: Option<Editor>,
    confirm: Option<&'static str>,
    quit: bool,
}
impl App {
    fn new(tx: Sender<Job>) -> Self {
        let mut form = defaults();
        // The engine can be started before the proxy. Never load profile keys into the form.
        let state = std::path::PathBuf::from(setting("STATE_FILE", "proxy_state.json"));
        if let Ok(saved) = read_json(&state) {
            for k in [
                "summarizer_model",
                "summarizer_base_url",
                "summary_style",
                "summarizer_mode",
                "chunk_soft_chars",
                "final_flush_timeout_sec",
            ] {
                if !saved[k].is_null() {
                    form[k] = saved[k].clone();
                }
            }
        }
        let engine_size = client::model_size(text(&form, "summarizer_model"));
        form["sync_models"] = json!("");
        Self {
            tx,
            tab: 0,
            scroll: 0,
            focus: None,
            status: V::Null,
            checked: false,
            engine: None,
            engine_size,
            traces: vec![],
            trace: 0,
            traces_ok: false,
            form,
            dirty: false,
            profile: empty_profile(),
            editing_profile: false,
            models: String::new(),
            message: "正在检查本地服务…".into(),
            error: false,
            busy: false,
            editor: None,
            confirm: None,
            quit: false,
        }
    }
    fn online(&self) -> bool {
        !self.status.is_null()
    }
    fn cfg(&self) -> &V {
        &self.status["config"]
    }
    fn note(&mut self, s: impl Into<String>) {
        self.message = s.into();
        self.error = false
    }
    fn reset(&mut self) {
        if self.online() {
            let ids = self.form["sync_models"].clone();
            self.form = self.cfg().clone();
            self.form["sync_models"] = ids;
            self.dirty = false;
        }
    }
    fn reply(&mut self, r: Reply) {
        match r {
            Reply::Status {
                status,
                engine,
                traces,
            } => {
                if !self.checked && !self.busy {
                    self.note("点击标签或按数字 1–4 切换页面。")
                }
                self.status = status;
                if self.online() {
                    self.engine_size = client::model_size(text(self.cfg(), "summarizer_model"));
                }
                self.engine = engine;
                self.checked = true;
                if !self.dirty && self.editor.is_none() && self.form != self.status["config"] {
                    self.reset()
                }
                self.traces_ok = traces.is_some();
                let incoming = traces.unwrap_or_default();
                if self.traces != incoming {
                    self.trace = self
                        .traces
                        .get(self.trace)
                        .and_then(|v| incoming.iter().position(|t| t == v))
                        .unwrap_or(0);
                    if matches!(self.focus, Some(Action::Trace(_))) {
                        self.focus = Some(Action::Trace(self.trace))
                    }
                    self.traces = incoming;
                }
            }
            Reply::Done(action, result) => {
                self.busy = false;
                let data = match result {
                    Ok(d) => d,
                    Err(e) => {
                        self.note(format!("{e:#}"));
                        self.error = true;
                        return;
                    }
                };
                match action {
                    "service" => self.note(data.as_str().unwrap_or("操作完成")),
                    "test" => self.note(format!(
                        "{} ms  ·  {}  ·  {}",
                        selected(&data, "latency_ms"),
                        text(&data, "summarizer_model"),
                        if text(&data, "output").is_empty() {
                            "未收到摘要，请检查摘要后端"
                        } else {
                            text(&data, "output")
                        }
                    )),
                    "fetch" => {
                        self.models = list(&data, "models")
                            .iter()
                            .map(|m| text(m, "id"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        self.note(format!(
                            "已获取 {} 个可用模型。",
                            list(&data, "models").len()
                        ))
                    }
                    "sync" => self.note(format!(
                        "已同步 {} 个模型，重启 OpenCode 生效。",
                        list(&data, "models").len()
                    )),
                    _ => {
                        self.status["config"] = data;
                        self.engine_size = client::model_size(text(self.cfg(), "summarizer_model"));
                        if matches!(action, "mode" | "style") {
                            let k = if action == "mode" {
                                "summarizer_mode"
                            } else {
                                "summary_style"
                            };
                            self.form[k] = self.cfg()[k].clone()
                        }
                        if action == "save" {
                            self.reset()
                        }
                        if action == "delete" {
                            self.profile = empty_profile();
                            self.editing_profile = false
                        }
                        if action == "profile" {
                            self.profile["api_key"] = json!("");
                            self.editing_profile = true
                        }
                        self.note(match action {
                            "delete" => "已删除密钥配置。",
                            "profile" => "密钥配置已保存。",
                            "activate" => "已切换上游密钥。",
                            _ => "设置已保存，立即生效。",
                        })
                    }
                }
            }
        }
    }
    fn submit(&mut self, job: Job) -> Result<()> {
        if self.busy {
            bail!("上一项操作还在进行中。")
        }
        self.tx.send(job)?;
        self.busy = true;
        self.note("正在处理…");
        Ok(())
    }
    fn api(&mut self, act: &'static str, method: Method, path: &str, body: V) -> Result<()> {
        if !self.online() {
            bail!("请先启动本地代理。")
        }
        self.submit(Job::Api(act, method, path.into(), body))
    }
    fn save(&mut self) -> Result<()> {
        let mut patch = json!({});
        for key in [
            "thinking_model",
            "thinking_model_override",
            "reasoning_effort_override",
            "summary_style",
            "summarizer_mode",
            "summarizer_model",
            "summarizer_base_url",
            "chunk_soft_chars",
            "final_flush_timeout_sec",
        ] {
            patch[key] = self.form[key].clone();
        }
        let soft = selected(&patch, "chunk_soft_chars")
            .parse::<u64>()
            .unwrap_or(0);
        let flush = selected(&patch, "final_flush_timeout_sec")
            .parse::<f64>()
            .unwrap_or(0.);
        if soft < 40 || !(0.2..=3600.).contains(&flush) {
            bail!("分段至少 40 字符，收尾时间为 0.2 至 3600 秒。")
        }
        patch["chunk_soft_chars"] = json!(soft);
        patch["final_flush_timeout_sec"] = json!(flush);
        if patch["summarizer_base_url"] != self.cfg()["summarizer_base_url"] {
            let url = reqwest::Url::parse(text(&patch, "summarizer_base_url"))?;
            let local = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
            patch["summarizer_api_key"] = json!(if local { "local" } else { "inherit" });
            patch["summarizer_disable_thinking"] = json!(local);
            patch["summarizer_reasoning_effort"] = json!(if local { "" } else { "none" });
        }
        self.api("save", Method::POST, "config", patch)
    }
    fn activate(&mut self, action: Action) -> Result<()> {
        match action {
            Action::Tab(i) => {
                self.tab = i;
                self.focus = None;
                self.scroll = 0;
            }
            Action::Trace(i) => self.trace = i,
            Action::Profile(i) => {
                if let Some(p) = list(self.cfg(), "profiles").get(i) {
                    self.profile = p.clone();
                    self.profile["api_key"] = json!("");
                    self.editing_profile = true;
                    self.note("已选中配置，密钥留空可保留原值。")
                }
            }
            Action::Field(k) => {
                if self.busy {
                    bail!("等待操作完成后再编辑。")
                }
                if !options(k).is_empty() {
                    self.form[k] = json!(cycle(k, text(&self.form, k)));
                    self.dirty = true;
                    self.note("再次点击可切换选项，保存后生效。")
                } else if k == "thinking_model_override" {
                    self.form[k] = json!(self.form[k] != true);
                    self.dirty = true
                } else {
                    let chars: Vec<char> = selected(
                        if self.tab == 2 {
                            &self.profile
                        } else {
                            &self.form
                        },
                        k,
                    )
                    .chars()
                    .collect();
                    self.editor = Some(Editor {
                        key: k,
                        pos: chars.len(),
                        chars,
                    });
                }
            }
            Action::Button(id) => match id {
                "quit" => self.quit = true,
                "refresh" => {
                    self.tx.send(Job::Refresh)?;
                    self.note("已请求刷新。")
                }
                "proxy" | "engine" => {
                    if !self.checked {
                        bail!("正在检查服务状态。")
                    }
                    let proxy = id == "proxy";
                    let running = if proxy {
                        self.online()
                    } else {
                        self.engine.is_some()
                    };
                    if running && self.confirm != Some(id) {
                        self.confirm = Some(id);
                        return Ok(());
                    }
                    self.submit(Job::Service(
                        if proxy {
                            Service::Proxy
                        } else {
                            Service::Local(self.engine_size)
                        },
                        !running,
                    ))?
                }
                "mode" | "style" => {
                    let k = if id == "mode" {
                        "summarizer_mode"
                    } else {
                        "summary_style"
                    };
                    let val = if id == "mode" {
                        if self.cfg()[k] == "llm" {
                            "passthrough"
                        } else {
                            "llm"
                        }
                    } else {
                        cycle(k, text(self.cfg(), k))
                    };
                    self.api(id, Method::POST, "config", json!({(k):val}))?
                }
                "test" => self.api(id, Method::POST, "test", json!({}))?,
                "1B" | "2B" => {
                    self.form["summarizer_model"] =
                        json!(format!("minicpm5-{}-cot-summary", id.to_lowercase()));
                    self.form["summarizer_base_url"] = json!(format!("{}/v1", local()));
                    self.form["chunk_soft_chars"] = json!(360);
                    self.form["final_flush_timeout_sec"] =
                        json!(if id == "2B" { 1.0 } else { 0.8 });
                    self.form["summary_style"] = json!("zh_hybrid");
                    self.form["summarizer_mode"] = json!("llm");
                    self.dirty = true;
                    self.note(if !client::model_path(id).is_file() {
                        "已填入预设，未检测到对应的本地模型文件。"
                    } else {
                        "已填入预设，保存后生效。"
                    })
                }
                "save" => self.save()?,
                "reset" => {
                    if !self.online() {
                        bail!("请先启动代理。")
                    }
                    self.reset();
                    self.note("已恢复当前配置。")
                }
                "fetch" => self.api(id, Method::GET, "models", V::Null)?,
                "sync" => {
                    let ids: Vec<_> = text(&self.form, "sync_models")
                        .split([',', '，'])
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    if ids.is_empty() {
                        bail!("请先填写需要同步的模型名。")
                    }
                    self.api(id, Method::POST, "sync-opencode", json!({"models":ids}))?
                }
                "new" => {
                    self.profile = empty_profile();
                    self.editing_profile = false;
                }
                "save-profile" | "save-active" => {
                    if text(&self.profile, "name").trim().is_empty() {
                        bail!("请填写配置名称。")
                    }
                    let mut p = self.profile.clone();
                    p["activate"] = json!(id == "save-active");
                    self.api("profile", Method::POST, "profiles", p)?
                }
                "activate" | "delete" => {
                    if !self.editing_profile {
                        bail!("请先选择密钥配置。")
                    }
                    let name = urlencoding::encode(text(&self.profile, "name"));
                    if id == "delete" {
                        if self.confirm != Some(id) {
                            self.confirm = Some(id);
                            return Ok(());
                        }
                        self.api(id, Method::DELETE, &format!("profiles/{name}"), V::Null)?
                    } else {
                        self.api(
                            id,
                            Method::POST,
                            &format!("profiles/{name}/activate"),
                            V::Null,
                        )?
                    }
                }
                _ => {}
            },
        }
        Ok(())
    }
    fn edit(&mut self, event: Event) {
        let mut e = self.editor.take().unwrap();
        match event {
            Event::Paste(s) => e.insert(&s),
            Event::Key(k) => match k.code {
                Key::Esc => return,
                Key::Enter => {
                    let v = e.chars.into_iter().collect::<String>();
                    if self.tab == 2 {
                        if e.key == "name" && self.profile["name"] != v.trim() {
                            self.editing_profile = false
                        }
                        self.profile[e.key] = json!(v.trim());
                    } else {
                        self.form[e.key] = json!(v.trim());
                        if e.key != "sync_models" {
                            self.dirty = true
                        }
                    }
                    self.note("已填入，点击保存后生效。");
                    return;
                }
                Key::Char('u' | 'a') if k.modifiers.contains(Mod::CONTROL) => {
                    e.chars.clear();
                    e.pos = 0;
                }
                Key::Char(c) if !k.modifiers.contains(Mod::CONTROL) => {
                    e.chars.insert(e.pos, c);
                    e.pos += 1;
                }
                Key::Left => e.pos = e.pos.saturating_sub(1),
                Key::Right => e.pos = (e.pos + 1).min(e.chars.len()),
                Key::Home => e.pos = 0,
                Key::End => e.pos = e.chars.len(),
                Key::Backspace if e.pos > 0 => {
                    e.pos -= 1;
                    e.chars.remove(e.pos);
                }
                Key::Delete if e.pos < e.chars.len() => {
                    e.chars.remove(e.pos);
                }
                _ => {}
            },
            _ => {}
        }
        self.editor = Some(e);
    }
}

impl App {
    fn run_action(&mut self, action: Action) {
        if action == Action::Button("prev") || action == Action::Button("next") {
            self.trace = if action == Action::Button("prev") {
                self.trace.saturating_sub(1)
            } else {
                (self.trace + 1).min(self.traces.len().saturating_sub(1))
            };
            self.scroll = 0;
            self.focus = None;
            return;
        }
        if let Err(e) = self.activate(action) {
            self.note(format!("{e:#}"));
            self.error = true
        }
    }
    fn handle(&mut self, ev: Event, ui: &view::Layout) {
        if let Event::Key(k) = ev {
            if k.kind == event::KeyEventKind::Release {
                return;
            }
            if k.modifiers.contains(Mod::CONTROL) && k.code == Key::Char('c') {
                self.quit = true;
                return;
            }
        }
        if self.editor.is_some() {
            self.edit(ev);
            return;
        }
        let hit = |x, y| {
            ui.hits
                .iter()
                .rev()
                .find(|(r, _)| r.contains((x, y).into()))
                .map(|(_, a)| *a)
        };
        if let Some(id) = self.confirm {
            match ev {
                Event::Key(k) if k.code == Key::Enter => self.run_action(Action::Button(id)),
                Event::Key(k) if k.code == Key::Esc => {}
                Event::Mouse(m) if m.kind == MouseEventKind::Down(MouseButton::Left) => {
                    if m.row + 1 == terminal::size().map_or(0, |s| s.1)
                        && hit(m.column, m.row) == Some(Action::Button(id))
                    {
                        self.run_action(Action::Button(id))
                    }
                }
                _ => return,
            }
            self.confirm = None;
            return;
        }
        let mut step = None;
        let action = match ev {
            Event::Mouse(m) => match m.kind {
                MouseEventKind::Down(MouseButton::Left) => {
                    self.focus = None;
                    hit(m.column, m.row)
                }
                MouseEventKind::ScrollDown => {
                    self.scroll = self.scroll.saturating_add(3).min(ui.max);
                    None
                }
                MouseEventKind::ScrollUp => {
                    self.scroll = self.scroll.saturating_sub(3);
                    None
                }
                _ => None,
            },
            Event::Key(k) => match k.code {
                Key::Char('1'..='4') => {
                    if let Key::Char(n) = k.code {
                        Some(Action::Tab(n as usize - '1' as usize))
                    } else {
                        None
                    }
                }
                Key::Char('q') => Some(Action::Button("quit")),
                Key::Char('r') => Some(Action::Button("refresh")),
                Key::Char('t') => Some(Action::Button("test")),
                Key::Char('s') if k.modifiers.contains(Mod::CONTROL) && self.tab == 1 => {
                    Some(Action::Button("save"))
                }
                Key::Char('s') if !self.online() => Some(Action::Button("proxy")),
                Key::Char('l') if self.engine.is_none() => Some(Action::Button("engine")),
                Key::Esc => {
                    self.focus = None;
                    None
                }
                Key::Left | Key::Right => Some(Action::Tab(
                    (self.tab + if k.code == Key::Right { 1 } else { 3 }) % 4,
                )),
                Key::Enter | Key::Char(' ') => self.focus,
                Key::Up | Key::Down if self.tab == 3 => {
                    Some(Action::Button(if k.code == Key::Down {
                        "next"
                    } else {
                        "prev"
                    }))
                }
                Key::Tab | Key::Down | Key::BackTab | Key::Up => {
                    step = Some(matches!(k.code, Key::Tab | Key::Down));
                    None
                }
                Key::PageDown => {
                    self.scroll = self
                        .scroll
                        .saturating_add(ui.height.saturating_sub(1))
                        .min(ui.max);
                    None
                }
                Key::PageUp => {
                    self.scroll = self.scroll.saturating_sub(ui.height.saturating_sub(1));
                    None
                }
                Key::End => {
                    self.scroll = ui.max;
                    None
                }
                Key::Home => {
                    self.scroll = 0;
                    None
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(next) = step
            && !ui.order.is_empty()
        {
            let n = ui.order.len();
            let current = ui
                .order
                .iter()
                .position(|(_, act)| Some(*act) == self.focus);
            let index = if next {
                current.map_or(0, |i| (i + 1) % n)
            } else {
                current.map_or(n - 1, |i| (i + n - 1) % n)
            };
            let (y, act) = ui.order[index];
            self.focus = Some(act);
            if y < self.scroll {
                self.scroll = y
            } else if y >= self.scroll + ui.height {
                self.scroll = y + 1 - ui.height
            }
        }
        if let Some(a) = action {
            self.run_action(a)
        }
    }
}
struct Restore;
impl Drop for Restore {
    fn drop(&mut self) {
        let _ = execute!(
            io::stdout(),
            DisableMouseCapture,
            DisableBracketedPaste,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        );
        let _ = terminal::disable_raw_mode();
    }
}
fn main() -> Result<()> {
    initialize()?;
    if let Some(command) = std::env::args().nth(1) {
        let (which, start) = match command.as_str() {
            "--start-proxy" => (Service::Proxy, true),
            "--stop-proxy" => (Service::Proxy, false),
            "--start-1b" => (Service::Local("1B"), true),
            "--start-2b" => (Service::Local("2B"), true),
            "--stop-local" => (Service::Local(""), false),
            _ => bail!("请直接运行控制台或指定服务操作。"),
        };
        let reply = client::service(which, start)?;
        println!("{}", reply.as_str().unwrap_or_default());
        return Ok(());
    }
    if !io::stdout().is_terminal() {
        bail!("请在终端中启动控制台")
    }
    let (tx, rx) = client::start()?;
    tx.send(Job::Refresh)?;
    let mut app = App::new(tx);
    terminal::enable_raw_mode()?;
    let _guard = Restore;
    execute!(
        io::stdout(),
        EnterAlternateScreen,
        EnableMouseCapture,
        EnableBracketedPaste
    )?;
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    let mut ui = view::Layout::default();
    let mut dirty = true;
    let mut painted = Instant::now();
    while !app.quit {
        while let Ok(reply) = rx.try_recv() {
            app.reply(reply);
            dirty = true
        }
        if dirty || painted.elapsed() >= Duration::from_secs(1) {
            terminal.draw(|f| ui = view::render(f, &app))?;
            app.scroll = app.scroll.min(ui.max);
            dirty = false;
            painted = Instant::now();
        }
        if event::poll(Duration::from_millis(70))? {
            let ev = event::read()?;
            if !matches!(ev,Event::Mouse(m) if m.kind==MouseEventKind::Moved) {
                app.handle(ev, &ui);
                dirty = true;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
