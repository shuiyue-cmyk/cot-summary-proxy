use super::*;
use chrono::Local;
use ratatui::{
    backend::TestBackend,
    style::{Color, Modifier},
};
use std::sync::mpsc;

fn fixture() -> App {
    let (tx, _) = mpsc::channel();
    let mut app = App::new(tx);
    let mut cfg = defaults();
    cfg["summarizer_model"] = json!("minicpm5-1b-cot-summary");
    cfg["active_profile"] = json!("default");
    cfg["profiles"] = json!([{"name":"default","api_key_masked":"sk-•••••ab"},{"name":"backup","api_key_masked":"sk-•••••cd"}]);
    let traces=[97,86,82,90,98,107,85,94,78,76,87,92,103,82,97,83,79,93,84,89,91,96,90,94,96].into_iter().enumerate().map(|(i,latency)|{
        json!({"timestamp":(Local::now()-chrono::Duration::seconds(i as i64*30)).to_rfc3339(),"model":(["deepseek-v4.1-flash","glm-5.4","kimi-k3.2-flash","minimax-m4"][i%4]),
        "first_summary_latency_ms":latency,"raw_chars":1840+i*15,"summary_chars":59,"chunks_summarized":4,"chunks_skipped":0,
        "emitted_summary":"检查配置\n\n我在核对本地模型的连接设置。","raw_thinking":"Inspect the local model configuration and check which service address is currently in use."})
    }).collect();
    app.reply(Reply::Status{status:json!({"config":cfg,"total_requests":1284,"active_streams":3,"avg_first_summary_latency_ms":89.4,"avg_compression_ratio":32.4,"uptime_sec":9851,"key_ready":true}),engine:Some("minicpm5-1b-cot-summary".into()),traces:Some(traces)});
    app
}
fn draw(app: &App, w: u16, h: u16, tag: &str) -> view::Layout {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    let mut layout = view::Layout::default();
    terminal.draw(|f| layout = view::render(f, app)).unwrap();
    let b = terminal.backend().buffer();
    for (rect, a) in &layout.hits {
        assert!(
            rect.right() <= w && rect.bottom() <= h,
            "{a:?} {rect:?} {w}x{h}"
        );
    }
    if let Ok(dir) = std::env::var("COT_PREVIEW") {
        let color = |c, default: &str| match c {
            Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
            _ => default.into(),
        };
        let mut cells = vec![];
        for y in 0..h {
            let mut x = 0;
            while x < w {
                let cell = &b[(x, y)];
                let n = unicode_width::UnicodeWidthStr::width(cell.symbol()).max(1) as u16;
                cells.push(json!([
                    x,
                    y,
                    cell.symbol(),
                    n,
                    color(cell.fg, "#e3eaf4"),
                    color(cell.bg, "#0c111a"),
                    cell.modifier.contains(Modifier::BOLD)
                ]));
                x += n;
            }
        }
        std::fs::write(
            format!("{dir}/{tag}-{w}.json"),
            json!([w, h, cells]).to_string(),
        )
        .unwrap();
    }
    layout
}
#[test]
fn layouts() {
    for (w, h) in [
        (40, 12),
        (60, 28),
        (76, 24),
        (80, 24),
        (96, 32),
        (112, 34),
        (130, 40),
    ] {
        let mut app = fixture();
        for tab in 0..4 {
            app.tab = tab;
            let ui = draw(&app, w, h, &format!("rust{tab}"));
            assert!(ui.order.len() >= 3);
            app.scroll = ui.max;
            draw(&app, w, h, "end");
            app.scroll = 0;
        }
        app.tab = 0;
        app.reply(Reply::Status {
            status: V::Null,
            engine: None,
            traces: None,
        });
        draw(&app, w, h, "offline");
    }
}
#[test]
fn editing_and_confirmation() {
    let mut a = fixture();
    a.run_action(Action::Tab(1));
    a.run_action(Action::Button("2B"));
    assert_eq!(a.form["summarizer_model"], "minicpm5-2b-cot-summary");
    assert_eq!(a.form["final_flush_timeout_sec"], 2.0);
    assert_ne!(a.cfg()["summarizer_model"], "minicpm5-2b-cot-summary");
    a.run_action(Action::Field("summarizer_model"));
    a.edit(Event::Paste("名字".into()));
    a.edit(Event::Key(event::KeyEvent::new(Key::Enter, Mod::NONE)));
    assert_eq!(a.form["summarizer_model"], "minicpm5-2b-cot-summary名字");
    a.run_action(Action::Button("reset"));
    assert_eq!(a.form["summarizer_model"], a.cfg()["summarizer_model"]);
    a.run_action(Action::Tab(2));
    a.run_action(Action::Profile(0));
    a.run_action(Action::Button("delete"));
    assert_eq!(a.confirm, Some("delete"));
    a.handle(
        Event::Key(event::KeyEvent::new(Key::Esc, Mod::NONE)),
        &view::Layout::default(),
    );
    assert!(a.confirm.is_none());
}
#[test]
fn follows_selected_record() {
    let mut a = fixture();
    a.trace = 3;
    let selected = a.traces[3].clone();
    let mut traces = a.traces.clone();
    traces.insert(0, json!({"model":"incoming"}));
    a.reply(Reply::Status {
        status: a.status.clone(),
        engine: None,
        traces: Some(traces),
    });
    assert_eq!(a.traces[a.trace], selected)
}

#[test]
fn engine_follows_saved_model_even_offline() {
    let (send, jobs) = mpsc::channel();
    let mut a = App::new(send);
    assert_eq!(a.form["sync_models"], "");
    assert_eq!(defaults()["thinking_model"], "");
    a.reply(Reply::Status {
        status: json!({"config":{"summarizer_model":"minicpm5-2b-cot-summary"}}),
        engine: None,
        traces: None,
    });
    a.reply(Reply::Status {
        status: V::Null,
        engine: None,
        traces: None,
    });
    a.run_action(Action::Button("1B"));
    a.run_action(Action::Button("engine"));
    assert!(matches!(
        jobs.try_recv(),
        Ok(Job::Service(Service::Local("2B"), true))
    ));
}
