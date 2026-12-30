use anyhow::{Context, Result, ensure};
use cot_proxy_native::*;
use reqwest::{Method, blocking::Client};
use serde_json::{Value as V, json};
use std::{
    fs::OpenOptions,
    path::PathBuf,
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver, Sender},
    thread,
    time::Duration,
};

#[derive(Clone, Copy)]
pub enum Service {
    Proxy,
    Local(&'static str),
}
pub enum Job {
    Refresh,
    Service(Service, bool),
    Api(&'static str, Method, String, V),
}
pub enum Reply {
    Status {
        status: V,
        engine: Option<String>,
        traces: Option<Vec<V>>,
    },
    Done(&'static str, Result<V>),
}
fn hidden(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::Foundation::{HANDLE_FLAG_INHERIT, SetHandleInformation};
        // Don't keep a calling terminal's capture pipes alive after the launcher exits.
        for handle in [
            std::io::stdin().as_raw_handle(),
            std::io::stdout().as_raw_handle(),
            std::io::stderr().as_raw_handle(),
        ] {
            // SAFETY: these standard handles belong to this process. Only inheritance is cleared.
            unsafe {
                SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
            }
        }
        cmd.creation_flags(0x08000200);
    }
    cmd.stdin(Stdio::null());
}
pub fn model_path(size: &str) -> PathBuf {
    setting(
        &format!("LOCAL_MODEL_{}_PATH", size.to_uppercase()),
        &format!("models/MiniCPM5-{size}-cot-summary-UDQ8.gguf"),
    )
    .into()
}
pub fn model_size(model: &str) -> &'static str {
    if model.to_ascii_lowercase().contains("2b") {
        "2B"
    } else {
        "1B"
    }
}
pub fn service(which: Service, start: bool) -> Result<V> {
    let proxy = matches!(which, Service::Proxy);
    let port = if proxy {
        number("PROXY_PORT", 18765)
    } else {
        local_port()
    };
    let bin = setting("LLAMA_SERVER_BIN", "llama-server");
    if !start {
        #[cfg(not(windows))]
        anyhow::bail!("请在系统中停止相应服务");
        #[cfg(windows)]
        {
            let expected = if proxy {
                "cot-proxy"
            } else {
                std::path::Path::new(&bin)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("llama-server")
            };
            let mut cmd = Command::new("powershell.exe");
            hidden(&mut cmd);
            let outcome=cmd.env("COT_PORT",port.to_string()).env("COT_PROCESS",expected)
                .args(["-NoProfile","-NonInteractive","-Command",r#"$ErrorActionPreference='Stop'
$found=$false
foreach ($owner in (Get-NetTCPConnection -LocalPort $env:COT_PORT -State Listen | Select-Object -ExpandProperty OwningProcess -Unique)) {
    $p=Get-Process -Id $owner
    if ($p.ProcessName -eq $env:COT_PROCESS) { Stop-Process -InputObject $p -Force; $found=$true }
}
if (-not $found) { exit 2 }"#]).output()?;
            ensure!(
                outcome.status.success(),
                "未停止服务，请检查端口和进程名称。旧 Python 代理请用原启动方式停止。"
            );
            return Ok(json!("已停止服务"));
        }
    }
    let mut cmd = if let Service::Local(size) = which {
        let path = model_path(size);
        ensure!(path.is_file(), "找不到本地模型 {}", path.display());
        ensure!(
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err(),
            "端口 {port} 已占用，请先停止正在运行的引擎。"
        );
        let mut cmd = Command::new(&bin);
        cmd.arg("-m").arg(path).args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-ngl",
            "99",
            "-c",
            "8192",
            "-np",
            "4",
            "--jinja",
            "--cache-reuse",
            "256",
            "--alias",
            &format!("minicpm5-{}-cot-summary", size.to_lowercase()),
        ]);
        cmd
    } else {
        let exe = std::env::current_exe()?.with_file_name(if cfg!(windows) {
            "cot-proxy.exe"
        } else {
            "cot-proxy"
        });
        ensure!(exe.is_file(), "未找到同目录下的 Rust 代理");
        Command::new(exe)
    };
    hidden(&mut cmd);
    let log = if proxy {
        "proxy.log"
    } else {
        "llama_summarizer.log"
    };
    let file = OpenOptions::new().create(true).append(true).open(log)?;
    let mut child = cmd
        .stdout(file.try_clone()?)
        .stderr(file)
        .spawn()
        .context("启动失败，请检查程序路径")?;
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_millis(500))
        .build()?;
    let check = if proxy {
        format!("{}/_proxy/health", base())
    } else {
        format!("{}/health", local())
    };
    for _ in 0..if proxy { 20 } else { 60 } {
        ensure!(child.try_wait()?.is_none(), "进程提前退出，请查看 {log}");
        if client
            .get(&check)
            .send()
            .is_ok_and(|r| r.status().is_success())
        {
            return Ok(json!("服务已就绪"));
        }
        thread::sleep(Duration::from_millis(200))
    }
    anyhow::bail!("服务仍未就绪，请查看 {log}")
}
fn api(c: &Client, method: Method, path: &str, body: &V) -> Result<V> {
    let mut req = c.request(method, format!("{}/_proxy/{path}", base()));
    if !body.is_null() {
        req = req.json(body)
    }
    let resp = req.send().context("连接失败，请检查本地代理")?;
    let code = resp.status();
    let v: V = resp.json().context("服务未返回有效数据")?;
    ensure!(code.is_success(), "{}  {}", code, text(&v, "detail"));
    Ok(v)
}
pub fn start() -> Result<(Sender<Job>, Receiver<Reply>)> {
    let c = Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_millis(700))
        .timeout(Duration::from_secs(20))
        .build()?;
    let (send, rx) = mpsc::channel();
    let (reply, results) = mpsc::channel();
    thread::spawn(move || {
        loop {
            match rx.recv_timeout(Duration::from_secs(2)) {
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Ok(Job::Api(action, method, path, body)) => {
                    let r = api(&c, method, &path, &body);
                    let _ = reply.send(Reply::Done(action, r));
                }
                Ok(Job::Service(kind, run)) => {
                    let _ = reply.send(Reply::Done("service", service(kind, run)));
                }
                _ => {}
            }
            let get = |url: String| {
                c.get(url)
                    .timeout(Duration::from_secs(2))
                    .send()
                    .ok()?
                    .error_for_status()
                    .ok()?
                    .json::<V>()
                    .ok()
            };
            let status = get(format!("{}/_proxy/status", base()))
                .filter(|s| s["config"].is_object())
                .unwrap_or_default();
            let engine = c
                .get(format!("{}/health", local()))
                .timeout(Duration::from_secs(1))
                .send()
                .ok()
                .filter(|r| r.status().is_success())
                .map(|_| {
                    get(format!("{}/v1/models", local()))
                        .and_then(|v| v["data"][0]["id"].as_str().map(str::to_owned))
                        .unwrap_or_else(|| "本地模型".into())
                });
            let traces = if status.is_null() {
                None
            } else {
                get(format!("{}/_proxy/traces?limit=25", base()))
                    .and_then(|mut v| v["traces"].as_array_mut().map(std::mem::take))
            };
            if reply
                .send(Reply::Status {
                    status,
                    engine,
                    traces,
                })
                .is_err()
            {
                break;
            }
        }
    });
    Ok((send, results))
}
