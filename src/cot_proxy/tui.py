from __future__ import annotations

import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from cot_proxy.config import load_settings


def _fmt_uptime(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {sec}s"
    if m:
        return f"{m}m {sec}s"
    return f"{sec}s"


def _fmt_time(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _hidden_win_popen_kwargs() -> dict[str, Any]:
    """Windows Popen kwargs that spawn a silent background process with ZERO extra console window.

    Note: DETACHED_PROCESS and CREATE_NO_WINDOW are mutually exclusive on Windows;
    combining them causes console-subsystem binaries to pop open an extra terminal.
    """
    if sys.platform != "win32":
        return {"stdin": subprocess.DEVNULL, "start_new_session": True}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = subprocess.SW_HIDE
    return {
        "stdin": subprocess.DEVNULL,
        "creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        "startupinfo": si,
        "close_fds": True,
    }


class CoTProxyTUI(App[None]):
    """Interactive terminal dashboard for cot-summary-proxy."""

    TITLE = "CoT Summary Proxy · 控制台"
    SUB_TITLE = "OpenCode Go / Claude Code 实时思考摘要代理"

    CSS = """
    Screen {
        background: $surface;
    }
    .panel {
        border: round $primary;
        padding: 1 2;
        margin: 0 0 1 0;
        height: auto;
    }
    .panel-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    .row {
        height: auto;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .field-label {
        width: 24;
        padding-top: 1;
        color: $text-muted;
    }
    Input, Select {
        width: 1fr;
    }
    Button {
        margin-right: 1;
    }
    #status-banner {
        border: round $secondary;
        padding: 1 2;
        margin-bottom: 1;
        height: auto;
    }
    #feedback-box {
        border: round $success;
        padding: 0 2;
        margin-bottom: 1;
        height: auto;
        min-height: 3;
    }
    #profiles-table {
        height: 10;
        margin-bottom: 1;
    }
    #traces-table {
        height: 12;
        margin-bottom: 1;
    }
    .trace-preview {
        border: round $secondary;
        padding: 1 2;
        height: auto;
        margin-bottom: 1;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "退出"),
        Binding("r", "refresh_now", "刷新状态"),
        Binding("t", "test_summarizer", "测试摘要"),
        Binding("s", "start_proxy", "启动代理"),
        Binding("l", "start_local_1b", "启动1B引擎"),
        Binding("1", "tab('tab-status')", "状态"),
        Binding("2", "tab('tab-models')", "模型"),
        Binding("3", "tab('tab-keys')", "Key管理"),
        Binding("4", "tab('tab-traces')", "轨迹"),
    ]

    def __init__(self, proxy_url: str | None = None) -> None:
        super().__init__()
        self._settings = load_settings()
        self._local_port = self._settings.local_summarizer_port
        self._local_url = f"http://127.0.0.1:{self._local_port}"
        self.proxy_url = (
            proxy_url or f"http://{self._settings.proxy_host}:{self._settings.proxy_port}"
        ).rstrip("/")
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=2.0))
        self._last_status: dict[str, Any] | None = None
        self._local_engine_info: dict[str, Any] | None = None
        self._traces_cache: list[dict[str, Any]] = []
        self._profiles_cache: list[dict[str, Any]] = []
        self._models_cache: list[str] = [
            "deepseek-v4.1-flash",
            "glm-5.4",
            "kimi-k3.2-flash",
            "minimax-m4",
            "hy4-flash",
        ]
        self._forms_initialized = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with TabbedContent(initial="tab-status"):
            with TabPane("1 状态监控", id="tab-status"):
                with VerticalScroll():
                    yield Static("正在连接本地代理...", id="status-banner")
                    with Horizontal(classes="row"):
                        yield Button("启动代理", id="btn-start-proxy", variant="success")
                        yield Button("停止代理", id="btn-stop-proxy", variant="error")
                        yield Button("启动 1B 引擎", id="btn-start-1b", variant="success")
                        yield Button("停止本地引擎", id="btn-stop-local", variant="error")
                        yield Button("切换 摘要/透传", id="btn-toggle-mode", variant="primary")
                        yield Button("切换播报风格", id="btn-toggle-style", variant="primary")
                        yield Button("测试摘要器", id="btn-test-sum", variant="warning")
                        yield Button("刷新", id="btn-refresh")
                    yield Static("提示：点击「启动 1B 引擎」可一键拉起本地 MiniCPM5-1B UDQ8（~87ms），点「测试摘要器」实时验证。", id="feedback-box")
                    with Vertical(classes="panel"):
                        yield Label("实时配置摘要", classes="panel-title")
                        yield Static("-", id="status-detail")

            with TabPane("2 模型与播报", id="tab-models"):
                with VerticalScroll():
                    with Vertical(classes="panel"):
                        yield Label("思考模型与强度设置 (OpenCode / 上游)", classes="panel-title")
                        with Horizontal(classes="row"):
                            yield Label("当前思考模型", classes="field-label")
                            yield Input(value="deepseek-v4.1-flash", id="inp-thinking-model")
                        with Horizontal(classes="row"):
                            yield Label("强制覆盖客户端模型", classes="field-label")
                            yield Checkbox("启用代理层模型覆盖 (关闭则跟随 OpenCode 选择)", id="chk-model-override")
                        with Horizontal(classes="row"):
                            yield Label("代理层思考强度覆盖", classes="field-label")
                            yield Select(
                                [
                                    ("跟随客户端 variant (推荐)", "auto"),
                                    ("off (关闭思考)", "off"),
                                    ("low", "low"),
                                    ("medium", "medium"),
                                    ("high", "high"),
                                    ("xhigh", "xhigh"),
                                    ("max", "max"),
                                ],
                                value="auto",
                                id="sel-effort-override",
                                allow_blank=False,
                            )
                        with Horizontal(classes="row"):
                            yield Label("同步到 OpenCode 模型列表", classes="field-label")
                            yield Input(
                                value="deepseek-v4.1-flash, glm-5.4, kimi-k3.2-flash, minimax-m4",
                                id="inp-sync-models",
                                placeholder="逗号分隔的模型 ID，自动附加 off/low/medium/high/xhigh/max 强度",
                            )
                        with Horizontal(classes="row"):
                            yield Button("拉取 OpenCode Go 可用模型", id="btn-fetch-models", variant="primary")
                            yield Button("同步模型与思考强度到 OpenCode", id="btn-sync-opencode", variant="success")
                        yield Static("可用模型列表：点击「拉取 OpenCode Go 可用模型」查看", id="lbl-fetched-models")

                    with Vertical(classes="panel"):
                        yield Label("摘要模型与播报风格", classes="panel-title")
                        with Horizontal(classes="row"):
                            yield Label("播报风格", classes="field-label")
                            yield Select(
                                [
                                    ("阶段小标题 + 我在... (混合推荐)", "zh_hybrid"),
                                    ("我在... (纯中文单句)", "zh_wozai"),
                                    ("仅阶段小标题 (极简大纲)", "zh_outline"),
                                    ("I'm ... (English one-liner)", "en_im"),
                                ],
                                value="zh_hybrid",
                                id="sel-style",
                                allow_blank=False,
                            )
                        with Horizontal(classes="row"):
                            yield Label("代理模式", classes="field-label")
                            yield Select(
                                [
                                    ("llm (实时流式摘要)", "llm"),
                                    ("passthrough (原始 CoT 透传)", "passthrough"),
                                    ("mock (本地无模型调试)", "mock"),
                                ],
                                value="llm",
                                id="sel-mode",
                                allow_blank=False,
                            )
                        with Horizontal(classes="row"):
                            yield Label("摘要模型 ID", classes="field-label")
                            yield Input(value="minicpm5-1b-cot-summary", id="inp-sum-model")
                        with Horizontal(classes="row"):
                            yield Label("摘要后端 Base URL", classes="field-label")
                            yield Input(value="http://127.0.0.1:8081/v1", id="inp-sum-url")
                        with Horizontal(classes="row"):
                            yield Label("软切分阈值 (字符)", classes="field-label")
                            yield Input(value="360", id="inp-soft-chars")
                        with Horizontal(classes="row"):
                            yield Label("收尾等待上限 (秒)", classes="field-label")
                            yield Input(value="0.8", id="inp-flush-timeout")
                        with Horizontal(classes="row"):
                            yield Button("保存并热生效", id="btn-save-models", variant="success")
                            yield Button("预设: 本地 MiniCPM5-1B UDQ8", id="btn-preset-local-1b", variant="primary")
                            yield Button("预设: 本地 MiniCPM5-2B UDQ8", id="btn-preset-local-2b")
                            yield Button("预设: OpenCode Go hy4-flash", id="btn-preset-hy4")

            with TabPane("3 Key 管理", id="tab-keys"):
                with VerticalScroll():
                    with Vertical(classes="panel"):
                        yield Label("已配置的 OpenCode Key Profiles (点击行可编辑)", classes="panel-title")
                        yield DataTable(id="profiles-table", cursor_type="row")
                        with Horizontal(classes="row"):
                            yield Button("启用选中 Profile", id="btn-activate-profile", variant="success")
                            yield Button("删除选中 Profile", id="btn-delete-profile", variant="error")
                    with Vertical(classes="panel"):
                        yield Label("新增 / 编辑 OpenCode Key Profile", classes="panel-title")
                        with Horizontal(classes="row"):
                            yield Label("Profile 名称", classes="field-label")
                            yield Input(placeholder="例如: go-main / go-backup", id="inp-prof-name")
                        with Horizontal(classes="row"):
                            yield Label("OpenCode API Key", classes="field-label")
                            yield Input(
                                placeholder="输入新 Key，或填 from-claude-settings；留空则保留原 Key",
                                password=True,
                                id="inp-prof-key",
                            )
                        with Horizontal(classes="row"):
                            yield Label("OpenAI Base URL", classes="field-label")
                            yield Input(value="https://opencode.ai/inference/go/openai", id="inp-prof-openai")
                        with Horizontal(classes="row"):
                            yield Label("Anthropic Base URL", classes="field-label")
                            yield Input(value="https://opencode.ai/inference/go/anthropic", id="inp-prof-anthropic")
                        with Horizontal(classes="row"):
                            yield Label("Session Header", classes="field-label")
                            yield Input(value="ses_cot_proxy_local", id="inp-prof-session")
                        with Horizontal(classes="row"):
                            yield Button("保存并立即启用", id="btn-save-activate-prof", variant="success")
                            yield Button("仅保存 Profile", id="btn-save-prof", variant="primary")

            with TabPane("4 轨迹对比", id="tab-traces"):
                with VerticalScroll():
                    yield DataTable(id="traces-table", cursor_type="row")
                    yield Static("点击上方任意一条轨迹查看「播报摘要」与「原始 CoT」对比。", id="trace-summary-view", classes="trace-preview")
                    yield Static("", id="trace-raw-view", classes="trace-preview")

        yield Footer()

    async def on_mount(self) -> None:
        prof_table = self.query_one("#profiles-table", DataTable)
        prof_table.add_columns("状态", "Profile", "API Key", "OpenAI URL", "Session")

        trace_table = self.query_one("#traces-table", DataTable)
        trace_table.add_columns("时间", "模型", "原文/摘要", "压缩比", "首句延迟", "摘要/跳过")

        await self._refresh_all()
        self.set_interval(2.0, self._refresh_all)

    async def on_unmount(self) -> None:
        await self._client.aclose()

    def action_tab(self, tab_id: str) -> None:
        self.query_one(TabbedContent).active = tab_id

    async def action_refresh_now(self) -> None:
        await self._refresh_all()
        self._set_feedback("状态已刷新。")

    async def action_test_summarizer(self) -> None:
        await self._run_summarizer_test()

    async def action_start_proxy(self) -> None:
        await self._start_proxy_process()

    async def action_start_local_1b(self) -> None:
        await self._start_local_engine(Path(self._settings.local_model_1b_path), "minicpm5-1b-cot-summary")

    def _set_feedback(self, text: str) -> None:
        self.query_one("#feedback-box", Static).update(text)

    async def _probe_local_engine(self) -> dict[str, Any] | None:
        try:
            hr = await self._client.get(f"{self._local_url}/health", timeout=1.0)
            if hr.status_code != 200:
                return None
            model_id = "local"
            try:
                mr = await self._client.get(f"{self._local_url}/v1/models", timeout=1.0)
                if mr.status_code == 200:
                    items = (mr.json().get("data") or [])
                    if items and items[0].get("id"):
                        model_id = str(items[0]["id"])
            except Exception:
                pass
            return {"status": "ok", "model": model_id, "url": self._local_url}
        except Exception:
            return None

    async def _refresh_all(self) -> None:
        self._local_engine_info = await self._probe_local_engine()
        try:
            resp = await self._client.get(f"{self.proxy_url}/_proxy/status")
            resp.raise_for_status()
            data = resp.json()
            self._last_status = data
            self._render_status(data)
            self._render_profiles(data.get("config") or {})
            if not self._forms_initialized:
                self._sync_forms_from_config(data.get("config") or {})
                self._forms_initialized = True
        except Exception:
            self._last_status = None
            eng_line = (
                f"[bold green]● 本地摘要引擎运行中[/bold green] ({self._local_engine_info['model']} @ {self._local_url})"
                if self._local_engine_info
                else f"[yellow]○ 本地摘要引擎未运行[/yellow] ({self._local_url})"
            )
            self.query_one("#status-banner", Static).update(
                f"[bold red]● 代理未运行[/bold red]  地址: {self.proxy_url}   {eng_line}\n"
                "按 [bold]s[/bold] 启动代理，按 [bold]l[/bold] 启动本地 1B 摘要引擎。"
            )
            self.query_one("#status-detail", Static).update("等待连接本地代理...")
            return

        try:
            tr_resp = await self._client.get(f"{self.proxy_url}/_proxy/traces?limit=25")
            if tr_resp.status_code == 200:
                self._traces_cache = tr_resp.json().get("traces") or []
                self._render_traces()
        except Exception:
            pass

    def _render_status(self, data: dict[str, Any]) -> None:
        cfg = data.get("config") or {}
        style_map = {
            "zh_hybrid": "阶段小标题+我在",
            "zh_wozai": "我在... (中文)",
            "zh_outline": "仅阶段小标题",
            "en_im": "I'm ... (EN)",
        }
        style_label = style_map.get(str(cfg.get("summary_style")), str(cfg.get("summary_style")))
        key_badge = "[green]Key 就绪[/green]" if data.get("key_ready") else "[red]Key 未配置[/red]"
        comp = f"{data['avg_compression_ratio']}x" if data.get("avg_compression_ratio") else "-"
        lat = f"{data['avg_first_summary_latency_ms']} ms" if data.get("avg_first_summary_latency_ms") else "-"

        eng_badge = (
            f"[bold green]● 本地引擎在线[/bold green] ({self._local_engine_info['model']})"
            if self._local_engine_info
            else "[yellow]○ 本地引擎未启动 (:8081)[/yellow]"
        )

        banner = (
            f"[bold green]● 代理运行中[/bold green] ({self.proxy_url})   "
            f"{eng_badge}   "
            f"运行: {_fmt_uptime(data.get('uptime_sec'))}   "
            f"活跃流: [bold]{data.get('active_streams', 0)}[/bold]   "
            f"总请求: [bold]{data.get('total_requests', 0)}[/bold]   "
            f"Shadow缓存: [bold]{data.get('shadow_cache_size', 0)}[/bold] (命中 {data.get('shadow_hits', 0)} / 未命中 {data.get('shadow_misses', 0)})\n"
            f"Profile: [bold cyan]{cfg.get('active_profile')}[/bold cyan] ({key_badge})   "
            f"摘要模型: [bold yellow]{cfg.get('summarizer_model')}[/bold yellow]   "
            f"风格: [bold magenta]{style_label}[/bold magenta]   "
            f"模式: [bold]{cfg.get('summarizer_mode')}[/bold]"
        )
        self.query_one("#status-banner", Static).update(banner)

        prof_detail = cfg.get("active_profile_detail") or {}
        detail = "\n".join(
            [
                f"当前思考模型: {cfg.get('thinking_model')}  (强制覆盖: {'开' if cfg.get('thinking_model_override') else '关'}, 强度覆盖: {cfg.get('reasoning_effort_override')})",
                f"最近处理模型: {data.get('last_model') or '-'}   最近请求时间: {_fmt_time(data.get('last_request_at'))}",
                f"平均压缩比: {comp}   平均首句延迟: {lat}",
                f"上游 OpenAI: {prof_detail.get('openai_base_url', '-')}",
                f"上游 Key: {prof_detail.get('api_key_masked', '-')}   摘要后端: {cfg.get('summarizer_base_url', '-')}",
                f"最近异常: {data.get('last_error') or '无'}",
            ]
        )
        self.query_one("#status-detail", Static).update(detail)

    def _sync_forms_from_config(self, cfg: dict[str, Any]) -> None:
        self.query_one("#inp-thinking-model", Input).value = str(cfg.get("thinking_model") or "deepseek-v4.1-flash")
        self.query_one("#chk-model-override", Checkbox).value = bool(cfg.get("thinking_model_override"))
        effort = str(cfg.get("reasoning_effort_override") or "auto")
        if effort in ("auto", "off", "low", "medium", "high", "xhigh", "max"):
            self.query_one("#sel-effort-override", Select).value = effort
        style = str(cfg.get("summary_style") or "zh_hybrid")
        if style in ("zh_hybrid", "zh_wozai", "zh_outline", "en_im"):
            self.query_one("#sel-style", Select).value = style
        mode = str(cfg.get("summarizer_mode") or "llm")
        if mode in ("llm", "passthrough", "mock"):
            self.query_one("#sel-mode", Select).value = mode
        self.query_one("#inp-sum-model", Input).value = str(cfg.get("summarizer_model") or "hy4-flash")
        self.query_one("#inp-sum-url", Input).value = str(
            cfg.get("summarizer_base_url") or "https://opencode.ai/inference/go/openai/v1"
        )
        self.query_one("#inp-soft-chars", Input).value = str(cfg.get("chunk_soft_chars") or 480)
        self.query_one("#inp-flush-timeout", Input).value = str(cfg.get("final_flush_timeout_sec") or 2.0)

    def _render_profiles(self, cfg: dict[str, Any]) -> None:
        profiles = cfg.get("profiles") or []
        active_name = cfg.get("active_profile")
        self._profiles_cache = profiles
        table = self.query_one("#profiles-table", DataTable)
        prev_row = table.cursor_row
        table.clear()
        for p in profiles:
            is_active = p.get("name") == active_name
            table.add_row(
                "★ 启用" if is_active else "  备用",
                str(p.get("name", "")),
                str(p.get("api_key_masked", "")),
                str(p.get("openai_base_url", "")),
                str(p.get("session_id", "")),
                key=str(p.get("name", "")),
            )
        if profiles and 0 <= prev_row < len(profiles):
            table.move_cursor(row=prev_row)

    def _render_traces(self) -> None:
        table = self.query_one("#traces-table", DataTable)
        prev_row = table.cursor_row
        table.clear()
        for idx, tr in enumerate(self._traces_cache):
            ts = str(tr.get("timestamp") or "")[11:19]
            raw_c = int(tr.get("raw_chars") or 0)
            sum_c = int(tr.get("summary_chars") or 0)
            ratio = f"{raw_c / sum_c:.1f}x" if sum_c > 0 else "-"
            lat = f"{tr.get('first_summary_latency_ms')}ms" if tr.get("first_summary_latency_ms") is not None else "-"
            table.add_row(
                ts,
                str(tr.get("model") or "-"),
                f"{raw_c}/{sum_c}",
                ratio,
                lat,
                f"{tr.get('chunks_summarized', 0)}/{tr.get('chunks_skipped', 0)}",
                key=str(idx),
            )
        if self._traces_cache and 0 <= prev_row < len(self._traces_cache):
            table.move_cursor(row=prev_row)

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "profiles-table":
            name = str(event.row_key.value)
            for p in self._profiles_cache:
                if p.get("name") == name:
                    self.query_one("#inp-prof-name", Input).value = str(p.get("name") or "")
                    self.query_one("#inp-prof-key", Input).value = ""
                    self.query_one("#inp-prof-openai", Input).value = str(p.get("openai_base_url") or "")
                    self.query_one("#inp-prof-anthropic", Input).value = str(p.get("anthropic_base_url") or "")
                    self.query_one("#inp-prof-session", Input).value = str(p.get("session_id") or "")
                    self._set_feedback(f"已选中 Profile `{name}`，可点击「启用选中 Profile」或编辑后保存。")
                    break
        elif event.data_table.id == "traces-table":
            try:
                idx = int(str(event.row_key.value))
                tr = self._traces_cache[idx]
            except (ValueError, IndexError):
                return
            self.query_one("#trace-summary-view", Static).update(
                f"[bold green]播报摘要 ({tr.get('model')})：[/bold green]\n{tr.get('emitted_summary') or '(空)'}"
            )
            raw_text = str(tr.get("raw_thinking") or "")
            if len(raw_text) > 3000:
                raw_text = raw_text[:3000] + "\n... (已截断，完整内容见 traces/ 目录 JSONL)"
            self.query_one("#trace-raw-view", Static).update(
                f"[bold yellow]原始 CoT ({tr.get('raw_chars', 0)} 字符)：[/bold yellow]\n{raw_text}"
            )

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-refresh":
            await self.action_refresh_now()
        elif bid == "btn-start-proxy":
            await self._start_proxy_process()
        elif bid == "btn-stop-proxy":
            await self._stop_proxy_process()
        elif bid == "btn-start-1b":
            await self._start_local_engine(Path(self._settings.local_model_1b_path), "minicpm5-1b-cot-summary")
        elif bid == "btn-stop-local":
            await self._stop_local_engine()
        elif bid == "btn-toggle-mode":
            await self._toggle_mode()
        elif bid == "btn-toggle-style":
            await self._toggle_style()
        elif bid == "btn-test-sum":
            await self._run_summarizer_test()
        elif bid == "btn-fetch-models":
            await self._fetch_models()
        elif bid == "btn-sync-opencode":
            await self._sync_opencode()
        elif bid == "btn-save-models":
            await self._save_model_settings()
        elif bid == "btn-preset-hy4":
            self.query_one("#inp-sum-model", Input).value = "hy4-flash"
            self.query_one("#inp-sum-url", Input).value = "https://opencode.ai/inference/go/openai/v1"
            self.query_one("#inp-soft-chars", Input).value = "360"
            self.query_one("#inp-flush-timeout", Input).value = "4.0"
            self._set_feedback("已填入 OpenCode Go · hy4-flash 预设，点击「保存并热生效」即可应用。")
        elif bid == "btn-preset-local-1b":
            self.query_one("#sel-style", Select).value = "zh_hybrid"
            self.query_one("#inp-sum-model", Input).value = "minicpm5-1b-cot-summary"
            self.query_one("#inp-sum-url", Input).value = f"{self._local_url}/v1"
            self.query_one("#inp-soft-chars", Input).value = "360"
            self.query_one("#inp-flush-timeout", Input).value = "0.8"
            await self._save_model_settings()
            self._set_feedback("已切换到本地 MiniCPM5-1B UDQ8（zh_hybrid，~87ms）并热生效！如引擎未启动请点「启动 1B 引擎」。")
        elif bid == "btn-preset-local-2b":
            self.query_one("#sel-style", Select).value = "zh_hybrid"
            self.query_one("#inp-sum-model", Input).value = "minicpm5-2b-cot-summary"
            self.query_one("#inp-sum-url", Input).value = f"{self._local_url}/v1"
            self.query_one("#inp-soft-chars", Input).value = "360"
            self.query_one("#inp-flush-timeout", Input).value = "1.0"
            m2b = Path(self._settings.local_model_2b_path)
            if not m2b.exists():
                self._set_feedback(f"已填入 2B 预设（尚未检测到 {m2b}，就绪后再保存启用）。")
            else:
                await self._save_model_settings()
                self._set_feedback("已切换到本地 MiniCPM5-2B UDQ8 并热生效！")
        elif bid == "btn-save-prof":
            await self._save_profile(activate=False)
        elif bid == "btn-save-activate-prof":
            await self._save_profile(activate=True)
        elif bid == "btn-activate-profile":
            await self._activate_selected_profile()
        elif bid == "btn-delete-profile":
            await self._delete_selected_profile()

    async def _start_proxy_process(self) -> None:
        if self._last_status is not None:
            self._set_feedback("代理已在运行中，无需重复启动。")
            return
        project_root = Path(__file__).resolve().parents[2]
        log_path = project_root / "proxy.log"
        log_fh = log_path.open("a", encoding="utf-8")
        try:
            subprocess.Popen(
                [sys.executable, "-m", "cot_proxy.app"],
                cwd=str(project_root),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                **_hidden_win_popen_kwargs(),
            )
        finally:
            log_fh.close()
        self._set_feedback("正在启动本地代理，等待健康检查...")
        for _ in range(15):
            await self._refresh_all()
            if self._last_status is not None:
                self._set_feedback(f"代理已启动并监听 {self.proxy_url}。")
                return
            time.sleep(0.25)
        self._set_feedback(f"代理启动超时，请检查日志：{log_path}")

    async def _stop_proxy_process(self) -> None:
        if sys.platform != "win32":
            self._set_feedback("请手动停止后台 cot-proxy 进程。")
            return
        port = self._settings.proxy_port
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue "
                "| ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }",
            ],
            capture_output=True,
            text=True,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self._forms_initialized = False
        await self._refresh_all()
        self._set_feedback(f"已尝试停止端口 {port} 上的代理进程。")

    async def _start_local_engine(self, model_path: Path, alias: str) -> None:
        server_bin = shutil.which(self._settings.llama_server_bin) or self._settings.llama_server_bin
        if not Path(server_bin).exists():
            self._set_feedback(f"未找到 llama-server（请在 .env 配置 LLAMA_SERVER_BIN）: {self._settings.llama_server_bin}")
            return
        if not model_path.exists():
            self._set_feedback(f"未找到本地模型文件（请在 .env 配置 LOCAL_MODEL_1B_PATH）: {model_path}")
            return
        if self._local_engine_info is not None:
            self._set_feedback(f"本地引擎已在 {self._local_url} 运行 ({self._local_engine_info['model']})。")
            return
        project_root = Path(__file__).resolve().parents[2]
        log_path = project_root / "llama_summarizer.log"
        log_fh = log_path.open("a", encoding="utf-8")
        try:
            subprocess.Popen(
                [
                    str(server_bin),
                    "-m",
                    str(model_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self._local_port),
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
                    alias,
                ],
                cwd=str(project_root),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                **_hidden_win_popen_kwargs(),
            )
        finally:
            log_fh.close()
        self._set_feedback(f"正在拉起本地引擎 {alias} (:{self._local_port})...")
        for _ in range(30):
            info = await self._probe_local_engine()
            if info is not None:
                self._local_engine_info = info
                await self._refresh_all()
                self._set_feedback(f"本地引擎 {alias} 已就绪 ({self._local_url})！")
                return
            time.sleep(0.3)
        self._set_feedback(f"本地引擎启动较慢或失败，请查看日志：{log_path}")

    async def _stop_local_engine(self) -> None:
        if sys.platform != "win32":
            self._set_feedback(f"请手动停止端口 {self._local_port} 上的 llama-server 进程。")
            return
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Get-NetTCPConnection -LocalPort {self._local_port} -State Listen -ErrorAction SilentlyContinue "
                "| ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }",
            ],
            capture_output=True,
            text=True,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        await self._refresh_all()
        self._set_feedback(f"已停止端口 {self._local_port} 上的本地摘要引擎并释放显存。")

    async def _toggle_mode(self) -> None:
        if not self._last_status:
            self._set_feedback("代理未运行，无法切换模式。")
            return
        cur = (self._last_status.get("config") or {}).get("summarizer_mode", "llm")
        nxt = "passthrough" if cur == "llm" else "llm"
        await self._post_config({"summarizer_mode": nxt})
        self._set_feedback(f"代理模式已切换为: {nxt}")

    async def _toggle_style(self) -> None:
        if not self._last_status:
            self._set_feedback("代理未运行，无法切换风格。")
            return
        order = ["zh_hybrid", "zh_wozai", "zh_outline", "en_im"]
        cur = (self._last_status.get("config") or {}).get("summary_style", "zh_hybrid")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "zh_hybrid"
        await self._post_config({"summary_style": nxt})
        self.query_one("#sel-style", Select).value = nxt
        self._set_feedback(f"播报风格已切换为: {nxt}")

    async def _post_config(self, updates: dict[str, Any]) -> None:
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/config", json=updates)
            r.raise_for_status()
            await self._refresh_all()
        except Exception as exc:
            self._set_feedback(f"更新配置失败: {exc}")

    async def _save_model_settings(self) -> None:
        sum_url = self.query_one("#inp-sum-url", Input).value.strip()
        is_local = "127.0.0.1" in sum_url or "localhost" in sum_url
        try:
            soft_chars = int(self.query_one("#inp-soft-chars", Input).value.strip() or "480")
            flush_to = float(self.query_one("#inp-flush-timeout", Input).value.strip() or "2.0")
        except ValueError:
            self._set_feedback("软切分阈值或收尾超时格式无效，请填数字。")
            return

        payload = {
            "thinking_model": self.query_one("#inp-thinking-model", Input).value.strip(),
            "thinking_model_override": self.query_one("#chk-model-override", Checkbox).value,
            "reasoning_effort_override": str(self.query_one("#sel-effort-override", Select).value),
            "summary_style": str(self.query_one("#sel-style", Select).value),
            "summarizer_mode": str(self.query_one("#sel-mode", Select).value),
            "summarizer_model": self.query_one("#inp-sum-model", Input).value.strip(),
            "summarizer_base_url": sum_url,
            "summarizer_api_key": "local" if is_local else "inherit",
            "summarizer_disable_thinking": is_local,
            "summarizer_reasoning_effort": "" if is_local else "none",
            "chunk_soft_chars": soft_chars,
            "final_flush_timeout_sec": flush_to,
        }
        await self._post_config(payload)
        self._set_feedback("模型与播报配置已保存并热生效！")

    async def _fetch_models(self) -> None:
        self._set_feedback("正在从当前 Profile 拉取 OpenCode Go 模型列表...")
        try:
            r = await self._client.get(f"{self.proxy_url}/_proxy/models")
            r.raise_for_status()
            models = r.json().get("models") or []
            ids = [m["id"] for m in models if m.get("id")]
            if ids:
                self._models_cache = ids
                self.query_one("#lbl-fetched-models", Static).update(
                    "可用模型：" + " , ".join(ids)
                )
                self._set_feedback(f"拉取成功，共 {len(ids)} 个可用模型。")
        except Exception as exc:
            self._set_feedback(f"拉取模型失败: {exc}")

    async def _sync_opencode(self) -> None:
        raw = self.query_one("#inp-sync-models", Input).value
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if not models:
            models = [self.query_one("#inp-thinking-model", Input).value.strip() or "deepseek-v4.1-flash"]
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/sync-opencode", json={"models": models})
            r.raise_for_status()
            res = r.json()
            self._set_feedback(
                f"已同步 {len(res.get('models', []))} 个模型（含 off/low/medium/high/xhigh/max 强度）到 {res.get('path')}，重启 OpenCode 生效。"
            )
        except Exception as exc:
            self._set_feedback(f"同步到 OpenCode 失败: {exc}")

    async def _save_profile(self, *, activate: bool) -> None:
        name = self.query_one("#inp-prof-name", Input).value.strip()
        if not name:
            self._set_feedback("请填写 Profile 名称。")
            return
        payload = {
            "name": name,
            "api_key": self.query_one("#inp-prof-key", Input).value.strip(),
            "openai_base_url": self.query_one("#inp-prof-openai", Input).value.strip(),
            "anthropic_base_url": self.query_one("#inp-prof-anthropic", Input).value.strip(),
            "session_id": self.query_one("#inp-prof-session", Input).value.strip(),
            "activate": activate,
        }
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/profiles", json=payload)
            r.raise_for_status()
            self.query_one("#inp-prof-key", Input).value = ""
            await self._refresh_all()
            action = "保存并已启用" if activate else "已保存"
            self._set_feedback(f"Profile `{name}` {action}！")
        except Exception as exc:
            self._set_feedback(f"保存 Profile 失败: {exc}")

    def _selected_profile_name(self) -> str | None:
        table = self.query_one("#profiles-table", DataTable)
        if not self._profiles_cache or table.cursor_row < 0 or table.cursor_row >= len(self._profiles_cache):
            return None
        return str(self._profiles_cache[table.cursor_row].get("name") or "")

    async def _activate_selected_profile(self) -> None:
        name = self._selected_profile_name()
        if not name:
            self._set_feedback("请先在表格中选中一个 Profile。")
            return
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/profiles/{name}/activate")
            r.raise_for_status()
            await self._refresh_all()
            self._set_feedback(f"已切换到 Profile `{name}`，立即生效。")
        except Exception as exc:
            self._set_feedback(f"切换 Profile 失败: {exc}")

    async def _delete_selected_profile(self) -> None:
        name = self._selected_profile_name()
        if not name:
            self._set_feedback("请先在表格中选中一个 Profile。")
            return
        try:
            r = await self._client.delete(f"{self.proxy_url}/_proxy/profiles/{name}")
            r.raise_for_status()
            await self._refresh_all()
            self._set_feedback(f"已删除 Profile `{name}`。")
        except Exception as exc:
            self._set_feedback(f"删除 Profile 失败（至少需保留 1 个）: {exc}")

    async def _run_summarizer_test(self) -> None:
        self._set_feedback("正在实时测试摘要器...")
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/test", json={})
            r.raise_for_status()
            res = r.json()
            self._set_feedback(
                f"测试完成 ({res.get('latency_ms')} ms | {res.get('summarizer_model')} | {res.get('summary_style')}):\n"
                f"▶ {res.get('output') or '(空输出)'}"
            )
        except Exception as exc:
            self._set_feedback(f"测试摘要器失败: {exc}")


def main() -> None:
    app = CoTProxyTUI()
    app.run()


if __name__ == "__main__":
    main()
