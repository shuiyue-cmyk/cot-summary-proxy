from __future__ import annotations

import asyncio
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from rich.cells import set_cell_size
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Checkbox, DataTable, Input, Select, Static, TabbedContent, TabPane, Tabs

from cot_proxy import tui_views as views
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


def _trace_time(trace: dict[str, Any]) -> str:
    try:
        return datetime.fromisoformat(trace["timestamp"]).astimezone().strftime("%H:%M:%S")
    except (ValueError, KeyError, TypeError):
        return "—"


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
    CSS_PATH = "tui.tcss"
    AUTO_FOCUS = "Tabs"

    BINDINGS = [
        Binding("q", "quit", "退出"),
        Binding("r", "refresh_now", "刷新状态"),
        Binding("t", "test_summarizer", "测试摘要"),
        Binding("s", "start_proxy", "启动代理"),
        Binding("l", "start_local", "启动本地引擎"),
        Binding("1", "tab('tab-status')", "状态"),
        Binding("2", "tab('tab-models')", "模型"),
        Binding("3", "tab('tab-keys')", "密钥"),
        Binding("4", "tab('tab-traces')", "轨迹"),
    ]

    def __init__(self, proxy_url: str | None = None) -> None:
        super().__init__()
        self._settings = load_settings()
        self._engine_model = self._settings.summarizer_model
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
        self._active_profile: str | None = None
        self._pending_delete: str | None = None
        self._forms_initialized = False
        self._refresh_lock = asyncio.Lock()
        self._checked = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="mast"):
            yield Static("▂▄▆  CoT Proxy", id="brand")
            yield Static("正在连接", id="status-banner")
            yield Static(id="clock")
        with TabbedContent(initial="tab-status"):
            for title, pane_id, content in (
                ("1  总览", "tab-status", views.overview(self.proxy_url)),
                ("2  模型与播报", "tab-models", views.models(self._local_url)),
                ("3  密钥", "tab-keys", views.keys()),
                ("4  请求轨迹", "tab-traces", views.traces()),
            ):
                with TabPane(title, id=pane_id):
                    with VerticalScroll(classes="page"):
                        yield from content

        with VerticalScroll(id="feedback"):
            yield Static("正在检查本地服务…", id="feedback-box", markup=False)
        with Horizontal(id="shortcuts"):
            yield Button("R 刷新", id="btn-refresh")
            yield Button("T 测试摘要", id="shortcut-test")
            yield Button("S 启动代理", id="shortcut-start", classes="optional")
            yield Button("L 启动引擎", id="shortcut-local", classes="optional")
            yield Button("Q 退出", id="btn-quit")
            yield Static("每 2 秒刷新", id="shortcut-note", classes="muted grow")

    def on_resize(self, event: events.Resize) -> None:
        width = event.size.width
        self.screen.set_class(width < 96 or event.size.height < 30, "small")
        self.screen.set_class(width < 76, "narrow")
        self.screen.set_class(width < 44, "tiny")
        if self._traces_cache:
            self._render_activity(self._traces_cache, False)

    def on_mount(self) -> None:
        self.query_one("#profiles-table", DataTable).add_columns("状态", "名称", "密钥")
        self.query_one("#traces-table", DataTable).add_columns(
            "时间", "模型", "原文/摘要", "压缩比", "首句", "摘要/跳过"
        )
        self.query_one("#proxy-address", Static).update(self.proxy_url)
        self.query_one("#engine-address", Static).update(self._local_url)
        self._update_clock()
        self.set_interval(1, self._update_clock)
        self._poll()
        self.set_interval(2, self._poll)

    def _update_clock(self) -> None:
        self.query_one("#clock", Static).update(datetime.now().strftime("%H:%M:%S"))

    @work
    async def _poll(self) -> None:
        if not self._refresh_lock.locked():
            await self._refresh_all()

    async def on_unmount(self) -> None:
        await self._client.aclose()

    def action_tab(self, tab_id: str) -> None:
        self.query_one(TabbedContent).active = tab_id
        self.query_one(Tabs).focus()

    async def action_refresh_now(self) -> None:
        await self._refresh_all()
        self._set_feedback("状态已刷新。")

    async def action_test_summarizer(self) -> None:
        await self._run_summarizer_test()

    async def action_start_proxy(self) -> None:
        await self._start_proxy_process()

    async def action_start_local(self) -> None:
        use_2b = "2b" in self._engine_model.lower()
        model = self._settings.local_model_2b_path if use_2b else self._settings.local_model_1b_path
        await self._start_local_engine(Path(model), "minicpm5-2b-cot-summary" if use_2b else "minicpm5-1b-cot-summary")

    def _set_feedback(self, text: str, tone: str = "") -> None:
        box = self.query_one("#feedback-box", Static)
        box.set_class(tone == "failure", "failure")
        box.set_class(tone == "success", "success")
        box.update(text)
        self.query_one("#feedback", VerticalScroll).scroll_home(animate=False)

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

    async def _get_json(self, path: str) -> dict[str, Any] | None:
        try:
            response = await self._client.get(f"{self.proxy_url}/_proxy/{path}", timeout=2)
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, dict) else None
        except (httpx.HTTPError, ValueError):
            return None

    async def _refresh_all(self) -> None:
        async with self._refresh_lock:
            status, self._local_engine_info = await asyncio.gather(
                self._get_json("status"), self._probe_local_engine()
            )
            if status is not None and not isinstance(status.get("config"), dict):
                status = None
            self._last_status = status
            self._render_status(status or {})
            cfg = (status or {}).get("config") or {}
            self._render_profiles(cfg)
            if cfg and not self._forms_initialized:
                self._sync_forms_from_config(cfg)
                self._forms_initialized = True
            if not self._checked:
                self._checked = True
                self._set_feedback("点击标签或按数字 1–4 切换页面。")

            response = await self._get_json("traces?limit=25") if status else None
            records = (response or {}).get("traces") or []
            if records != self._traces_cache:
                self._render_traces(records)
            self._render_activity(records, bool(status) and response is None)

    def _render_status(self, data: dict[str, Any]) -> None:
        cfg = data.get("config") or {}
        engine = self._local_engine_info
        online = bool(data)
        self._engine_model = cfg.get("summarizer_model") or self._engine_model
        size = "2B" if "2b" in self._engine_model.lower() else "1B"
        self.query_one("#btn-start-1b", Button).label = f"启动 {size} 引擎"
        self.query_one("#tab-status").set_class(not online, "offline")
        self.query_one("#profile-hint", Static).update(
            "点击或按回车编辑选中的配置。" if online else "启动代理后可读取和保存密钥。"
        )
        for name in ("save-prof", "save-activate-prof", "save-models", "fetch-models", "sync-opencode", "reset-models"):
            self.query_one(f"#btn-{name}", Button).disabled = not online
        self.query_one("#shortcut-start").set_class(online, "hidden")
        self.query_one("#shortcut-local").set_class(bool(engine), "hidden")
        self.query_one("#shortcut-test").set_class(not online, "hidden")
        self.query_one("#status-banner", Static).update(
            "[#62e4c3]●  代理在线[/]" if online else "[#ffca85]○  代理离线[/]"
        )
        for name, title, running, start, stop in (
            ("proxy", "本地代理", online, "proxy", "proxy"),
            ("engine", "本地引擎", bool(engine), "1b", "local"),
        ):
            badge = "[#62e4c3]● 在线[/]" if running else "[#9aadc4]○ 离线[/]"
            self.query_one(f"#{name}-state", Static).update(f"[bold]{title}[/]  {badge}")
            start_button = self.query_one(f"#btn-start-{start}", Button)
            start_button.disabled = False
            start_button.display = not running
            self.query_one(f"#btn-stop-{stop}", Button).display = running
        self.query_one("#proxy-note", Static).update(
            f"已运行  {_fmt_uptime(data.get('uptime_sec'))}" if online else "启动后可连接客户端"
        )
        self.query_one("#engine-note", Static).update(
            engine["model"] if engine else "启动后可测试本地摘要"
        )
        for name, key, unit in (
            ("requests", "total_requests", ""), ("streams", "active_streams", ""),
            ("latency", "avg_first_summary_latency_ms", " ms"), ("ratio", "avg_compression_ratio", "×"),
        ):
            value = data.get(key)
            self.query_one(f"#metric-{name}", Static).update(
                f"{value:,}{unit}" if value is not None else "—"
            )
        mode = cfg.get("summarizer_mode")
        style = cfg.get("summary_style")
        profile = cfg.get("active_profile") or "—"
        if online and not data.get("key_ready"):
            profile += " · 缺少密钥"
        for key, value in (
            ("mode", views.MODES.get(mode)), ("style", views.STYLES.get(style)),
            ("model", cfg.get("summarizer_model")), ("profile", profile),
        ):
            self.query_one(f"#current-{key}", Static).update(value or "—")
        for name in ("toggle-style", "toggle-mode", "test-sum"):
            self.query_one(f"#btn-{name}", Button).disabled = not online
        error = self.query_one("#recent-error", Static)
        error.display = bool(data.get("last_error"))
        if error.display:
            error.update(f"最近异常  {data['last_error']}")

        prof = cfg.get("active_profile_detail") or {}
        effort = cfg.get("reasoning_effort_override", "auto")
        override = "强制指定" if cfg.get("thinking_model_override") else "跟随客户端"
        detail = [
            f"思考模型  {cfg.get('thinking_model')}  ·  {override}  ·  强度 {views.EFFORTS.get(effort, effort)}",
            f"最近请求  {_fmt_time(data.get('last_request_at'))}  ·  {data.get('last_model') or '—'}",
            f"上下文缓存  {data.get('shadow_cache_size', 0)} 条  ·  命中 {data.get('shadow_hits', 0)}  ·  未命中 {data.get('shadow_misses', 0)}",
            f"上游地址  {prof.get('openai_base_url', '—')}",
            f"上游密钥  {prof.get('api_key_masked', '—')}",
            f"摘要后端  {cfg.get('summarizer_base_url', '—')}",
            f"首句延迟和压缩比基于最近 {data.get('total_traces', 0)} 条轨迹。",
        ]
        self.query_one("#status-detail", Static).update("\n".join(detail) if online else "等待连接代理")

    def _render_activity(self, records: list[dict[str, Any]], failed: bool) -> None:
        status = self._last_status
        if not status:
            note = "代理离线，暂无轨迹。"
            content = Text()
        elif failed:
            note = "轨迹读取失败，稍后自动重试。"
            content = Text(note, style="#ffca85")
        elif not records:
            note = "暂无记录。客户端发起请求后，轨迹会自动显示。"
            content = Text("等待首条轨迹\n\n", style="#9aadc4")
            if not status.get("key_ready"):
                content.append("请先在「密钥」中配置上游密钥。", style="#ffca85")
            else:
                content.append("从 OpenCode 或 Claude Code 发起请求后，这里会显示模型和首句延迟。")
        else:
            note = f"最近 {len(records)} 条  ·  本地时间  ·  点击或按回车对比摘要与原文"
            content = Text()
            latencies = [r["first_summary_latency_ms"] for r in reversed(records)
                         if r.get("first_summary_latency_ms") is not None]
            if latencies:
                low, high = min(latencies), max(latencies)
                bars = "".join("▁▂▃▄▅▆▇█"[round((v-low)*7/(high-low)) if high > low else 3] for v in latencies)
                content.append("延迟  " if self.screen.has_class("small") else "首句延迟  ", style="#9aadc4")
                content.append(bars, style="#62e4c3")
                content.append("\n\n")
            compact = self.screen.has_class("small")
            limit = 4 if compact else 7
            model_width = (18 if self.size.width < 80 else 19) if compact else 24
            for i, record in enumerate(records[:limit]):
                if i:
                    content.append("\n")
                content.append(_trace_time(record) + " ", style="#9aadc4")
                model = str(record.get("model") or "—")
                if len(model) > model_width:
                    model = model[:model_width - 1] + "…"
                content.append(set_cell_size(model, model_width))
                ms = record.get("first_summary_latency_ms")
                delay = "—" if ms is None else (f"{ms / 1000:.1f}s" if ms >= 1000 else f"{ms:.0f}ms")
                content.append(delay.rjust(7 if not compact else 6), style="#91bbff")
        self.query_one("#activity", Static).update(content)
        self.query_one("#trace-count", Static).update(note)
        self.query_one("#traces-table", DataTable).display = bool(records)
        self.query_one("#comparison").display = bool(records)

    def _sync_forms_from_config(self, cfg: dict[str, Any]) -> None:
        self.query_one("#inp-thinking-model", Input).value = str(cfg.get("thinking_model") or "")
        self.query_one("#chk-model-override", Checkbox).value = bool(cfg.get("thinking_model_override"))
        effort = str(cfg.get("reasoning_effort_override") or "auto")
        if effort in views.EFFORTS:
            self.query_one("#sel-effort-override", Select).value = effort
        style = str(cfg.get("summary_style") or "zh_hybrid")
        if style in views.STYLES:
            self.query_one("#sel-style", Select).value = style
        mode = str(cfg.get("summarizer_mode") or "llm")
        if mode in views.MODES:
            self.query_one("#sel-mode", Select).value = mode
        self.query_one("#inp-sum-model", Input).value = str(cfg.get("summarizer_model") or self._settings.summarizer_model)
        self.query_one("#inp-sum-url", Input).value = str(
            cfg.get("summarizer_base_url") or f"{self._local_url}/v1"
        )
        self.query_one("#inp-soft-chars", Input).value = str(cfg.get("chunk_soft_chars") or 480)
        self.query_one("#inp-flush-timeout", Input).value = str(cfg.get("final_flush_timeout_sec") or 2.0)

    def _render_profiles(self, cfg: dict[str, Any]) -> None:
        profiles = cfg.get("profiles") or []
        active_name = cfg.get("active_profile")
        self.query_one("#btn-activate-profile", Button).disabled = not profiles
        self.query_one("#btn-delete-profile", Button).disabled = len(profiles) < 2
        if profiles == self._profiles_cache and active_name == self._active_profile:
            return
        self._pending_delete = None
        self.query_one("#confirm-delete").display = False
        selected = self._selected_profile_name()
        self._profiles_cache = profiles
        self._active_profile = active_name
        table = self.query_one("#profiles-table", DataTable)
        table.clear()
        for i, profile in enumerate(profiles):
            name = profile["name"]
            table.add_row(
                Text("● 启用", style="#62e4c3") if name == active_name else "○ 备用",
                Text(name), Text(profile.get("api_key_masked") or "—"),
                key=name,
            )
            if name == selected:
                table.move_cursor(row=i)

    def _render_traces(self, records: list[dict[str, Any]]) -> None:
        table = self.query_one("#traces-table", DataTable)
        previous = self._traces_cache
        row = table.cursor_row
        selected = previous[row] if 0 <= row < len(previous) else None
        self._traces_cache = records
        table.clear()
        for idx, tr in enumerate(records):
            raw_c = int(tr.get("raw_chars") or 0)
            sum_c = int(tr.get("summary_chars") or 0)
            ms = tr.get("first_summary_latency_ms")
            table.add_row(
                _trace_time(tr), Text(str(tr.get("model") or "—")),
                f"{raw_c} / {sum_c}", f"{raw_c / sum_c:.1f}×" if sum_c else "—",
                f"{ms} ms" if ms is not None else "—",
                f"{tr.get('chunks_summarized', 0)} / {tr.get('chunks_skipped', 0)}",
                key=str(idx),
            )
        if selected in records:
            table.move_cursor(row=records.index(selected))
        else:
            self._show_trace(records[0] if records else {})

    def _show_trace(self, trace: dict[str, Any]) -> None:
        raw = trace.get("raw_thinking") or "—"
        if len(raw) > 3000:
            raw = raw[:3000] + "\n… 仅显示前 3000 字符"
        for key, label, text in (
            ("summary", "播报摘要", trace.get("emitted_summary") or "—"),
            ("raw", "原始思考", raw),
        ):
            if trace:
                label += f"  ·  {trace.get(key + '_chars', 0)} 字符"
            self.query_one(f"#trace-{key}-title", Static).update(label)
            self.query_one(f"#trace-{key}-view", Static).update(text)
        for panel in self.query(".preview"):
            panel.scroll_home(animate=False)

    def _edit_profile(self, profile: dict[str, Any]) -> None:
        self.query_one("#editor-title", Static).update("编辑密钥" if profile else "新增密钥")
        self.query_one("#inp-prof-name", Input).value = profile.get("name", "")
        self.query_one("#inp-prof-key", Input).value = ""
        self.query_one("#inp-prof-openai", Input).value = profile.get("openai_base_url", "https://opencode.ai/inference/go/openai")
        self.query_one("#inp-prof-anthropic", Input).value = profile.get("anthropic_base_url", "https://opencode.ai/inference/go/anthropic")
        self.query_one("#inp-prof-session", Input).value = profile.get("session_id", "ses_cot_proxy_local")

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "profiles-table":
            for profile in self._profiles_cache:
                if profile["name"] == event.row_key.value:
                    self._edit_profile(profile)
                    self._set_feedback(f"正在编辑「{profile['name']}」，留空可保留原密钥。")
                    break
        elif event.data_table.id == "traces-table" and event.cursor_row < len(self._traces_cache):
            self._show_trace(self._traces_cache[event.cursor_row])

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-quit":
            self.exit()
        elif bid in ("btn-open-traces", "btn-open-models", "btn-open-keys"):
            self.action_tab("tab-" + bid.removeprefix("btn-open-"))
        elif bid == "btn-new-profile":
            self._edit_profile({})
            self.query_one("#inp-prof-name", Input).focus()
        elif bid == "btn-reset-models":
            if self._last_status:
                self._sync_forms_from_config(self._last_status["config"])
                self._set_feedback("已恢复代理当前配置。")
            else:
                self._set_feedback("代理离线，无法读取配置。", "failure")
        elif bid == "btn-refresh":
            await self.action_refresh_now()
        elif bid in ("btn-start-proxy", "shortcut-start"):
            await self._start_proxy_process()
        elif bid == "btn-stop-proxy":
            await self._stop_proxy_process()
        elif bid in ("btn-start-1b", "shortcut-local"):
            await self.action_start_local()
        elif bid == "btn-stop-local":
            await self._stop_local_engine()
        elif bid == "btn-toggle-mode":
            await self._toggle_mode()
        elif bid == "btn-toggle-style":
            await self._toggle_style()
        elif bid in ("btn-test-sum", "shortcut-test"):
            await self._run_summarizer_test()
        elif bid == "btn-fetch-models":
            await self._fetch_models()
        elif bid == "btn-sync-opencode":
            await self._sync_opencode()
        elif bid == "btn-save-models":
            await self._save_model_settings()
        elif bid in ("btn-preset-local-1b", "btn-preset-local-2b"):
            size = bid.split("-")[-1]
            model = f"minicpm5-{size}-cot-summary"
            self.query_one("#inp-sum-model", Input).value = model
            self.query_one("#inp-sum-url", Input).value = f"{self._local_url}/v1"
            self.query_one("#inp-soft-chars", Input).value = "360"
            self.query_one("#inp-flush-timeout", Input).value = {"1b": "0.8", "2b": "2.0"}[size]
            self.query_one("#sel-style", Select).value = "zh_hybrid"
            self.query_one("#sel-mode", Select).value = "llm"
            if size == "2b" and not Path(self._settings.local_model_2b_path).exists():
                self._set_feedback("已填入 2B 预设，未检测到本地 2B 模型文件，请确认后再保存。")
            else:
                self._set_feedback(f"已填入 {model} 预设，点击「保存并立即应用」生效。")
        elif bid == "btn-save-prof":
            await self._save_profile(activate=False)
        elif bid == "btn-save-activate-prof":
            await self._save_profile(activate=True)
        elif bid == "btn-activate-profile":
            await self._activate_selected_profile()
        elif bid == "btn-delete-profile":
            self._pending_delete = self._selected_profile_name()
            if self._pending_delete:
                self.query_one("#delete-prompt", Static).update(
                    f"删除「{self._pending_delete}」？保存的密钥也将移除。"
                )
                self.query_one("#confirm-delete").display = True
                self.query_one("#btn-cancel-delete", Button).focus()
        elif bid in ("btn-cancel-delete", "btn-confirm-delete"):
            name = self._pending_delete
            self._pending_delete = None
            self.query_one("#confirm-delete").display = False
            if bid == "btn-confirm-delete" and name:
                await self._delete_profile(name)

    async def _start_proxy_process(self) -> None:
        if not self._checked:
            await self._refresh_all()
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
            await asyncio.sleep(0.25)
        self._set_feedback(f"代理启动超时，请检查日志：{log_path}", "failure")

    async def _stop_proxy_process(self) -> None:
        if sys.platform != "win32":
            self._set_feedback("请手动停止后台 cot-proxy 进程。")
            return
        port = self._settings.proxy_port
        await asyncio.to_thread(
            subprocess.run,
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
        if not self._checked:
            await self._refresh_all()
        server_bin = shutil.which(self._settings.llama_server_bin) or self._settings.llama_server_bin
        if not Path(server_bin).exists():
            self._set_feedback(f"未找到 llama-server（请在 .env 配置 LLAMA_SERVER_BIN）: {self._settings.llama_server_bin}", "failure")
            return
        if not model_path.exists():
            self._set_feedback(f"未找到本地模型文件: {model_path}", "failure")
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
            await asyncio.sleep(0.3)
        self._set_feedback(f"本地引擎启动较慢或失败，请查看日志：{log_path}", "failure")

    async def _stop_local_engine(self) -> None:
        if sys.platform != "win32":
            self._set_feedback(f"请手动停止端口 {self._local_port} 上的 llama-server 进程。")
            return
        await asyncio.to_thread(
            subprocess.run,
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
        if self._local_engine_info:
            self._set_feedback("本地引擎仍在运行，请检查进程权限。", "failure")
        else:
            self._set_feedback("本地引擎已离线。")

    async def _toggle_mode(self) -> None:
        if not self._last_status:
            self._set_feedback("代理未运行，无法切换模式。")
            return
        cur = (self._last_status.get("config") or {}).get("summarizer_mode", "llm")
        nxt = "passthrough" if cur == "llm" else "llm"
        if await self._post_config({"summarizer_mode": nxt}):
            self.query_one("#sel-mode", Select).value = nxt
            self._set_feedback(f"已切换为{views.MODES[nxt]}。", "success")

    async def _toggle_style(self) -> None:
        if not self._last_status:
            self._set_feedback("代理未运行，无法切换风格。")
            return
        order = list(views.STYLES)
        cur = (self._last_status.get("config") or {}).get("summary_style", "zh_hybrid")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "zh_hybrid"
        if await self._post_config({"summary_style": nxt}):
            self.query_one("#sel-style", Select).value = nxt
            self._set_feedback(f"播报风格已切换为「{views.STYLES[nxt]}」。", "success")

    async def _post_config(self, updates: dict[str, Any]) -> bool:
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/config", json=updates)
            r.raise_for_status()
            await self._refresh_all()
            return True
        except httpx.HTTPError as exc:
            self._set_feedback(f"更新配置失败  {exc}", "failure")
            return False

    async def _save_model_settings(self) -> None:
        if not self._last_status:
            self._set_feedback("请先启动本地代理，再保存设置。", "failure")
            return
        sum_url = self.query_one("#inp-sum-url", Input).value.strip()
        is_local = "127.0.0.1" in sum_url or "localhost" in sum_url
        try:
            soft_chars = int(self.query_one("#inp-soft-chars", Input).value.strip())
            flush_to = float(self.query_one("#inp-flush-timeout", Input).value.strip())
            if soft_chars < 40 or not math.isfinite(flush_to) or flush_to < 0.2:
                raise ValueError
        except ValueError:
            self._set_feedback("分段字符数至少为 40，收尾时间至少为 0.2 秒。", "failure")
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
        if await self._post_config(payload):
            self._set_feedback("模型与播报设置已保存，立即生效。", "success")

    async def _fetch_models(self) -> None:
        self._set_feedback("正在从当前密钥获取 OpenCode Go 模型列表...")
        try:
            r = await self._client.get(f"{self.proxy_url}/_proxy/models")
            r.raise_for_status()
            models = r.json().get("models") or []
            ids = [m["id"] for m in models if m.get("id")]
            if ids:
                self.query_one("#lbl-fetched-models", Static).update(
                    "可用模型：" + " , ".join(ids)
                )
                self._set_feedback(f"已获取 {len(ids)} 个可用模型。", "success")
            else:
                self._set_feedback("上游未返回可用模型。")
        except Exception as exc:
            self._set_feedback(f"拉取模型失败: {exc}", "failure")

    async def _sync_opencode(self) -> None:
        raw = self.query_one("#inp-sync-models", Input).value
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if not models:
            self._set_feedback("请先填写需要同步的模型名。", "failure")
            return
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/sync-opencode", json={"models": models})
            r.raise_for_status()
            res = r.json()
            self._set_feedback(
                f"已同步 {len(res.get('models', []))} 个模型（含 off/low/medium/high/xhigh/max 强度）到 {res.get('path')}，重启 OpenCode 生效。"
            )
        except Exception as exc:
            self._set_feedback(f"同步到 OpenCode 失败: {exc}", "failure")

    async def _save_profile(self, *, activate: bool) -> None:
        name = self.query_one("#inp-prof-name", Input).value.strip()
        if not name:
            self._set_feedback("请填写配置名称。")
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
            self.query_one("#editor-title", Static).update("编辑密钥")
            action = "已保存并启用" if activate else "已保存"
            self._set_feedback(f"密钥配置「{name}」 {action}！")
        except Exception as exc:
            self._set_feedback(f"保存密钥配置失败: {exc}", "failure")

    def _selected_profile_name(self) -> str | None:
        table = self.query_one("#profiles-table", DataTable)
        if not self._profiles_cache or table.cursor_row < 0 or table.cursor_row >= len(self._profiles_cache):
            return None
        return str(self._profiles_cache[table.cursor_row].get("name") or "")

    async def _activate_selected_profile(self) -> None:
        name = self._selected_profile_name()
        if not name:
            self._set_feedback("请先在表格中选择一项密钥配置。")
            return
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/profiles/{name}/activate")
            r.raise_for_status()
            await self._refresh_all()
            self._set_feedback(f"已切换到密钥配置「{name}」，立即生效。")
        except Exception as exc:
            self._set_feedback(f"切换密钥配置失败: {exc}", "failure")

    async def _delete_profile(self, name: str) -> None:
        try:
            r = await self._client.delete(f"{self.proxy_url}/_proxy/profiles/{name}")
            r.raise_for_status()
            await self._refresh_all()
            if self.query_one("#inp-prof-name", Input).value == name:
                self._edit_profile({})
            self._set_feedback(f"已删除密钥配置「{name}」。")
        except Exception as exc:
            self._set_feedback(f"删除密钥配置失败（至少需保留 1 个）: {exc}", "failure")

    async def _run_summarizer_test(self) -> None:
        if not self._last_status:
            self._set_feedback("请先启动本地代理，再测试摘要器。", "failure")
            return
        self._set_feedback("正在测试摘要器…")
        try:
            r = await self._client.post(f"{self.proxy_url}/_proxy/test", json={})
            r.raise_for_status()
            res = r.json()
            self._set_feedback(
                f"测试完成  ·  {res.get('latency_ms')} ms  ·  {res.get('summarizer_model')}  ·  "
                f"{views.STYLES.get(res.get('summary_style'), '默认')}\n"
                f"▶ {res.get('output') or '(空输出)'}"
            )
        except Exception as exc:
            self._set_feedback(f"测试摘要器失败: {exc}", "failure")


def main() -> None:
    app = CoTProxyTUI()
    app.run()


if __name__ == "__main__":
    main()
