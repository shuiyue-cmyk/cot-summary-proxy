"""Textual views for the proxy console."""

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Collapsible, DataTable, Input, Label, Select, Static

STYLES = {
    "zh_hybrid": "标题与短句",
    "zh_wozai": "中文短句",
    "zh_outline": "仅标题",
    "en_im": "英文短句",
}
MODES = {"llm": "实时摘要", "passthrough": "原文透传", "mock": "模拟调试"}
EFFORTS = {"auto": "跟随客户端", "off": "关闭思考", **{v: v for v in ("low", "medium", "high", "xhigh", "max")}}


def _field(label: str, widget: Input | Select | Checkbox) -> Horizontal:
    return Horizontal(Label(label, classes="field-label"), widget, classes="field")


def _select(options: dict[str, str], name: str) -> Select:
    return Select(
        [(label, key) for key, label in options.items()],
        value=next(iter(options)), id=name, allow_blank=False,
    )


def overview(proxy_url: str) -> ComposeResult:
    with Horizontal(classes="split services"):
        with Vertical(classes="panel first"):
            with Horizontal(classes="line"):
                yield Static("本地代理", id="proxy-state", classes="grow")
                yield Button("启动代理", id="btn-start-proxy", classes="primary", disabled=True)
                yield Button("停止代理", id="btn-stop-proxy", classes="stop")
            yield Static(id="proxy-address", classes="address", markup=False)
            yield Static(id="proxy-note", classes="muted", markup=False)
        with Vertical(classes="panel"):
            with Horizontal(classes="line"):
                yield Static("本地引擎", id="engine-state", classes="grow")
                yield Button("启动 1B 引擎", id="btn-start-1b", classes="primary", disabled=True)
                yield Button("停止引擎", id="btn-stop-local", classes="stop")
            yield Static(id="engine-address", classes="address", markup=False)
            yield Static(id="engine-note", classes="muted", markup=False)

    with Horizontal(id="welcome", classes="split"):
        with Vertical(classes="panel first"):
            yield Label("开始使用", classes="heading")
            yield Static("[#62e4c3]01[/]  启动本地代理", classes="hint")
            yield Static("[#62e4c3]02[/]  在「密钥」页确认上游密钥", classes="hint")
            yield Static("[#62e4c3]03[/]  选好摘要模型，回到总览测试", classes="hint")
        with Vertical(classes="panel"):
            yield Label("客户端接入地址", classes="heading")
            yield Static("OpenCode", classes="hint")
            yield Static(f"{proxy_url}/openai/v1", markup=False)
            yield Static("Claude Code", classes="hint")
            yield Static(f"{proxy_url}/anthropic", markup=False)
    with Horizontal(id="metrics"):
        for name, label in (
            ("requests", "累计请求"), ("streams", "活跃流"),
            ("latency", "首句延迟"), ("ratio", "压缩比"),
        ):
            with Vertical(classes="metric"):
                yield Static(label, classes="muted")
                yield Static("—", id=f"metric-{name}", classes="number")
    with Horizontal(classes="split", id="live"):
        with Vertical(classes="panel first"):
            with Horizontal(classes="line"):
                yield Label("当前配置", classes="heading grow")
                yield Button("模型设置 →", id="btn-open-models", classes="link")
            for key, title, action in (
                ("mode", "代理模式", "切换模式"),
                ("style", "播报风格", "切换风格"),
                ("model", "摘要模型", None),
                ("profile", "上游密钥", None),
            ):
                with Horizontal(classes="info"):
                    yield Label(title, classes="term")
                    yield Static("—", id=f"current-{key}", classes="grow", markup=False)
                    if action:
                        yield Button(action, id=f"btn-toggle-{key}", classes="link")
            with Horizontal(classes="actions"):
                yield Button("测试摘要器", id="btn-test-sum", classes="primary")
                yield Button("管理密钥", id="btn-open-keys")
        with Vertical(classes="panel"):
            with Horizontal(classes="line"):
                yield Label("最近轨迹", classes="heading grow")
                yield Button("查看全部 →", id="btn-open-traces", classes="link")
            yield Static(id="activity", markup=False)
    yield Static(id="recent-error", classes="warning", markup=False)
    with Collapsible(title="运行详情与缓存", collapsed_symbol="▸", expanded_symbol="▾"):
        yield Static("等待连接代理", id="status-detail", markup=False)


def models(local_url: str) -> ComposeResult:
    with Horizontal(classes="split"):
        with Vertical(classes="panel first"):
            yield Label("摘要与播报", classes="heading")
            with Horizontal(classes="actions presets"):
                yield Button("本地 1B", id="btn-preset-local-1b")
                yield Button("本地 2B", id="btn-preset-local-2b")
                yield Button("hy4-flash", id="btn-preset-hy4")
            yield Static("选择预设后，保存才会生效。", classes="hint")
            yield _field("代理模式", _select(MODES, "sel-mode"))
            yield _field("播报风格", _select(STYLES, "sel-style"))
            yield _field("摘要模型", Input("minicpm5-1b-cot-summary", id="inp-sum-model"))
            yield _field("服务地址", Input(f"{local_url}/v1", id="inp-sum-url"))
            yield _field("分段字符数", Input("360", id="inp-soft-chars"))
            yield _field("收尾秒数", Input("0.8", id="inp-flush-timeout"))
        with Vertical(classes="panel"):
            yield Label("上游思考模型", classes="heading")
            yield _field("模型名称", Input("deepseek-v4.1-flash", id="inp-thinking-model"))
            yield _field("模型选择", Checkbox("强制使用此模型", id="chk-model-override"))
            yield _field("思考强度", _select(EFFORTS, "sel-effort-override"))
            yield Static("关闭后由客户端选择模型。", classes="hint")
            yield Label("OpenCode 模型同步", classes="heading subheading")
            yield _field("模型列表", Input(
                "deepseek-v4.1-flash, glm-5.4, kimi-k3.2-flash, minimax-m4", id="inp-sync-models"
            ))
            yield Static("英文逗号分隔，含思考强度选项。", id="lbl-fetched-models", classes="hint", markup=False)
            with Horizontal(classes="actions"):
                yield Button("获取模型", id="btn-fetch-models")
                yield Button("同步到 OpenCode", id="btn-sync-opencode")
    with Horizontal(classes="save-row"):
        yield Button("保存并立即应用", id="btn-save-models", classes="primary")
        yield Button("恢复当前配置", id="btn-reset-models")


def keys() -> ComposeResult:
    with Horizontal(classes="split"):
        with Vertical(classes="panel first"):
            yield Label("密钥列表", classes="heading")
            yield Static("点击或按回车编辑选中的配置。", classes="hint", id="profile-hint")
            yield DataTable(id="profiles-table", cursor_type="row", zebra_stripes=True)
            with Horizontal(classes="actions"):
                yield Button("启用所选", id="btn-activate-profile")
                yield Button("删除所选", id="btn-delete-profile", classes="stop")
            with Vertical(id="confirm-delete"):
                yield Static(id="delete-prompt", markup=False)
                with Horizontal(classes="actions"):
                    yield Button("取消", id="btn-cancel-delete")
                    yield Button("确认删除", id="btn-confirm-delete", classes="stop")
        with Vertical(classes="panel"):
            with Horizontal(classes="line"):
                yield Label("新增密钥", id="editor-title", classes="heading grow", markup=False)
                yield Button("＋ 新增", id="btn-new-profile", classes="link")
            yield _field("配置名称", Input(placeholder="例如 go-main", id="inp-prof-name"))
            yield _field("密钥", Input(password=True, placeholder="编辑时留空保留原密钥", id="inp-prof-key"))
            yield _field("OpenAI", Input("https://opencode.ai/inference/go/openai", id="inp-prof-openai"))
            yield _field("Anthropic", Input("https://opencode.ai/inference/go/anthropic", id="inp-prof-anthropic"))
            yield _field("会话标识", Input("ses_cot_proxy_local", id="inp-prof-session"))
            yield Static("密钥可填 from-claude-settings，使用 Claude 的配置。", classes="hint")
            with Horizontal(classes="actions"):
                yield Button("保存并启用", id="btn-save-activate-prof", classes="primary")
                yield Button("仅保存", id="btn-save-prof")


def traces() -> ComposeResult:
    with Vertical(classes="panel"):
        yield Label("请求轨迹", classes="heading")
        yield Static("等待连接代理", id="trace-count", classes="hint", markup=False)
        yield DataTable(id="traces-table", cursor_type="row", zebra_stripes=True)
    with Horizontal(classes="split", id="comparison"):
        for key, title in (("summary", "播报摘要"), ("raw", "原始思考")):
            with Vertical(classes="panel first" if key == "summary" else "panel"):
                yield Static(title, id=f"trace-{key}-title", classes="heading", markup=False)
                with VerticalScroll(classes="preview"):
                    yield Static("—", id=f"trace-{key}-view", markup=False)
