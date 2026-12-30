"""Exercise the dashboard without starting processes or touching real profiles."""

import json

import httpx
import pytest
from textual.widgets import Button, DataTable, Input, Select, Static, TabbedContent

from cot_proxy.tui import CoTProxyTUI


@pytest.fixture
async def console():
    config = {
        "summarizer_mode": "llm",
        "summarizer_model": "demo",
        "summary_style": "zh_hybrid",
        "active_profile": "main",
        "profiles": [{"name": "main"}, {"name": "backup"}],
    }
    state = {
        "online": True, "error": False, "changes": [], "config": config, "traces": [],
    }

    def respond(request):
        path = request.url.path
        if not state["online"]:
            return httpx.Response(503)
        if path == "/_proxy/status":
            return httpx.Response(200, json={
                "config": config, "avg_first_summary_latency_ms": 0,
                "total_requests": 0, "key_ready": True,
            })
        if path == "/_proxy/traces":
            return httpx.Response(200, json={"traces": state["traces"]})
        if request.method != "GET":
            state["changes"].append(path)
            if state["error"]:
                return httpx.Response(500)
            if path == "/_proxy/config":
                config.update(json.loads(request.content))
            return httpx.Response(200, json={})
        return httpx.Response(404)

    app = CoTProxyTUI(proxy_url="http://proxy.test")
    await app._client.aclose()
    app._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    async with app.run_test(size=(112, 34)) as pilot:
        await pilot.pause()
        yield app, pilot, state


async def test_offline_recovery_and_responsive_layout(console):
    app, pilot, state = console
    state["online"] = False
    await app._refresh_all()
    await pilot.resize_terminal(60, 28)
    await pilot.pause()
    assert app.query_one("#welcome").display
    assert not app.query_one("#metrics").display
    assert app.query_one("#btn-start-proxy").display
    assert not app.query_one("#btn-stop-proxy").display
    assert app.query_one("#proxy-address").region.y < app.query_one("#engine-address").region.y

    state["online"] = True
    await app._refresh_all()
    await pilot.resize_terminal(80, 24)
    await pilot.pause()
    assert app.query_one("#proxy-address").region.y == app.query_one("#engine-address").region.y
    assert app.query_one("#metric-latency", Static).content == "0 ms"
    assert app.query_one("#metric-requests", Static).content == "0"
    assert app.query_one("#btn-stop-proxy").display
    assert not app.query_one("#welcome").display
    for key in "1234":
        await pilot.press(key)
        for button in app.query(Button):
            if button.region.width:
                assert button.region.right <= app.size.width, button.id


async def test_preset_save_and_error_feedback(console):
    app, pilot, state = console
    await pilot.click("#btn-open-models")
    assert app.query_one(TabbedContent).active == "tab-models"
    await pilot.click("#btn-preset-local-1b")
    assert state["changes"] == []
    model = app.query_one("#inp-sum-model", Input)
    assert model.value == "minicpm5-1b-cot-summary"
    await app._refresh_all()
    assert model.value == "minicpm5-1b-cot-summary"
    await pilot.click("#btn-reset-models")
    assert model.value == "demo"
    await pilot.click("#btn-preset-local-2b")
    await pilot.click("#btn-save-models")
    assert state["config"]["summarizer_model"] == "minicpm5-2b-cot-summary"
    assert state["config"]["final_flush_timeout_sec"] == 2.0
    await pilot.press("1")
    await pilot.click("#btn-toggle-mode")
    assert app.query_one("#sel-mode", Select).value == "passthrough"
    state["error"] = True
    await pilot.press("2")
    await pilot.click("#btn-save-models")
    box = app.query_one("#feedback-box", Static)
    assert box.has_class("failure")
    assert "失败" in str(box.content)


async def test_profile_editor_and_delete_confirmation(console):
    app, pilot, state = console
    await pilot.press("3")
    app.query_one("#profiles-table", DataTable).focus()
    await pilot.press("down", "enter")
    assert app.query_one("#inp-prof-name", Input).value == "backup"
    assert app.query_one("#inp-prof-key", Input).password
    await pilot.click("#btn-delete-profile")
    await pilot.click("#btn-cancel-delete")
    assert state["changes"] == []
    await pilot.click("#btn-delete-profile")
    await pilot.click("#btn-confirm-delete")
    assert state["changes"] == ["/_proxy/profiles/backup"]


async def test_trace_selection_survives_new_records(console):
    app, pilot, state = console
    state["traces"] = [
        {"model": "[red]model", "emitted_summary": "newest"},
        {"model": "older", "emitted_summary": "[bold]literal", "raw_thinking": "[blue]raw"},
    ]
    await app._refresh_all()
    await pilot.press("4")
    table = app.query_one("#traces-table", DataTable)
    table.focus()
    await pilot.press("down", "enter")
    assert app.query_one("#trace-summary-view", Static).content == "[bold]literal"
    state["traces"].insert(0, {"model": "incoming"})
    await app._refresh_all()
    await pilot.pause()
    assert table.cursor_row == 2
    assert app.query_one("#trace-raw-view", Static).content == "[blue]raw"
    state["traces"].clear()
    await app._refresh_all()
    assert not app.query_one("#comparison").display
