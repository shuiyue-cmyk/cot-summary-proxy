from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from cot_proxy.app import create_app
from cot_proxy.chunker import StreamingCoTChunker, slice_full_cot
from cot_proxy.config import Settings
from cot_proxy.pipeline import CoTSummaryPipeline
from cot_proxy.summarizer import IncrementalSummarizer, normalize_summary


class _AsyncBytesStream(httpx.AsyncByteStream):
    def __init__(self, agen):
        self._agen = agen

    async def __aiter__(self):
        async for chunk in self._agen:
            yield chunk

    async def aclose(self) -> None:
        return None


def test_chunker_pivot_and_code_fence_safety() -> None:
    chunker = StreamingCoTChunker(min_chars=80, soft_chars=220, hard_chars=500)
    part1 = (
        "Let me first inspect the middleware configuration and see how session tokens are parsed "
        "across the auth layer.\n\n"
    )
    part2 = (
        "Wait, actually the code snippet looks like this:\n```python\n"
        "def verify(tok):\n\n"
        "    # Wait, do not split inside this fence\n"
        "    return tok.strip()\n```\n\n"
        "Now I should check the unit tests for expired tokens."
    )
    out1 = chunker.push(part1, now=1.0)
    assert out1 == []
    out2 = chunker.push(part2, now=2.0)
    assert len(out2) >= 2
    assert "Wait, actually" not in out2[0]
    # Code fence must remain balanced inside its emitted chunk.
    code_chunks = [c for c in out2 if "```python" in c]
    assert len(code_chunks) == 1
    assert code_chunks[0].count("```") == 2
    tail = chunker.flush_all()
    assert tail is not None and "expired tokens" in tail


def test_chunker_idle_flush_and_offline_slice() -> None:
    chunker = StreamingCoTChunker(min_chars=240, soft_chars=650, hard_chars=1500, idle_flush_sec=2.0, idle_min_chars=50)
    text = "I am checking the SQL query plan and comparing index selectivity across two candidate columns."
    assert chunker.push(text, now=10.0) == []
    assert chunker.flush_idle(now=11.0) is None
    flushed = chunker.flush_idle(now=12.5)
    assert flushed == text

    long_cot = (
        "First I'll read the router implementation and inspect all SSE framing helpers carefully to make sure we don't miss headers.\n\n"
        "Wait, let's also inspect how tool call deltas are interleaved with thinking blocks when a model switches modes mid-stream.\n\n"
        "Okay, the cleanest plan is to buffer signature_delta until the thinking pipeline finishes cleanly."
    )
    sliced = slice_full_cot(long_cot, min_chars=90, soft_chars=200, hard_chars=400)
    assert len(sliced) >= 2
    assert "".join(sliced).replace("\n", "").replace(" ", "") == long_cot.replace("\n", "").replace(" ", "")


def test_normalize_summary_guardrails() -> None:
    assert normalize_summary("[SKIP]", style="en_im") is None
    assert normalize_summary("  skip  ", style="zh_wozai") is None
    assert normalize_summary("<think>internal</think>\nI am checking auth.py for token expiry.", style="en_im") == (
        "I'm checking auth.py for token expiry."
    )
    assert normalize_summary("Checking `router.py` for SSE framing", style="en_im") == "I'm checking `router.py` for SSE framing."
    # Deduplication against recent updates (EN).
    assert (
        normalize_summary(
            "I'm checking auth.py for token expiry details.",
            recent_updates=["I'm checking auth.py for token expiry."],
            style="en_im",
        )
        is None
    )
    # Chinese "我在..." normalization & CJK deduplication.
    assert normalize_summary("我正在排查 JWT 过期时间校验逻辑", style="zh_wozai") == "我在排查 JWT 过期时间校验逻辑。"
    assert normalize_summary("检查连接池大小配置", style="zh_wozai") == "我在检查连接池大小配置。"
    assert (
        normalize_summary(
            "我在排查 JWT 过期时间校验逻辑问题。",
            recent_updates=["我在排查 JWT 过期时间校验逻辑。"],
            style="zh_wozai",
        )
        is None
    )
    assert (
        normalize_summary(
            "我在确认连接池超时参数的默认值。",
            recent_updates=["我在排查 JWT 过期时间校验逻辑。"],
            style="zh_wozai",
        )
        == "我在确认连接池超时参数的默认值。"
    )


@pytest.mark.asyncio
async def test_pipeline_coalescing_under_fast_burst(tmp_path: Path) -> None:
    call_count = 0

    async def slow_summarizer_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.06)
        text = f"I'm processing batch {call_count} of the reasoning trace."
        sse = (
            f"data: {json.dumps({'choices': [{'delta': {'content': text}}]})}\n\n"
            "data: [DONE]\n\n"
        ).encode()
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    settings = Settings(
        summarizer_mode="llm",
        summarizer_base_url="http://summarizer.local/v1",
        summarizer_api_key="test-key",
        summary_style="en_im",
        chunk_min_chars=40,
        chunk_soft_chars=60,
        chunk_hard_chars=120,
        final_flush_timeout_sec=2.0,
        trace_log_dir=tmp_path,
        state_file=tmp_path / "state.json",
    )
    sum_client = httpx.AsyncClient(transport=httpx.MockTransport(slow_summarizer_handler))
    summarizer = IncrementalSummarizer(settings, client=sum_client)

    emitted: list[str] = []

    async def emit(piece: str) -> None:
        emitted.append(piece)

    pipe = CoTSummaryPipeline(
        settings=settings,
        summarizer=summarizer,
        user_intent="debug streaming",
        emit_delta=emit,
    )
    pipe.start()

    # Rapidly feed 5 chunks while the first summary is still in flight.
    for i in range(5):
        pipe.feed(f"Step {i}: inspecting subsystem number {i} in great detail.\n\nWait, moving to step {i + 1}.\n\n")
        await asyncio.sleep(0.005)

    await pipe.finish()
    await sum_client.aclose()

    assert pipe.coalesced_merges >= 1
    assert call_count < 5
    assert "".join(emitted).startswith("I'm ")


@pytest.mark.asyncio
async def test_anthropic_e2e_streaming_and_shadow_replay(tmp_path: Path) -> None:
    captured_upstream_bodies: list[dict] = []
    captured_summarizer_headers: list[dict[str, str]] = []
    summarizer_calls = 0

    raw_cot_chunk_1 = (
        "Let me inspect auth_middleware.py first to understand how incoming JWT tokens are validated "
        "before reaching the route handlers.\n\n"
    )
    raw_cot_chunk_2 = (
        "Wait, let me double check 2 + 2 = 4, nothing new here, just pausing for a moment.\n\n"
    )
    raw_cot_chunk_3 = (
        "Actually, the bug is in clock skew handling: exp is compared in milliseconds instead of seconds!"
    )
    full_raw_cot = raw_cot_chunk_1 + raw_cot_chunk_2 + raw_cot_chunk_3

    async def fake_upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_upstream_bodies.append(body)

        async def _stream():
            events = [
                ("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant"}}),
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": raw_cot_chunk_1}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": raw_cot_chunk_2}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": raw_cot_chunk_3}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_abc123"}},
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Found the clock skew bug."}},
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                ("message_stop", {"type": "message_stop"}),
            ]
            for ev_name, payload in events:
                yield f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                await asyncio.sleep(0.02)

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_AsyncBytesStream(_stream()))

    async def fake_summarizer(request: httpx.Request) -> httpx.Response:
        nonlocal summarizer_calls
        summarizer_calls += 1
        captured_summarizer_headers.append(dict(request.headers))
        req_json = json.loads(request.content.decode("utf-8"))
        user_msg = req_json["messages"][-1]["content"]

        if "double check 2 + 2" in user_msg and "clock skew" not in user_msg:
            tokens = ["[", "SKIP", "]"]
        elif "clock skew" in user_msg:
            tokens = ["I'm ", "spotting ", "a millisecond-vs-second ", "bug in exp validation."]
        else:
            tokens = ["I'm ", "inspecting ", "auth_middleware.py ", "for JWT validation."]

        async def _sum_stream():
            for tok in tokens:
                yield f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_AsyncBytesStream(_sum_stream()))

    settings = Settings(
        upstream_anthropic_url="http://upstream-anthropic.local",
        upstream_openai_url="http://upstream-openai.local",
        summarizer_mode="llm",
        summarizer_base_url="http://summarizer.local/v1",
        summarizer_api_key="inherit",
        summarizer_model="hy4-flash",
        summary_style="en_im",
        chunk_min_chars=60,
        chunk_soft_chars=120,
        chunk_hard_chars=400,
        final_flush_timeout_sec=2.0,
        trace_log_dir=tmp_path,
        state_file=tmp_path / "state.json",
    )

    up_client = httpx.AsyncClient(transport=httpx.MockTransport(fake_upstream))
    sum_client = httpx.AsyncClient(transport=httpx.MockTransport(fake_summarizer))
    app = create_app(
        settings,
        upstream_client=up_client,
        summarizer_client=sum_client,
        state_path=tmp_path / "state.json",
        shadow_db_path=tmp_path / "shadow.db",
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.local") as client:
        # Turn 1: stream Anthropic messages through proxy.
        resp1 = await client.post(
            "/anthropic/v1/messages",
            headers={
                "x-api-key": "go-secret-key",
                "x-opencode-session": "ses_test123",
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": "deepseek-v4.1-flash",
                "stream": True,
                "messages": [{"role": "user", "content": "Why is JWT auth failing?"}],
            },
        )
        assert resp1.status_code == 200
        body_text = resp1.text

        # Parse emitted SSE events in order.
        parsed_events: list[dict] = []
        for block in body_text.strip().split("\n\n"):
            for line in block.splitlines():
                if line.startswith("data: "):
                    parsed_events.append(json.loads(line[6:]))

        thinking_deltas = [
            e["delta"]["thinking"]
            for e in parsed_events
            if e.get("type") == "content_block_delta" and e["delta"].get("type") == "thinking_delta"
        ]
        summary_text = "".join(thinking_deltas)
        assert "I'm inspecting auth_middleware.py" in summary_text
        assert "[SKIP]" not in summary_text
        assert "2 + 2" not in summary_text

        # Signature delta must appear after all thinking deltas and before block 0 stop.
        sig_idx = next(
            i for i, e in enumerate(parsed_events)
            if e.get("type") == "content_block_delta" and e["delta"].get("type") == "signature_delta"
        )
        last_think_idx = max(
            i for i, e in enumerate(parsed_events)
            if e.get("type") == "content_block_delta" and e["delta"].get("type") == "thinking_delta"
        )
        stop0_idx = next(
            i for i, e in enumerate(parsed_events)
            if e.get("type") == "content_block_stop" and e.get("index") == 0
        )
        assert last_think_idx < sig_idx < stop0_idx

        # Text delta must remain untouched.
        text_deltas = [
            e["delta"]["text"]
            for e in parsed_events
            if e.get("type") == "content_block_delta" and e["delta"].get("type") == "text_delta"
        ]
        assert "".join(text_deltas) == "Found the clock skew bug."

        # Summarizer must have inherited both API key and session header.
        assert captured_summarizer_headers
        assert captured_summarizer_headers[0].get("authorization") == "Bearer go-secret-key"
        assert captured_summarizer_headers[0].get("x-opencode-session") == "ses_test123"

        # Turn 2: Client replays summarized thinking + signature -> proxy must restore original raw CoT!
        resp2 = await client.post(
            "/v1/messages",
            headers={"x-api-key": "go-secret-key"},
            json={
                "model": "deepseek-v4.1-flash",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Why is JWT auth failing?"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": summary_text, "signature": "sig_abc123"},
                            {"type": "text", "text": "Found the clock skew bug."},
                        ],
                    },
                    {"role": "user", "content": "Please fix it."},
                ],
            },
        )
        assert resp2.status_code == 200
        replayed_block = captured_upstream_bodies[-1]["messages"][1]["content"][0]
        assert replayed_block["thinking"] == full_raw_cot
        assert replayed_block["signature"] == "sig_abc123"

    await up_client.aclose()
    await sum_client.aclose()


@pytest.mark.asyncio
async def test_openai_e2e_streaming_and_shadow_replay(tmp_path: Path) -> None:
    captured_upstream_bodies: list[dict] = []
    raw_reasoning = (
        "Let me check the database connection pool configuration in db.py to see why timeouts happen "
        "under concurrent requests.\n\nWait, the pool size is only 2 while workers are 8!"
    )

    async def fake_upstream(request: httpx.Request) -> httpx.Response:
        captured_upstream_bodies.append(json.loads(request.content.decode("utf-8")))

        async def _stream():
            chunks = [
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": raw_reasoning[:95]}, "finish_reason": None}],
                },
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "delta": {"reasoning_content": raw_reasoning[95:]}, "finish_reason": None}],
                },
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "delta": {"content": "Increase pool_size in db.py."}, "finish_reason": None}],
                },
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
            for c in chunks:
                yield f"data: {json.dumps(c)}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_AsyncBytesStream(_stream()))

    settings = Settings(
        upstream_anthropic_url="http://upstream-anthropic.local",
        upstream_openai_url="http://upstream-openai.local",
        summarizer_mode="mock",
        summary_style="zh_wozai",
        chunk_min_chars=60,
        chunk_soft_chars=120,
        chunk_hard_chars=400,
        final_flush_timeout_sec=2.0,
        trace_log_dir=tmp_path,
        state_file=tmp_path / "state.json",
    )
    up_client = httpx.AsyncClient(transport=httpx.MockTransport(fake_upstream))
    app = create_app(
        settings,
        upstream_client=up_client,
        state_path=tmp_path / "state.json",
        shadow_db_path=tmp_path / "shadow.db",
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.local") as client:
        resp1 = await client.post(
            "/openai/v1/chat/completions",
            headers={"Authorization": "Bearer go-key"},
            json={
                "model": "deepseek-v4.1-flash",
                "stream": True,
                "messages": [{"role": "user", "content": "Why are DB queries timing out?"}],
            },
        )
        assert resp1.status_code == 200
        reasoning_out = []
        content_out = []
        for line in resp1.text.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            delta = obj["choices"][0]["delta"]
            if delta.get("reasoning_content"):
                reasoning_out.append(delta["reasoning_content"])
            if delta.get("content"):
                content_out.append(delta["content"])

        summary_str = "".join(reasoning_out)
        assert summary_str.startswith("我在")
        assert "".join(content_out) == "Increase pool_size in db.py."

        # Turn 2: Shadow replay restores full raw reasoning_content.
        resp2 = await client.post(
            "/openai/v1/chat/completions",
            headers={"Authorization": "Bearer go-key"},
            json={
                "model": "deepseek-v4.1-flash",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Why are DB queries timing out?"},
                    {"role": "assistant", "reasoning_content": summary_str, "content": "Increase pool_size in db.py."},
                    {"role": "user", "content": "Apply that change."},
                ],
            },
        )
        assert resp2.status_code == 200
        assert captured_upstream_bodies[-1]["messages"][1]["reasoning_content"] == raw_reasoning

        # Verify profiles CRUD, live config hot-update, status, and traces.
        p_add = await client.post(
            "/_proxy/profiles",
            json={
                "name": "go-work",
                "api_key": "sk-work-secret-1234",
                "openai_base_url": "http://upstream-openai.local",
                "anthropic_base_url": "http://upstream-anthropic.local",
                "activate": True,
            },
        )
        assert p_add.status_code == 200
        assert p_add.json()["active_profile"] == "go-work"

        cfg_upd = await client.post(
            "/_proxy/config",
            json={"summary_style": "en_im", "thinking_model": "glm-5.4", "reasoning_effort_override": "high"},
        )
        assert cfg_upd.status_code == 200
        assert cfg_upd.json()["summary_style"] == "en_im"
        assert cfg_upd.json()["thinking_model"] == "glm-5.4"

        status_r = await client.get("/_proxy/status")
        assert status_r.status_code == 200
        assert status_r.json()["shadow_cache_size"] >= 1
        assert status_r.json()["total_requests"] >= 2

        traces = await client.get("/_proxy/traces")
        assert traces.status_code == 200
        assert len(traces.json()["traces"]) >= 1

    await up_client.aclose()


@pytest.mark.asyncio
async def test_markdown_paragraph_break_and_sqlite_restart_replay(tmp_path: Path) -> None:
    from cot_proxy.shadow_cache import ShadowCoTCache

    db_path = tmp_path / "shadow_persist.db"
    c1 = ShadowCoTCache(db_path=db_path)
    summary_with_md_breaks = "我在检查 auth.py 里的配置。\n\n我在定位 JWT 过期时间单位问题。"
    raw_original = "First I inspect auth.py...\n\nWait, exp is in ms not seconds!"
    c1.store(raw_thinking=raw_original, summary_text=summary_with_md_breaks, signature="sig_999")
    c1.close()

    # Simulate a full proxy restart opening the same SQLite DB.
    c2 = ShadowCoTCache(db_path=db_path)
    # Simulate client collapsing \n\n to single \n or space when replaying history.
    req_body = {
        "messages": [
            {"role": "user", "content": "fix jwt"},
            {
                "role": "assistant",
                "reasoning_content": "我在检查 auth.py 里的配置。\n我在定位 JWT 过期时间单位问题。",
                "content": "Done.",
            },
            {"role": "user", "content": "continue"},
        ]
    }
    restored = c2.restore_openai_messages(req_body)
    assert restored == 1
    assert c2.hits == 1
    assert c2.misses == 0
    assert req_body["messages"][1]["reasoning_content"] == raw_original
    c2.close()


@pytest.mark.asyncio
async def test_hybrid_format_cooldown_and_gpt_unroll() -> None:
    from cot_proxy.summarizer import normalize_hybrid_output
    from pipeline.distill_with_gpt import unroll_window_to_sft

    # 1. Normal header allowed when steps_since_header >= 2
    out1, hdr1, sent1 = normalize_hybrid_output(
        "**排查 JWT 校验逻辑**\n我在检查 auth_middleware.py 的 token 解析流程。",
        current_stage="",
        steps_since_header=99,
        min_steps_between_headers=2,
        display_mode="zh_hybrid",
    )
    assert out1 == "**排查 JWT 校验逻辑**\n我在检查 auth_middleware.py 的 token 解析流程。"
    assert hdr1 == "排查 JWT 校验逻辑"

    # 2. Non-pivot header blocked during cooldown (steps_since_header=0), body still emitted
    out2, hdr2, sent2 = normalize_hybrid_output(
        "**继续检查配置**\n我在核对测试夹具里的过期时间格式。",
        recent_updates=[sent1 or ""],
        current_stage=hdr1 or "",
        steps_since_header=0,
        min_steps_between_headers=2,
        display_mode="zh_hybrid",
    )
    assert hdr2 is None
    assert out2 == "我在核对测试夹具里的过期时间格式。"

    # 3. Pivot header ("转折：...") bypasses cooldown!
    out3, hdr3, _ = normalize_hybrid_output(
        "**转折：改查时间戳单位**\n我在重新核对过期时间判断，发现毫秒与秒混用。",
        recent_updates=[sent1 or "", sent2 or ""],
        current_stage=hdr1 or "",
        steps_since_header=1,
        min_steps_between_headers=2,
        display_mode="zh_hybrid",
    )
    assert hdr3 == "转折：改查时间戳单位"
    assert out3 and out3.startswith("**转折：改查时间戳单位**\n我在")

    # 4. GPT causal window unrolling produces exact ChatML SFT examples
    win = {
        "window_id": "deepseek__demo__w0",
        "split": "train",
        "family": "deepseek",
        "source": "swebench_raw",
        "user_intent": "Fix JWT auth bug",
        "chunks": ["chunk 0 raw text", "chunk 1 filler", "chunk 2 pivot"],
    }
    teacher = {
        "steps": [
            {"chunk_idx": 0, "action": "PHASE", "header": "排查鉴权流程", "summary": "我在检查 auth.py 的校验入口。"},
            {"chunk_idx": 1, "action": "SKIP", "header": "", "summary": ""},
            {"chunk_idx": 2, "action": "PHASE", "header": "转折：修正时间单位", "summary": "我在发现 exp 单位是毫秒后调整换算逻辑。"},
        ]
    }
    exs = unroll_window_to_sft(win, teacher)
    assert len(exs) == 3
    assert [e["action"] for e in exs] == ["PHASE", "SKIP", "PHASE"]
    assert "当前阶段：排查鉴权流程" in exs[2]["messages"][1]["content"]
    assert exs[1]["messages"][2]["content"] == "[SKIP]"


@pytest.mark.asyncio
async def test_tui_headless_mount() -> None:
    from cot_proxy.tui import CoTProxyTUI

    tui = CoTProxyTUI(proxy_url="http://127.0.0.1:19999")
    async with tui.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert tui.query_one("#status-banner") is not None
        assert tui.query_one("#btn-start-1b") is not None
        assert tui.query_one("#btn-preset-local-1b") is not None
        assert tui.query_one("#btn-preset-local-2b") is not None
        assert tui.query_one("#profiles-table") is not None
        assert tui.query_one("#traces-table") is not None


@pytest.mark.asyncio
async def test_minicpm5_hybrid_projection_into_wozai_and_outline(tmp_path: Path) -> None:
    async def fake_minicpm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Must always prompt using zh_hybrid template & enable_thinking=False for local MiniCPM5
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "当前阶段：" in body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "**排查连接池超限**\n我在检查 db.py 里的最大连接数配置。"
                        }
                    }
                ]
            },
        )

    from cot_proxy.summarizer import SummaryState

    for style, expected in (
        ("zh_hybrid", "**排查连接池超限**\n\n我在检查 db.py 里的最大连接数配置。"),
        ("zh_wozai", "我在检查 db.py 里的最大连接数配置。"),
        ("zh_outline", "**排查连接池超限**"),
    ):
        settings = Settings(
            summarizer_mode="llm",
            summarizer_base_url="http://127.0.0.1:8081/v1",
            summarizer_api_key="local",
            summarizer_model="minicpm5-1b-cot-summary",
            summarizer_disable_thinking=True,
            summarizer_reasoning_effort="",
            summary_style=style,
            trace_log_dir=tmp_path,
            state_file=tmp_path / f"state_{style}.json",
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake_minicpm))
        summ = IncrementalSummarizer(settings, client=client)
        st = SummaryState(user_intent="debug db pool")
        out = [p async for p in summ.summarize_stream_live("checking pool_size in db.py", st)]
        assert "".join(out) == expected
        await client.aclose()
