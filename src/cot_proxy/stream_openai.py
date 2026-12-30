from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone

import httpx

from cot_proxy.config import Settings
from cot_proxy.pipeline import CoTSummaryPipeline
from cot_proxy.shadow_cache import ShadowCoTCache, TraceRecord, TraceRecorder
from cot_proxy.sse import format_openai_sse, iter_sse_events
from cot_proxy.summarizer import IncrementalSummarizer, SummarizerAuth


async def transform_openai_sse(
    *,
    upstream_response: httpx.Response,
    settings: Settings,
    summarizer: IncrementalSummarizer,
    shadow_cache: ShadowCoTCache,
    trace_recorder: TraceRecorder,
    user_intent: str,
    model_name: str,
    summarizer_auth: SummarizerAuth | None = None,
) -> AsyncIterator[bytes]:
    """Intercept OpenAI `delta.reasoning_content` / `delta.reasoning` and stream `I'm ...` updates."""
    out_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def _pump() -> None:
        active_pipeline: CoTSummaryPipeline | None = None
        reasoning_field = "reasoning_content"
        chunk_id = "chatcmpl-cot-proxy"
        chunk_created = int(time.time())
        chunk_model = model_name
        role_sent = False

        async def _finalize_reasoning() -> None:
            nonlocal active_pipeline
            if active_pipeline is None:
                return
            await active_pipeline.finish()
            if settings.enable_shadow_replay:
                shadow_cache.store(
                    raw_thinking=active_pipeline.raw_thinking,
                    summary_text=active_pipeline.emitted_summary,
                    signature=None,
                )
            trace_recorder.record(
                TraceRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    protocol="openai",
                    model=chunk_model,
                    user_intent=user_intent,
                    raw_thinking=active_pipeline.raw_thinking,
                    emitted_summary=active_pipeline.emitted_summary,
                    raw_chars=len(active_pipeline.raw_thinking),
                    summary_chars=len(active_pipeline.emitted_summary),
                    chunks_summarized=active_pipeline.chunks_summarized,
                    chunks_skipped=active_pipeline.chunks_skipped,
                    coalesced_merges=active_pipeline.coalesced_merges,
                    first_summary_latency_ms=active_pipeline.first_summary_latency_ms,
                    chunks=active_pipeline.chunk_records,
                )
            )
            active_pipeline = None

        try:
            async for sse_evt in iter_sse_events(upstream_response):
                data_str = sse_evt.data.strip()
                if not data_str:
                    await out_queue.put(sse_evt.to_bytes())
                    continue
                if data_str == "[DONE]":
                    await _finalize_reasoning()
                    await out_queue.put(b"data: [DONE]\n\n")
                    continue

                try:
                    payload = json.loads(data_str)
                except json.JSONDecodeError:
                    await out_queue.put(sse_evt.to_bytes())
                    continue

                if payload.get("id"):
                    chunk_id = payload["id"]
                if payload.get("created"):
                    chunk_created = payload["created"]
                if payload.get("model"):
                    chunk_model = payload["model"]

                choices = payload.get("choices") or []
                if not choices:
                    if active_pipeline is not None and payload.get("usage"):
                        await _finalize_reasoning()
                    await out_queue.put(sse_evt.to_bytes())
                    continue

                choice0 = choices[0]
                delta = choice0.get("delta") or {}

                # Detect which reasoning field upstream uses.
                raw_reason = None
                if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                    reasoning_field = "reasoning_content"
                    raw_reason = delta["reasoning_content"]
                elif isinstance(delta.get("reasoning"), str) and delta["reasoning"]:
                    reasoning_field = "reasoning"
                    raw_reason = delta["reasoning"]

                has_visible_output = bool(
                    delta.get("content")
                    or delta.get("tool_calls")
                    or choice0.get("finish_reason") is not None
                )

                if raw_reason:
                    if active_pipeline is None:

                        async def _emit(delta_text: str) -> None:
                            nonlocal role_sent
                            out_delta: dict[str, str] = {reasoning_field: delta_text}
                            if not role_sent:
                                out_delta["role"] = "assistant"
                                role_sent = True
                            out_payload = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": chunk_created,
                                "model": chunk_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": out_delta,
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            await out_queue.put(format_openai_sse(out_payload))

                        active_pipeline = CoTSummaryPipeline(
                            settings=settings,
                            summarizer=summarizer,
                            user_intent=user_intent,
                            emit_delta=_emit,
                            auth=summarizer_auth,
                        )
                        active_pipeline.start()

                    active_pipeline.feed(raw_reason)

                    if not has_visible_output:
                        continue

                    # Rare case: same chunk carries both reasoning and visible content/tool_calls.
                    await _finalize_reasoning()
                    cleaned_payload = json.loads(data_str)
                    c_delta = cleaned_payload["choices"][0].get("delta") or {}
                    c_delta.pop("reasoning_content", None)
                    c_delta.pop("reasoning", None)
                    if role_sent and c_delta.get("role") == "assistant":
                        c_delta.pop("role", None)
                    await out_queue.put(format_openai_sse(cleaned_payload))
                    continue

                # Non-reasoning chunk: finalize active reasoning before emitting visible content/tools.
                if active_pipeline is not None and has_visible_output:
                    await _finalize_reasoning()
                    if role_sent and delta.get("role") == "assistant":
                        cleaned_payload = json.loads(data_str)
                        cleaned_payload["choices"][0]["delta"].pop("role", None)
                        await out_queue.put(format_openai_sse(cleaned_payload))
                        continue

                if delta.get("role") == "assistant":
                    role_sent = True
                await out_queue.put(sse_evt.to_bytes())

            await _finalize_reasoning()
        finally:
            if active_pipeline is not None:
                if settings.enable_shadow_replay and active_pipeline.raw_thinking:
                    shadow_cache.store(
                        raw_thinking=active_pipeline.raw_thinking,
                        summary_text=active_pipeline.emitted_summary,
                        signature=None,
                    )
                await active_pipeline.abort()
            await out_queue.put(None)

    pump_task = asyncio.create_task(_pump())
    try:
        while True:
            item = await out_queue.get()
            if item is None:
                break
            yield item
    finally:
        if not pump_task.done():
            pump_task.cancel()
        try:
            await pump_task
        except asyncio.CancelledError:
            pass
