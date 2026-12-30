from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import datetime, timezone

import httpx

from cot_proxy.config import Settings
from cot_proxy.pipeline import CoTSummaryPipeline
from cot_proxy.shadow_cache import ShadowCoTCache, TraceRecord, TraceRecorder
from cot_proxy.sse import format_anthropic_sse, iter_sse_events
from cot_proxy.summarizer import IncrementalSummarizer, SummarizerAuth


async def transform_anthropic_sse(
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
    """Intercept Anthropic `thinking_delta` blocks and replace them live with `I'm ...` updates."""
    out_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def _pump() -> None:
        active_pipeline: CoTSummaryPipeline | None = None
        active_index: int | None = None
        signature_parts: list[str] = []
        buffered_post_events: list[bytes] = []

        async def _finalize_thinking_block() -> None:
            nonlocal active_pipeline, active_index, signature_parts, buffered_post_events
            if active_pipeline is None:
                return
            await active_pipeline.finish()
            full_signature = "".join(signature_parts) or None
            if settings.enable_shadow_replay:
                shadow_cache.store(
                    raw_thinking=active_pipeline.raw_thinking,
                    summary_text=active_pipeline.emitted_summary,
                    signature=full_signature,
                )
            trace_recorder.record(
                TraceRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    protocol="anthropic",
                    model=model_name,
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
            for raw_evt in buffered_post_events:
                await out_queue.put(raw_evt)
            buffered_post_events = []
            signature_parts = []
            active_pipeline = None
            active_index = None

        try:
            async for sse_evt in iter_sse_events(upstream_response):
                if not sse_evt.data:
                    await out_queue.put(sse_evt.to_bytes())
                    continue

                try:
                    payload = json.loads(sse_evt.data)
                except json.JSONDecodeError:
                    await out_queue.put(sse_evt.to_bytes())
                    continue

                ev_type = payload.get("type") or sse_evt.event

                if ev_type == "content_block_start":
                    block = payload.get("content_block") or {}
                    if block.get("type") == "thinking":
                        await _finalize_thinking_block()
                        active_index = payload.get("index", 0)
                        initial_thinking = block.get("thinking") or ""
                        if initial_thinking:
                            block = dict(block)
                            block["thinking"] = ""
                            payload = dict(payload)
                            payload["content_block"] = block
                            await out_queue.put(format_anthropic_sse("content_block_start", payload))
                        else:
                            await out_queue.put(sse_evt.to_bytes())

                        idx_captured = active_index

                        async def _emit(delta_text: str, block_idx: int = idx_captured) -> None:
                            await out_queue.put(
                                format_anthropic_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": block_idx,
                                        "delta": {
                                            "type": "thinking_delta",
                                            "thinking": delta_text,
                                        },
                                    },
                                )
                            )

                        active_pipeline = CoTSummaryPipeline(
                            settings=settings,
                            summarizer=summarizer,
                            user_intent=user_intent,
                            emit_delta=_emit,
                            auth=summarizer_auth,
                        )
                        active_pipeline.start()
                        if initial_thinking:
                            active_pipeline.feed(initial_thinking)
                        continue
                    else:
                        await _finalize_thinking_block()
                        await out_queue.put(sse_evt.to_bytes())
                        continue

                if ev_type == "content_block_delta" and active_pipeline is not None and payload.get("index") == active_index:
                    delta = payload.get("delta") or {}
                    delta_type = delta.get("type")
                    if delta_type == "thinking_delta":
                        active_pipeline.feed(delta.get("thinking") or "")
                        continue
                    if delta_type == "signature_delta":
                        signature_parts.append(delta.get("signature") or "")
                        buffered_post_events.append(sse_evt.to_bytes())
                        continue

                if ev_type == "content_block_stop" and active_pipeline is not None and payload.get("index") == active_index:
                    await _finalize_thinking_block()
                    await out_queue.put(sse_evt.to_bytes())
                    continue

                if ev_type in ("message_delta", "message_stop"):
                    await _finalize_thinking_block()

                await out_queue.put(sse_evt.to_bytes())

            await _finalize_thinking_block()
        finally:
            if active_pipeline is not None:
                if settings.enable_shadow_replay and active_pipeline.raw_thinking:
                    shadow_cache.store(
                        raw_thinking=active_pipeline.raw_thinking,
                        summary_text=active_pipeline.emitted_summary,
                        signature="".join(signature_parts) or None,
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
