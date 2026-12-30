from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from cot_proxy.chunker import StreamingCoTChunker
from cot_proxy.config import Settings
from cot_proxy.shadow_cache import ChunkRecord
from cot_proxy.summarizer import IncrementalSummarizer, SummarizerAuth, SummaryState


class CoTSummaryPipeline:
    """Async streaming pipeline with chunk coalescing, idle flushing, and bounded final flush."""

    def __init__(
        self,
        *,
        settings: Settings,
        summarizer: IncrementalSummarizer,
        user_intent: str,
        emit_delta: Callable[[str], Awaitable[None]],
        auth: SummarizerAuth | None = None,
    ) -> None:
        self._settings = settings
        self._summarizer = summarizer
        self._emit_delta = emit_delta
        self._auth = auth
        self._state = SummaryState(user_intent=user_intent)
        self._chunker = StreamingCoTChunker(
            min_chars=settings.chunk_min_chars,
            soft_chars=settings.chunk_soft_chars,
            hard_chars=settings.chunk_hard_chars,
            idle_flush_sec=settings.chunk_idle_flush_sec,
            idle_min_chars=settings.chunk_idle_min_chars,
        )

        self._pending_chunks: list[str] = []
        self._wake = asyncio.Event()
        self._eof = False
        self._worker_task: asyncio.Task[None] | None = None

        self.raw_thinking_parts: list[str] = []
        self.emitted_parts: list[str] = []
        self.chunk_records: list[ChunkRecord] = []
        self.chunks_summarized = 0
        self.chunks_skipped = 0
        self.coalesced_merges = 0
        self._start_ts = time.monotonic()
        self.first_summary_latency_ms: float | None = None

    @property
    def raw_thinking(self) -> str:
        return "".join(self.raw_thinking_parts)

    @property
    def emitted_summary(self) -> str:
        return "".join(self.emitted_parts)

    def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker_loop())

    def feed(self, delta: str) -> None:
        if not delta:
            return
        self.raw_thinking_parts.append(delta)
        ready = self._chunker.push(delta)
        if ready:
            self._pending_chunks.extend(ready)
            self._wake.set()

    async def finish(self) -> None:
        tail = self._chunker.flush_all()
        if tail:
            self._pending_chunks.append(tail)
        self._eof = True
        self._wake.set()

        if self._worker_task is None:
            return

        timeout = self._settings.final_flush_timeout_sec
        try:
            await asyncio.wait_for(asyncio.shield(self._worker_task), timeout=timeout)
        except asyncio.TimeoutError:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        finally:
            self._worker_task = None
            # Emit trailing paragraph break so clients that merge consecutive tool-call thinking
            # blocks (e.g. OpenCode) never glue the next turn's bold header onto the previous line.
            if self.emitted_parts and not "".join(self.emitted_parts[-2:]).endswith("\n\n"):
                trail = "\n\n"
                self.emitted_parts.append(trail)
                await self._emit_delta(trail)

    async def abort(self) -> None:
        self._eof = True
        self._wake.set()
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def _worker_loop(self) -> None:
        poll_interval = max(0.25, min(0.5, self._settings.chunk_idle_flush_sec / 2.0))
        while True:
            if not self._pending_chunks:
                if self._eof:
                    return
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=poll_interval)
                except asyncio.TimeoutError:
                    idle_chunk = self._chunker.flush_idle()
                    if idle_chunk:
                        self._pending_chunks.append(idle_chunk)
                continue

            # Dynamic coalescing: drain all queued chunks at once so backlog never grows unbounded.
            batch = self._pending_chunks[:]
            self._pending_chunks.clear()
            merged_count = len(batch)
            if merged_count > 1:
                self.coalesced_merges += merged_count - 1
            combined_chunk = "\n\n".join(batch)

            # On final chunk, force at least one summary line if nothing has been emitted yet
            # and there was non-trivial thinking.
            allow_skip = True
            if self._eof and not self.emitted_parts and len(self.raw_thinking.strip()) >= 80:
                allow_skip = False

            t0 = time.monotonic()
            emitted_this_chunk: list[str] = []
            need_separator = bool(self.emitted_parts)
            async for piece in self._summarizer.summarize_stream_live(
                combined_chunk,
                self._state,
                allow_skip=allow_skip,
                auth=self._auth,
            ):
                if piece:
                    if need_separator:
                        # Use blank line (\n\n) so Markdown renderers (OpenCode / Claude Code) break lines visibly.
                        sep = "\n\n"
                        self.emitted_parts.append(sep)
                        await self._emit_delta(sep)
                        need_separator = False
                    if self.first_summary_latency_ms is None:
                        self.first_summary_latency_ms = round((time.monotonic() - self._start_ts) * 1000.0, 1)
                    emitted_this_chunk.append(piece)
                    self.emitted_parts.append(piece)
                    await self._emit_delta(piece)

            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            line_text = "".join(emitted_this_chunk).strip() or None
            if line_text:
                self.chunks_summarized += 1
            else:
                self.chunks_skipped += 1

            self.chunk_records.append(
                ChunkRecord(
                    index=self._state.chunk_index,
                    raw_chunk=combined_chunk,
                    merged_count=merged_count,
                    emitted_summary=line_text,
                    latency_ms=latency_ms,
                )
            )
            self._state.chunk_index += 1
