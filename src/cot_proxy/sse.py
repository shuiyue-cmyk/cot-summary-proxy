from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx


@dataclass
class SSEEvent:
    event: str | None
    data: str
    raw_lines: list[str]

    def to_bytes(self) -> bytes:
        return ("\n".join(self.raw_lines) + "\n\n").encode("utf-8")


async def iter_sse_events(response: httpx.Response) -> AsyncIterator[SSEEvent]:
    """Parse an httpx streaming response into discrete SSE events without losing formatting."""
    event_name: str | None = None
    data_lines: list[str] = []
    raw_lines: list[str] = []

    async for line in response.aiter_lines():
        if line == "":
            if raw_lines:
                yield SSEEvent(
                    event=event_name,
                    data="\n".join(data_lines),
                    raw_lines=raw_lines,
                )
                event_name = None
                data_lines = []
                raw_lines = []
            continue

        raw_lines.append(line)
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)

    if raw_lines:
        yield SSEEvent(
            event=event_name,
            data="\n".join(data_lines),
            raw_lines=raw_lines,
        )


def format_anthropic_sse(event_name: str, payload: dict) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def format_openai_sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
