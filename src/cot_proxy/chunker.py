from __future__ import annotations

import re
import time
from dataclasses import dataclass, field


# Common reasoning transition markers in DeepSeek / English CoT after a paragraph break.
_PIVOT_RE = re.compile(
    r"\n\n(?=(?:Wait\b|Actually\b|Hold on\b|Hmm\b|Let me\b|Let's\b|Now\b|Next\b|Okay\b|Alternatively\b|Looking at\b|Checking\b|So\b|However\b|But\b))",
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r"[.!?](?=\s+[A-Z0-9`\"']|\n|$)")


def _is_inside_code_fence(text: str) -> bool:
    """Return True if triple-backtick code fences are currently unbalanced."""
    return text.count("```") % 2 == 1


@dataclass
class StreamingCoTChunker:
    """Boundary-aware streaming chunker shared between Phase 0 proxy and Phase 1 offline slicer."""

    min_chars: int = 240
    soft_chars: int = 650
    hard_chars: int = 1500
    idle_flush_sec: float = 2.5
    idle_min_chars: int = 140

    _buf: str = field(default="", init=False, repr=False)
    _last_push_ts: float = field(default=0.0, init=False, repr=False)

    @property
    def buffered_chars(self) -> int:
        return len(self._buf)

    def push(self, delta: str, now: float | None = None) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        self._last_push_ts = time.monotonic() if now is None else now

        emitted: list[str] = []
        while True:
            split_idx = self._find_split_index(self._buf)
            if split_idx is None:
                break
            chunk = self._buf[:split_idx].strip()
            self._buf = self._buf[split_idx:].lstrip()
            if chunk:
                emitted.append(chunk)
        return emitted

    def flush_idle(self, now: float | None = None) -> str | None:
        if not self._buf.strip() or len(self._buf.strip()) < self.idle_min_chars:
            return None
        current = time.monotonic() if now is None else now
        if self._last_push_ts <= 0.0 or (current - self._last_push_ts) < self.idle_flush_sec:
            return None

        # Prefer splitting at a clean boundary if available; otherwise flush entire buffer.
        split_idx = self._find_soft_boundary(self._buf, min_pos=max(60, self.idle_min_chars // 2))
        if split_idx is not None:
            chunk = self._buf[:split_idx].strip()
            self._buf = self._buf[split_idx:].lstrip()
            return chunk or None

        chunk = self._buf.strip()
        self._buf = ""
        return chunk or None

    def flush_all(self) -> str | None:
        chunk = self._buf.strip()
        self._buf = ""
        return chunk or None

    def _find_split_index(self, buf: str) -> int | None:
        n = len(buf)
        if n < self.min_chars:
            return None

        # 1. Pivot split: catch reasoning transitions quickly once min_chars is met.
        for match in _PIVOT_RE.finditer(buf):
            idx = match.start()
            if idx >= self.min_chars and not _is_inside_code_fence(buf[:idx]):
                return match.end()

        # 2. Soft threshold: split at paragraph break or clean sentence end.
        if n >= self.soft_chars:
            soft_idx = self._find_soft_boundary(buf, min_pos=self.min_chars)
            if soft_idx is not None:
                return soft_idx

        # 3. Hard ceiling: force split at a safe boundary so latency never stalls.
        if n >= self.hard_chars:
            return self._find_hard_boundary(buf)

        return None

    def _find_soft_boundary(self, buf: str, min_pos: int) -> int | None:
        # Prefer the latest double-newline not inside a code fence.
        search_pos = len(buf)
        while True:
            idx = buf.rfind("\n\n", min_pos, search_pos)
            if idx == -1:
                break
            if not _is_inside_code_fence(buf[:idx]):
                return idx + 2
            search_pos = idx

        # Otherwise split at the latest clean sentence boundary once noticeably past soft_chars.
        if len(buf) >= int(self.soft_chars * 1.15) or min_pos < self.min_chars:
            candidates = [
                m.end()
                for m in _SENTENCE_END_RE.finditer(buf)
                if m.end() >= min_pos and not _is_inside_code_fence(buf[: m.end()])
            ]
            if candidates:
                return candidates[-1]
        return None

    def _find_hard_boundary(self, buf: str) -> int:
        window = buf[: self.hard_chars]
        min_pos = self.hard_chars // 2

        idx = window.rfind("\n\n", min_pos)
        if idx != -1:
            return idx + 2

        idx = window.rfind("\n", min_pos)
        if idx != -1:
            return idx + 1

        idx = window.rfind(" ", min_pos)
        if idx != -1:
            return idx + 1

        return self.hard_chars


def slice_full_cot(
    raw_cot: str,
    *,
    min_chars: int = 240,
    soft_chars: int = 650,
    hard_chars: int = 1500,
    step_chars: int = 24,
) -> list[str]:
    """Deterministically slice a complete CoT using the exact streaming chunker logic."""
    chunker = StreamingCoTChunker(
        min_chars=min_chars,
        soft_chars=soft_chars,
        hard_chars=hard_chars,
    )
    chunks: list[str] = []
    for i in range(0, len(raw_cot), step_chars):
        chunks.extend(chunker.push(raw_cot[i : i + step_chars], now=0.0))
    tail = chunker.flush_all()
    if tail:
        chunks.append(tail)
    return chunks
