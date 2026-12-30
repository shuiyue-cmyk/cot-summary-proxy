from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

_WHITESPACE_RE = re.compile(r"\s+")


def _canonical_text_hash(text: str) -> str:
    """Hash text after collapsing all whitespace so newline normalization never breaks replay."""
    normalized = _WHITESPACE_RE.sub(" ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class ShadowEntry:
    raw_thinking: str
    summary_text: str
    signature: str | None = None
    created_at: float = 0.0


class ShadowCoTCache:
    """SQLite-backed LRU cache so multi-turn replay restores untouched CoT even across proxy restarts."""

    def __init__(self, max_entries: int = 4096, db_path: Path | None = None) -> None:
        self._max_entries = max_entries
        self._db_path = db_path
        self._by_summary_hash: OrderedDict[str, ShadowEntry] = OrderedDict()
        self._by_signature: OrderedDict[str, ShadowEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            self._init_db(db_path)

    def _init_db(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS shadow_cot (
                summary_hash TEXT PRIMARY KEY,
                signature TEXT,
                raw_thinking TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_shadow_sig ON shadow_cot(signature)")
        conn.commit()
        self._conn = conn

        # Warm memory cache with recent entries.
        rows = conn.execute(
            "SELECT summary_hash, signature, raw_thinking, summary_text, created_at "
            "FROM shadow_cot ORDER BY created_at DESC LIMIT ?",
            (self._max_entries,),
        ).fetchall()
        for summary_hash, sig, raw_thinking, summary_text, created_at in reversed(rows):
            entry = ShadowEntry(
                raw_thinking=raw_thinking,
                summary_text=summary_text,
                signature=sig,
                created_at=created_at,
            )
            if summary_hash and not summary_hash.startswith("sigonly:"):
                self._by_summary_hash[summary_hash] = entry
            if sig:
                self._by_signature[sig] = entry

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def store(self, *, raw_thinking: str, summary_text: str, signature: str | None = None) -> None:
        if not raw_thinking:
            return
        now = time.time()
        entry = ShadowEntry(
            raw_thinking=raw_thinking,
            summary_text=summary_text,
            signature=signature,
            created_at=now,
        )
        key: str | None = None
        if summary_text.strip():
            key = _canonical_text_hash(summary_text)
            self._by_summary_hash[key] = entry
            self._by_summary_hash.move_to_end(key)
            while len(self._by_summary_hash) > self._max_entries:
                self._by_summary_hash.popitem(last=False)

        if signature:
            self._by_signature[signature] = entry
            self._by_signature.move_to_end(signature)
            while len(self._by_signature) > self._max_entries:
                self._by_signature.popitem(last=False)

        if self._conn is not None and (key or signature):
            db_key = key or f"sigonly:{hashlib.sha256((signature or '').encode('utf-8')).hexdigest()}"
            self._conn.execute(
                """
                INSERT INTO shadow_cot (summary_hash, signature, raw_thinking, summary_text, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(summary_hash) DO UPDATE SET
                    signature = COALESCE(excluded.signature, shadow_cot.signature),
                    raw_thinking = excluded.raw_thinking,
                    summary_text = excluded.summary_text,
                    created_at = excluded.created_at
                """,
                (db_key, signature, raw_thinking, summary_text, now),
            )
            self._conn.commit()

    def lookup(self, *, summary_text: str | None = None, signature: str | None = None) -> ShadowEntry | None:
        if signature and signature in self._by_signature:
            self._by_signature.move_to_end(signature)
            return self._by_signature[signature]
        if summary_text and summary_text.strip():
            key = _canonical_text_hash(summary_text)
            if key in self._by_summary_hash:
                self._by_summary_hash.move_to_end(key)
                return self._by_summary_hash[key]

        # Fallback query against SQLite in case of older entry beyond warm cache.
        if self._conn is not None:
            row = None
            if signature:
                row = self._conn.execute(
                    "SELECT raw_thinking, summary_text, signature, created_at FROM shadow_cot WHERE signature = ? ORDER BY created_at DESC LIMIT 1",
                    (signature,),
                ).fetchone()
            if row is None and summary_text and summary_text.strip():
                key = _canonical_text_hash(summary_text)
                row = self._conn.execute(
                    "SELECT raw_thinking, summary_text, signature, created_at FROM shadow_cot WHERE summary_hash = ? LIMIT 1",
                    (key,),
                ).fetchone()
            if row is not None:
                return ShadowEntry(
                    raw_thinking=row[0],
                    summary_text=row[1],
                    signature=row[2],
                    created_at=row[3],
                )
        return None

    def restore_anthropic_messages(self, body: dict) -> int:
        messages = body.get("messages")
        if not isinstance(messages, list):
            return 0
        restored = 0
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "thinking":
                    continue
                val = block.get("thinking")
                sig = block.get("signature")
                if not (isinstance(val, str) and val.strip()) and not sig:
                    continue
                entry = self.lookup(summary_text=val if isinstance(val, str) else None, signature=sig)
                if entry is not None:
                    block["thinking"] = entry.raw_thinking
                    if entry.signature and not block.get("signature"):
                        block["signature"] = entry.signature
                    restored += 1
                    self.hits += 1
                else:
                    self.misses += 1
        return restored

    def restore_openai_messages(self, body: dict) -> int:
        messages = body.get("messages")
        if not isinstance(messages, list):
            return 0
        restored = 0
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            for field_name in ("reasoning_content", "reasoning"):
                val = msg.get(field_name)
                if isinstance(val, str) and val.strip():
                    entry = self.lookup(summary_text=val)
                    if entry is not None:
                        msg[field_name] = entry.raw_thinking
                        restored += 1
                        self.hits += 1
                    else:
                        self.misses += 1
            # Also support structured reasoning_details or content part arrays used by some SDKs.
            details = msg.get("reasoning_details")
            if isinstance(details, list):
                for item in details:
                    if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                        entry = self.lookup(summary_text=item["text"])
                        if entry is not None:
                            item["text"] = entry.raw_thinking
                            restored += 1
                            self.hits += 1
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype in ("reasoning", "thinking"):
                        key_field = "thinking" if isinstance(part.get("thinking"), str) else "text"
                        val = part.get(key_field)
                        if isinstance(val, str) and val.strip():
                            entry = self.lookup(summary_text=val)
                            if entry is not None:
                                part[key_field] = entry.raw_thinking
                                restored += 1
                                self.hits += 1
                            else:
                                self.misses += 1
        return restored

    @property
    def size(self) -> int:
        return max(len(self._by_summary_hash), len(self._by_signature))


@dataclass
class ChunkRecord:
    index: int
    raw_chunk: str
    merged_count: int
    emitted_summary: str | None
    latency_ms: float


@dataclass
class TraceRecord:
    timestamp: str
    protocol: str
    model: str
    user_intent: str
    raw_thinking: str
    emitted_summary: str
    raw_chars: int
    summary_chars: int
    chunks_summarized: int
    chunks_skipped: int
    coalesced_merges: int
    first_summary_latency_ms: float | None
    chunks: list[ChunkRecord]


class TraceRecorder:
    """Records Phase 0 traces to JSONL + in-memory ring buffer for inspection and Phase 1 data prep."""

    def __init__(self, log_dir: Path, enabled: bool = True, max_recent: int = 50) -> None:
        self._log_dir = log_dir
        self._enabled = enabled
        self._recent: deque[dict] = deque(maxlen=max_recent)

    def record(self, trace: TraceRecord) -> None:
        payload = asdict(trace)
        self._recent.append(payload)
        if not self._enabled:
            return
        self._log_dir.mkdir(parents=True, exist_ok=True)
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        path = self._log_dir / f"traces-{day}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def recent(self, limit: int = 20) -> list[dict]:
        items = list(self._recent)
        return items[-limit:][::-1]
