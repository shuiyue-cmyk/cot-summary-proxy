from __future__ import annotations

import json
import logging
import re
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

import httpx

from cot_proxy.config import Settings

logger = logging.getLogger(__name__)

SummaryStyle = Literal["zh_hybrid", "zh_wozai", "zh_outline", "en_im"]

SYSTEM_PROMPT_HYBRID = """你正在实时播报一个 AI 助手当前的思考进度。
给定「用户任务」、「当前阶段」、「之前进度」和最新到达的一段原始内部思考片段，请严格按以下三种动作之一输出：
1. 无实质新进展（重复前文、反复验算、犹豫自言自语）：仅输出 `[SKIP]`。
2. 仍在当前阶段推进：仅输出一句简短自然的中文进度播报，必须以 `我在` 开头（不超过 35 字，例如：`我在核对测试夹具里的过期时间字段格式。`）。
3. 进入新大阶段或重大思路推翻（如开篇、从排查切到方案设计、或发现原假设错误）：输出两行，第一行是 `**4~12字短标题**`（重大推翻时以 `**转折：` 开头），第二行是 `我在...。`（例如：
**转折：改查时间戳单位**
我在重新核对过期时间判断，发现服务端把毫秒当秒比较。）。

硬性规则：
- 只总结当前片段已经出现的内容，不要剧透或臆造结论。
- 绝对不要重复「之前进度」里说过的内容。
- 同一阶段内不要连续输出粗体标题；非必要不要换阶段。
- 只输出纯结果，不要项目符号、不要引号、不要额外解释。"""

SYSTEM_PROMPT_ZH = """你正在实时播报一个编程 AI 助手当前的思考进度。
给定用户任务、之前已经播报过的进度，以及最新到达的一段原始英文/中文内部思考片段：
- 仅输出 `[SKIP]`，或者输出**一句**简短自然的中文进度播报，必须以 `我在` 开头（不超过 35 个中文字）。
- 如果当前片段只是重复前文、无意义的停顿自言自语、或琐碎的重复验算，请直接输出 `[SKIP]`。
- 要点明具体动作、正在查看的文件/符号、猜想或思路转折（例如：`我在排查 auth_middleware.py 里的 JWT 过期时间校验逻辑。`）。
- 绝对不要重复「之前进度」里已经说过的步骤。
- 只输出纯文本单句：不要项目符号、不要引号、不要 Markdown、不要任何前缀解释。"""

SYSTEM_PROMPT_EN = """You narrate an AI coding assistant's live reasoning progress in real time.
Given the user's task, previous progress updates, and the latest chunk of raw internal reasoning:
- Output EITHER `[SKIP]` OR ONE concise present-progressive English sentence starting with `I'm ` (max 20 words).
- Output `[SKIP]` if the chunk only repeats earlier steps, hesitates without a new direction, or does trivial checks.
- Mention concrete actions, files, symbols, hypotheses, or pivots (e.g. `I'm reconsidering the parser design after spotting a nested-quote edge case.`).
- Never repeat anything already covered in Previous updates.
- Plain text only: no bullets, no quotes, no markdown, no preamble."""

SYSTEM_PROMPT = SYSTEM_PROMPT_HYBRID

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LEADING_NOISE_RE = re.compile(r"^[\s\-*•>\"'`“”‘’]+")
_SKIP_RE = re.compile(r"^\[?\s*skip\s*\]?\.?$", re.IGNORECASE)
_HEADER_RE = re.compile(r"^\*\*(.+?)\*\*$")
_LATIN_WORD_RE = re.compile(r"[a-z0-9_']+")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_GERUND_RE = re.compile(r"^([A-Za-z]+ing)\b")
_EN_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_ZH_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？])\s*")


def get_system_prompt(style: SummaryStyle) -> str:
    if style == "en_im":
        return SYSTEM_PROMPT_EN
    if style == "zh_wozai":
        return SYSTEM_PROMPT_ZH
    return SYSTEM_PROMPT_HYBRID


@dataclass
class SummaryState:
    user_intent: str = ""
    current_stage: str = ""
    recent_updates: deque[str] = field(default_factory=lambda: deque(maxlen=5))
    chunk_index: int = 0
    steps_since_header: int = 99

    def record(self, summary_line: str, *, header: str | None = None) -> None:
        if header:
            self.current_stage = header
            self.steps_since_header = 0
        else:
            self.steps_since_header += 1
        if summary_line:
            self.recent_updates.append(summary_line)


def extract_user_intent(request_body: dict) -> str:
    messages = request_body.get("messages")
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        text = _flatten_content(content)
        if text:
            text = re.sub(r"\s+", " ", text).strip()
            return text[:280]
    return ""


def _flatten_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                t = item.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return " ".join(parts)
    return ""


def build_user_prompt(
    user_intent: str,
    recent_updates: Sequence[str],
    chunk: str,
    *,
    allow_skip: bool = True,
    style: SummaryStyle = "zh_hybrid",
    current_stage: str = "",
) -> str:
    lines: list[str] = []
    if style in ("zh_hybrid", "zh_outline"):
        if user_intent:
            lines.append(f"用户任务：{user_intent}")
        lines.append(f"当前阶段：{current_stage or '（尚未开始）'}")
        if recent_updates:
            lines.append("之前进度：")
            for item in recent_updates:
                lines.append(f"- {item}")
        else:
            lines.append("之前进度：（无）")
        lines.append("最新思考片段：")
        lines.append(chunk)
        if not allow_skip:
            lines.append("要求：不要输出 [SKIP]，请输出当前阶段标题（如需要）和一句以「我在」开头的简短中文进度。")
    elif style == "zh_wozai":
        if user_intent:
            lines.append(f"用户任务：{user_intent}")
        if recent_updates:
            lines.append("之前进度：")
            for item in recent_updates:
                lines.append(f"- {item}")
        else:
            lines.append("之前进度：（无）")
        lines.append("最新思考片段：")
        lines.append(chunk)
        if not allow_skip:
            lines.append("要求：不要输出 [SKIP]，请用一句以「我在」开头的简短中文概括核心步骤。")
    else:
        if user_intent:
            lines.append(f"Task: {user_intent}")
        if recent_updates:
            lines.append("Previous updates:")
            for item in recent_updates:
                lines.append(f"- {item}")
        else:
            lines.append("Previous updates: (none)")
        lines.append("Latest reasoning chunk:")
        lines.append(chunk)
        if not allow_skip:
            lines.append(
                "Instruction: Do not output [SKIP]. Summarize the core step in one sentence starting with I'm ."
            )
    return "\n".join(lines)


def _token_set(text: str) -> set[str]:
    en_stop = {"i'm", "im", "the", "a", "an", "to", "of", "in", "on", "for", "and", "with", "that", "this"}
    tokens: set[str] = {w for w in _LATIN_WORD_RE.findall(text.lower()) if w not in en_stop}
    stripped_zh = text.strip()
    for pfx in ("我正在", "我在", "正在"):
        if stripped_zh.startswith(pfx):
            stripped_zh = stripped_zh[len(pfx) :]
            break
    for seq in _CJK_SEQ_RE.findall(stripped_zh):
        if len(seq) == 1:
            tokens.add(seq)
        else:
            for i in range(len(seq) - 1):
                tokens.add(seq[i : i + 2])
    return tokens


def is_near_duplicate(candidate: str, recent_updates: Sequence[str], threshold: float = 0.72) -> bool:
    cand_tokens = _token_set(candidate)
    if not cand_tokens:
        return True
    for prev in recent_updates:
        prev_tokens = _token_set(prev)
        if not prev_tokens:
            continue
        inter = len(cand_tokens & prev_tokens)
        union = len(cand_tokens | prev_tokens)
        if union > 0 and (inter / union) >= threshold:
            return True
    return False


def _clean_zh_wozai_sentence(line: str) -> str | None:
    cleaned = _LEADING_NOISE_RE.sub("", line).strip().strip("\"'`*“”‘’")
    if not cleaned or _SKIP_RE.match(cleaned) or "[skip]" in cleaned.lower():
        return None
    parts = [p.strip() for p in _ZH_SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    if not parts:
        return None
    sent = re.sub(r"\s+", " ", parts[0])
    if sent.startswith("我正在"):
        sent = "我在" + sent[3:]
    elif sent.startswith("正在"):
        sent = "我在" + sent[2:]
    elif not sent.startswith("我在"):
        if len(sent) < 3:
            return None
        sent = "我在" + sent
    if sent[-1] not in "。！？.!?":
        sent += "。"
    return sent


def normalize_hybrid_output(
    raw: str,
    recent_updates: Sequence[str] = (),
    *,
    current_stage: str = "",
    steps_since_header: int = 99,
    min_steps_between_headers: int = 2,
    display_mode: Literal["zh_hybrid", "zh_wozai", "zh_outline"] = "zh_hybrid",
    header_separator: str = "\n",
) -> tuple[str | None, str | None, str | None]:
    """Parse raw hybrid output into `(emitted_text, header_or_none, wozai_sentence_or_none)`."""
    if not raw:
        return None, None, None
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        return None, None, None

    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not raw_lines:
        return None, None, None
    if _SKIP_RE.match(raw_lines[0]) or "[skip]" in raw_lines[0].lower():
        return None, None, None

    header: str | None = None
    body_line = raw_lines[0]
    m_hdr = _HEADER_RE.match(raw_lines[0])
    if m_hdr:
        cand_hdr = m_hdr.group(1).strip().strip("*#：: ")
        if cand_hdr:
            header = cand_hdr
        body_line = raw_lines[1] if len(raw_lines) >= 2 else ""

    # Enforce cooldown on non-pivot headers to prevent spamming bold titles every chunk.
    if header:
        is_pivot = header.startswith("转折")
        if header == current_stage or (not is_pivot and steps_since_header < min_steps_between_headers):
            header = None

    sentence = _clean_zh_wozai_sentence(body_line) if body_line else None
    if sentence and is_near_duplicate(sentence, recent_updates):
        sentence = None
        if not header:
            return None, None, None

    if display_mode == "zh_outline":
        if header:
            return f"**{header}**", header, sentence
        return None, None, sentence

    if display_mode == "zh_wozai":
        if sentence:
            return sentence, header, sentence
        return None, header, None

    # Default zh_hybrid display
    if header and sentence:
        return f"**{header}**{header_separator}{sentence}", header, sentence
    if sentence:
        return sentence, None, sentence
    if header:
        return f"**{header}**", header, None
    return None, None, None


def normalize_summary(
    raw: str,
    recent_updates: Sequence[str] = (),
    *,
    style: SummaryStyle = "zh_hybrid",
) -> str | None:
    """Clean model output into a single progress update, or None on SKIP/dup."""
    if not raw:
        return None
    if style in ("zh_hybrid", "zh_outline"):
        emitted, _, _ = normalize_hybrid_output(raw, recent_updates, display_mode=style)
        return emitted

    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        return None

    first_line = ""
    for line in cleaned.splitlines():
        candidate = _LEADING_NOISE_RE.sub("", line).strip()
        if candidate:
            first_line = candidate
            break
    if not first_line:
        return None

    first_line = first_line.strip("\"'`*“”‘’")
    if _SKIP_RE.match(first_line) or "[skip]" in first_line.lower():
        return None

    if style == "zh_wozai":
        sent = _clean_zh_wozai_sentence(first_line)
        if not sent or is_near_duplicate(sent, recent_updates):
            return None
        return sent

    first_line = _EN_SENTENCE_SPLIT_RE.split(first_line, maxsplit=1)[0].strip()
    first_line = re.sub(r"\s+", " ", first_line)
    lower = first_line.lower()
    if lower.startswith("i am "):
        first_line = "I'm " + first_line[5:]
    elif lower.startswith("im "):
        first_line = "I'm " + first_line[3:]
    elif lower.startswith("i'm "):
        first_line = "I'm " + first_line[4:]
    else:
        m = _GERUND_RE.match(first_line)
        if m:
            verb = m.group(1).lower()
            first_line = "I'm " + verb + first_line[len(m.group(1)) :]
        else:
            if len(first_line.split()) < 3:
                return None
            first_line = "I'm working on " + first_line[0].lower() + first_line[1:]
    if first_line[-1] not in ".!?":
        first_line += "."

    if is_near_duplicate(first_line, recent_updates):
        return None
    return first_line


def _mock_summarize(
    chunk: str,
    state: SummaryState,
    *,
    allow_skip: bool = True,
    style: SummaryStyle = "zh_hybrid",
) -> tuple[str | None, str | None, str | None]:
    low = chunk.lower()
    if allow_skip and len(chunk) < 120 and ("wait" not in low and "error" not in low):
        return None, None, None

    if style in ("zh_hybrid", "zh_wozai", "zh_outline"):
        hdr: str | None = None
        if "wait" in low or "actually" in low or "wrong" in low or "reconsider" in low:
            hdr = "转折：修正排查方向"
            cand = "我在重新评估之前的假设，因为发现了一个潜在边界问题。"
        elif "test" in low or "assert" in low or "pytest" in low:
            hdr = "验证与测试方案" if state.steps_since_header >= 2 else None
            cand = "我在确认如何用针对性测试来验证当前改动。"
        elif "error" in low or "bug" in low or "fail" in low or "exception" in low:
            hdr = "定位异常根因" if not state.current_stage else None
            cand = "我在定位报错的根本原因。"
        elif "pool" in low or "file" in low or "read" in low or "grep" in low:
            hdr = "检查相关配置与代码" if not state.current_stage else None
            cand = "我在检查相关代码配置和上下文引用。"
        else:
            hdr = "分析核心逻辑" if not state.current_stage else None
            snippet = re.sub(r"\s+", " ", chunk).strip()
            words = [w for w in re.findall(r"[A-Za-z0-9_.-]+", snippet) if len(w) > 3][:4]
            topic = " ".join(words) if words else "当前逻辑"
            cand = f"我在分析与 {topic} 相关的实现细节。"

        if is_near_duplicate(cand, state.recent_updates):
            if allow_skip:
                return None, None, None
            cand = f"我在继续推进第 {state.chunk_index + 1} 步分析。"
            hdr = None

        raw = f"**{hdr}**\n{cand}" if hdr else cand
        return normalize_hybrid_output(
            raw,
            state.recent_updates,
            current_stage=state.current_stage,
            steps_since_header=state.steps_since_header,
            display_mode=style,
        )

    if "wait" in low or "actually" in low or "wrong" in low or "reconsider" in low:
        cand = "I'm reconsidering my earlier assumption after spotting a potential edge case."
    elif "test" in low or "assert" in low or "pytest" in low:
        cand = "I'm checking how to verify the implementation with targeted tests."
    elif "error" in low or "bug" in low or "fail" in low or "exception" in low:
        cand = "I'm tracing the root cause of the reported failure."
    else:
        snippet = re.sub(r"\s+", " ", chunk).strip()
        words = [w for w in re.findall(r"[A-Za-z0-9_.-]+", snippet) if len(w) > 3][:5]
        topic = " ".join(words) if words else "the current step"
        cand = f"I'm analyzing details around {topic}."

    if is_near_duplicate(cand, state.recent_updates):
        if allow_skip:
            return None, None, None
        cand = f"I'm continuing analysis on step {state.chunk_index + 1}."
    return cand, None, cand


@dataclass
class SummarizerAuth:
    api_key: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)


class IncrementalSummarizer:
    """Calls a local or remote OpenAI-compatible model to produce live progress updates."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.summarizer_timeout_sec, connect=5.0)
        )
        self._rejected_chat_template_urls: set[str] = set()
        self._rejected_reasoning_effort_urls: set[str] = set()

    def _build_headers(self, auth: SummarizerAuth | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        configured_key = (self.settings.summarizer_api_key or "").strip()
        if configured_key.lower() == "inherit":
            api_key = auth.api_key if auth and auth.api_key else ""
        else:
            api_key = configured_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if auth and auth.extra_headers:
            for k, v in auth.extra_headers.items():
                headers.setdefault(k, v)
        return headers

    def _apply_optional_no_think(self, body: dict, base_url: str) -> dict:
        out = dict(body)
        if self.settings.summarizer_disable_thinking and base_url not in self._rejected_chat_template_urls:
            out["chat_template_kwargs"] = {"enable_thinking": False}
        effort = (self.settings.summarizer_reasoning_effort or "").strip()
        if effort and base_url not in self._rejected_reasoning_effort_urls:
            out["reasoning_effort"] = effort
        return out

    def _disable_one_optional_no_think(self, base_url: str) -> bool:
        if self.settings.summarizer_disable_thinking and base_url not in self._rejected_chat_template_urls:
            self._rejected_chat_template_urls.add(base_url)
            return True
        effort = (self.settings.summarizer_reasoning_effort or "").strip()
        if effort and base_url not in self._rejected_reasoning_effort_urls:
            self._rejected_reasoning_effort_urls.add(base_url)
            return True
        return False

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _use_hybrid_projection(self, style: SummaryStyle) -> bool:
        m = (self.settings.summarizer_model or "").lower()
        return style in ("zh_hybrid", "zh_wozai", "zh_outline") and ("minicpm5" in m or "cot-summary" in m)

    async def summarize_stream(
        self,
        chunk: str,
        state: SummaryState,
        *,
        allow_skip: bool = True,
        auth: SummarizerAuth | None = None,
    ) -> AsyncIterator[str]:
        style = self.settings.summary_style
        if self.settings.summarizer_mode == "mock":
            emitted, hdr, sent = _mock_summarize(chunk, state, allow_skip=allow_skip, style=style)
            if emitted:
                state.record(sent or emitted, header=hdr)
                yield emitted
            return

        raw_text = await self._call_llm_streaming_or_collect(
            chunk, state, allow_skip=allow_skip, auth=auth
        )
        if style in ("zh_hybrid", "zh_outline") or self._use_hybrid_projection(style):
            emitted, hdr, sent = normalize_hybrid_output(
                raw_text,
                state.recent_updates,
                current_stage=state.current_stage,
                steps_since_header=state.steps_since_header,
                min_steps_between_headers=self.settings.min_steps_between_headers,
                display_mode=style,
                header_separator="\n\n",
            )
            if not emitted and not allow_skip and raw_text:
                emitted, hdr, sent = normalize_hybrid_output(
                    raw_text, (), display_mode=style, header_separator="\n\n"
                )
            if emitted:
                state.record(sent or emitted, header=hdr)
                yield emitted
            return

        normalized = normalize_summary(raw_text, state.recent_updates, style=style)
        if not normalized and not allow_skip and raw_text:
            normalized = normalize_summary(raw_text, (), style=style)
        if normalized:
            state.record(normalized)
            yield normalized

    async def summarize_stream_live(
        self,
        chunk: str,
        state: SummaryState,
        *,
        allow_skip: bool = True,
        auth: SummarizerAuth | None = None,
    ) -> AsyncIterator[str]:
        """Stream tokens live after verifying it is not `[SKIP]` or `<think>`."""
        style = self.settings.summary_style
        if self.settings.summarizer_mode == "mock":
            async for piece in self.summarize_stream(chunk, state, allow_skip=allow_skip, auth=auth):
                yield piece
            return

        # For hybrid/outline modes (or our hybrid-trained local MiniCPM5 model), collect short output (~85ms)
        # so header cooldown, dedup, and display projection (hybrid/wozai/outline) stay 100% clean.
        if style in ("zh_hybrid", "zh_outline") or self._use_hybrid_projection(style):
            async for piece in self.summarize_stream(chunk, state, allow_skip=allow_skip, auth=auth):
                yield piece
            return

        payload = self._build_payload(chunk, state, allow_skip=allow_skip, stream=True)
        base_url = self.settings.summarizer_base_url.rstrip("/")
        url = base_url + "/chat/completions"
        headers = self._build_headers(auth)
        min_hold_chars = 4 if style == "zh_wozai" else 6

        for _ in range(3):
            body = self._apply_optional_no_think(payload, base_url)
            try:
                async with self._client.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code in (400, 422) and self._disable_one_optional_no_think(base_url):
                        logger.info("Summarizer backend rejected optional no-think param; retrying cleanly.")
                        continue
                    resp.raise_for_status()

                    held = ""
                    streaming_started = False
                    emitted_full = ""
                    in_think = False

                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        token = delta.get("content") or ""
                        if not token:
                            continue

                        if not streaming_started:
                            held += token
                            if "<think>" in held.lower() and "</think>" not in held.lower():
                                in_think = True
                                continue
                            if in_think:
                                if "</think>" in held.lower():
                                    held = _THINK_BLOCK_RE.sub("", held)
                                    in_think = False
                                else:
                                    continue

                            stripped = _LEADING_NOISE_RE.sub("", held)
                            if not stripped:
                                continue

                            low = stripped.lower()
                            if "[skip]".startswith(low) or "skip".startswith(low):
                                continue
                            if _SKIP_RE.match(stripped) or "[skip]" in low:
                                return

                            if len(stripped) < min_hold_chars and "\n" not in stripped:
                                continue

                            prefix = _normalize_stream_prefix(stripped, style=style)
                            if prefix is None:
                                return

                            if "\n" in prefix:
                                first_part = prefix.split("\n", 1)[0].strip()
                                final = normalize_summary(first_part, state.recent_updates, style=style)
                                if final:
                                    state.record(final)
                                    yield final
                                return

                            streaming_started = True
                            emitted_full = prefix
                            yield prefix
                            if style == "zh_wozai" and len(emitted_full) >= 6 and any(p in emitted_full for p in "。！？"):
                                break
                        else:
                            if "\n" in token:
                                before_nl = token.split("\n", 1)[0]
                                if before_nl:
                                    emitted_full += before_nl
                                    yield before_nl
                                break
                            if style == "zh_wozai" and len(emitted_full) >= 6:
                                cut = next((i for i, ch in enumerate(token) if ch in "。！？"), None)
                                if cut is not None:
                                    part = token[: cut + 1]
                                    emitted_full += part
                                    yield part
                                    break
                            emitted_full += token
                            yield token

                    if streaming_started:
                        tail_clean = emitted_full.strip()
                        end_punct = "。" if style == "zh_wozai" else "."
                        if tail_clean and tail_clean[-1] not in "。！？.!?":
                            yield end_punct
                            tail_clean += end_punct
                        state.record(tail_clean)
                    else:
                        final = normalize_summary(held, state.recent_updates, style=style)
                        if not final and not allow_skip and held:
                            final = normalize_summary(held, (), style=style)
                        if final:
                            state.record(final)
                            yield final
                    return
            except Exception as exc:
                logger.warning("Summarizer call failed: %s", exc)
                return

    async def _call_llm_streaming_or_collect(
        self,
        chunk: str,
        state: SummaryState,
        *,
        allow_skip: bool = True,
        auth: SummarizerAuth | None = None,
    ) -> str:
        payload = self._build_payload(chunk, state, allow_skip=allow_skip, stream=False)
        base_url = self.settings.summarizer_base_url.rstrip("/")
        url = base_url + "/chat/completions"
        headers = self._build_headers(auth)
        for _ in range(3):
            body = self._apply_optional_no_think(payload, base_url)
            try:
                resp = await self._client.post(url, headers=headers, json=body)
                if resp.status_code in (400, 422) and self._disable_one_optional_no_think(base_url):
                    continue
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return ""
                return ((choices[0].get("message") or {}).get("content")) or ""
            except Exception as exc:
                logger.warning("Summarizer request failed: %s", exc)
                return ""
        return ""

    def _build_payload(
        self,
        chunk: str,
        state: SummaryState,
        *,
        allow_skip: bool,
        stream: bool,
    ) -> dict:
        style = self.settings.summary_style
        prompt_style: SummaryStyle = "zh_hybrid" if self._use_hybrid_projection(style) else style
        return {
            "model": self.settings.summarizer_model,
            "messages": [
                {"role": "system", "content": get_system_prompt(prompt_style)},
                {
                    "role": "user",
                    "content": build_user_prompt(
                        state.user_intent,
                        list(state.recent_updates),
                        chunk,
                        allow_skip=allow_skip,
                        style=prompt_style,
                        current_stage=state.current_stage,
                    ),
                },
            ],
            "max_tokens": self.settings.summarizer_max_tokens,
            "temperature": self.settings.summarizer_temperature,
            "stream": stream,
        }


def _normalize_stream_prefix(text: str, *, style: SummaryStyle = "zh_wozai") -> str | None:
    cleaned = _LEADING_NOISE_RE.sub("", text).lstrip("\"'`*“”‘’")
    low = cleaned.lower()
    if _SKIP_RE.match(cleaned) or "[skip]" in low:
        return None
    if style == "zh_wozai":
        if cleaned.startswith("我正在"):
            return "我在" + cleaned[3:]
        if cleaned.startswith("正在"):
            return "我在" + cleaned[2:]
        if cleaned.startswith("我在"):
            return cleaned
        return "我在" + cleaned
    if low.startswith("i am "):
        return "I'm " + cleaned[5:]
    if low.startswith("im "):
        return "I'm " + cleaned[3:]
    if low.startswith("i'm "):
        return "I'm " + cleaned[4:]
    m = _GERUND_RE.match(cleaned)
    if m:
        return "I'm " + m.group(1).lower() + cleaned[len(m.group(1)) :]
    return cleaned
