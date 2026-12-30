from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from cot_proxy.chunker import slice_full_cot
from cot_proxy.config import load_settings
from cot_proxy.runtime_store import RuntimeStore, resolve_api_key_value
from pipeline.benchmarks import PromptSample, get_hf_token, load_source_samples

PRESETS: dict[str, dict[str, int]] = {
    # Quick end-to-end validation (~24 trajectories across AA Index + HLE + AA-LCR + paired OpenCode/Claude Code + local DB)
    "pilot": {
        "math500": 2,
        "aime": 1,
        "mmlu_pro": 2,
        "livecodebench": 2,
        "ifbench": 1,
        "gdpval": 2,
        "aa_lcr": 2,
        "hle": 2,
        "gpqa_diamond": 2,
        "swebench_opencode": 2,   # paired same issues as swebench_claudecode!
        "swebench_claudecode": 2, # paired same issues as swebench_opencode!
        "wildchat_zh": 2,
        "local_opencode": 3,
    },
    # Quota-friendly DeepSeek core set (~120 API calls -> ~2,500-3,500 chunks + free local opencode.db)
    "lite": {
        "math500": 12,
        "aime": 8,
        "mmlu_pro": 12,
        "livecodebench": 15,
        "scicode": 6,
        "ifbench": 10,
        "gdpval": 12,
        "aa_lcr": 6,
        "hle": 12,
        "gpqa_diamond": 10,
        "swebench_raw": 12,
        "wildchat_zh": 10,
        "wildchat_en": 5,
        "local_opencode": 200,
    },
    # Balanced DeepSeek set (~240 API calls -> ~5,000-7,000 chunks + free local opencode.db)
    "balanced": {
        "math500": 25,
        "aime": 15,
        "mmlu_pro": 25,
        "livecodebench": 30,
        "scicode": 12,
        "ifbench": 20,
        "gdpval": 25,
        "aa_lcr": 12,
        "hle": 25,
        "gpqa_diamond": 20,
        "swebench_raw": 25,
        "wildchat_zh": 20,
        "wildchat_en": 10,
        "local_opencode": 240,
    },
    # Larger baseline (~400 API calls -> ~8,000-12,000 chunks + free local opencode.db)
    "medium": {
        "math500": 40,
        "aime": 20,
        "mmlu_pro": 40,
        "livecodebench": 45,
        "scicode": 15,
        "ifbench": 30,
        "gdpval": 40,
        "aa_lcr": 20,
        "hle": 40,
        "gpqa_diamond": 30,
        "swebench_raw": 40,
        "wildchat_zh": 35,
        "wildchat_en": 20,
        "local_opencode": 240,
    },
    # Full production SFT dataset (~1,400+ trajectories -> ~18,000-30,000 incremental chunks)
    "full": {
        "math500": 150,
        "aime": 60,
        "mmlu_pro": 150,
        "livecodebench": 150,
        "scicode": 50,
        "ifbench": 100,
        "gdpval": 120,
        "aa_lcr": 60,
        "hle": 150,
        "gpqa_diamond": 100,
        "swebench_raw": 60,
        "swebench_opencode": 120,
        "swebench_claudecode": 120,
        "wildchat_zh": 120,
        "wildchat_en": 80,
        "local_opencode": 150,
    },
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SECRET_RE = re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,}|hf_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{12,})\b")


def _redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED_SECRET]", text)


def export_local_opencode_deepseek(
    limit: int,
    done_ids: set[str],
    *,
    allowed_families: tuple[str, ...] = ("deepseek",),
) -> list[dict[str, Any]]:
    """Export real open-weight raw CoT traces from local opencode.db (zero API calls; excludes closed-source summaries)."""
    db_path = Path.home() / ".local" / "share" / "opencode" / "opencode.db"
    if not db_path.exists() or limit <= 0:
        return []

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = con.execute(
        """
        SELECT p.rowid, p.session_id, p.message_id, m.data, p.data
        FROM session_part p
        JOIN session_message m ON p.message_id = m.id
        WHERE p.type = 'reasoning'
        ORDER BY p.rowid DESC
        LIMIT 12000
        """
    ).fetchall()

    records: list[dict[str, Any]] = []
    for rowid, session_id, _msg_id, m_raw, p_raw in rows:
        if len(records) >= limit:
            break
        sample_id = f"local_oc_{rowid}"
        if sample_id in done_ids:
            continue
        try:
            m = json.loads(m_raw)
            p = json.loads(p_raw)
        except Exception:
            continue
        model_obj = m.get("model") or {}
        model_id = model_obj.get("id") if isinstance(model_obj, dict) else str(model_obj)
        mid_low = str(model_id).lower()
        if any(blocked in mid_low for blocked in ("muse", "claude", "opus", "sonnet", "haiku", "gpt-")):
            continue
        if not any(fam in mid_low for fam in allowed_families):
            continue
        raw_thinking = _redact_secrets((p.get("text") or "").strip())
        if len(raw_thinking) < 120 or len(raw_thinking) > 40000:
            continue
        chunks = slice_full_cot(raw_thinking, min_chars=160, soft_chars=360, hard_chars=1200)
        cjk_ratio = round(len(_CJK_RE.findall(raw_thinking)) / max(1, len(raw_thinking)), 4)
        records.append(
            {
                "collected_at": datetime.now(timezone.utc).isoformat(),
                "sample_id": sample_id,
                "source": "local_opencode",
                "category": "local_real_agent",
                "agent_style": "opencode_real",
                "protocol": "local_db",
                "model": str(model_id),
                "reasoning_effort": str((model_obj.get("variant") if isinstance(model_obj, dict) else "") or "real"),
                "prompt": "(local OpenCode real agent turn)",
                "raw_thinking": raw_thinking,
                "answer_preview": "",
                "has_tool_calls": True,
                "tool_call_names": [],
                "raw_chars": len(raw_thinking),
                "cjk_ratio": cjk_ratio,
                "chunk_count": len(chunks),
                "chunks": chunks,
                "latency_ms": 0.0,
                "meta": {"session_id_prefix": str(session_id)[:10]},
            }
        )
    con.close()
    return records


def _load_completed_ids(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if obj.get("sample_id"):
                    done.add(str(obj["sample_id"]))
            except json.JSONDecodeError:
                continue
    return done


async def _collect_one(
    client: httpx.AsyncClient,
    sample: PromptSample,
    *,
    base_url: str,
    api_key: str,
    session_id: str,
    model: str,
    effort: str,
    max_tokens: int,
    protocol: str,
) -> dict[str, Any] | None:
    t0 = time.monotonic()

    if protocol == "anthropic":
        url = base_url.rstrip("/") + "/v1/messages"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "anthropic-version": "2023-06-01",
            "x-opencode-session": session_id,
            "Content-Type": "application/json",
        }
        budget_map = {"low": 1024, "medium": 3000, "high": 6000}
        ant_messages: list[dict[str, Any]] = [{"role": "user", "content": sample.prompt}]
        if sample.pre_tool_file and sample.pre_tool_content:
            ant_messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_pre_read_1",
                            "name": "Read",
                            "input": {"file_path": sample.pre_tool_file},
                        }
                    ],
                }
            )
            ant_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_pre_read_1",
                            "content": f"File: {sample.pre_tool_file}\n\n{sample.pre_tool_content}",
                        }
                    ],
                }
            )
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "thinking": {"type": "enabled", "budget_tokens": budget_map.get(effort, 3000)},
            "messages": ant_messages,
        }
        if sample.system_prompt:
            body["system"] = sample.system_prompt
        if sample.tools:
            body["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                    "input_schema": t["function"]["parameters"],
                }
                for t in sample.tools
            ]
    else:
        url = base_url.rstrip("/") + "/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "x-opencode-session": session_id,
            "Content-Type": "application/json",
        }
        msgs: list[dict[str, Any]] = []
        if sample.system_prompt:
            msgs.append({"role": "system", "content": sample.system_prompt})
        msgs.append({"role": "user", "content": sample.prompt})
        if sample.pre_tool_file and sample.pre_tool_content:
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_pre_read_1",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"filePath": sample.pre_tool_file}),
                            },
                        }
                    ],
                }
            )
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": "call_pre_read_1",
                    "content": f"File: {sample.pre_tool_file}\n\n{sample.pre_tool_content}",
                }
            )
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": msgs,
        }
        if "127.0.0.1" in base_url or "localhost" in base_url:
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        else:
            body["reasoning_effort"] = effort
        if sample.tools:
            body["tools"] = sample.tools

    for attempt in range(3):
        try:
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as exc:
            if attempt == 2:
                print(f"[FAIL] {sample.sample_id}: {exc}")
                return None
            await asyncio.sleep(2.0 * (attempt + 1))
    else:
        return None

    latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
    raw_thinking = ""
    answer_text = ""
    tool_calls: list[Any] = []

    if protocol == "anthropic":
        for blk in data.get("content") or []:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "thinking":
                raw_thinking += blk.get("thinking") or ""
            elif btype == "text":
                answer_text += blk.get("text") or ""
            elif btype == "tool_use":
                tool_calls.append({"name": blk.get("name"), "input": blk.get("input")})
    else:
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            raw_thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
            answer_text = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []

    raw_thinking = raw_thinking.strip()
    if len(raw_thinking) < 60:
        print(f"[SKIP-SHORT] {sample.sample_id}: thinking_chars={len(raw_thinking)}")
        return None

    chunks = slice_full_cot(raw_thinking, min_chars=160, soft_chars=360, hard_chars=1200)
    cjk_ratio = round(len(_CJK_RE.findall(raw_thinking)) / max(1, len(raw_thinking)), 4)

    return {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "sample_id": sample.sample_id,
        "source": sample.source,
        "category": sample.category,
        "agent_style": sample.agent_style,
        "protocol": protocol,
        "model": model,
        "reasoning_effort": effort,
        "prompt": sample.prompt,
        "raw_thinking": raw_thinking,
        "answer_preview": answer_text[:500],
        "has_tool_calls": bool(tool_calls),
        "tool_call_names": [
            (tc.get("name") or (tc.get("function") or {}).get("name")) for tc in tool_calls
        ],
        "raw_chars": len(raw_thinking),
        "cjk_ratio": cjk_ratio,
        "chunk_count": len(chunks),
        "chunks": chunks,
        "latency_ms": latency_ms,
        "meta": sample.meta or {},
    }


async def run_collection(args: argparse.Namespace) -> None:
    settings = load_settings()
    store = RuntimeStore(settings)
    prof = store.active_profile()
    api_key = args.api_key.strip() if args.api_key else resolve_api_key_value(prof.api_key)
    if not api_key and args.sources != "local_opencode":
        raise RuntimeError(
            f"Active profile `{prof.name}` has no resolved API key. Configure one in TUI or pass --api-key."
        )

    plan = dict(PRESETS[args.preset])
    if args.sources:
        chosen = {s.strip() for s in args.sources.split(",") if s.strip()}
        plan = {k: v for k, v in plan.items() if k in chosen}

    has_hf_tok = bool(get_hf_token())
    print(f"Profile: {prof.name} | Model: {args.model} | Preset: {args.preset} | HF_TOKEN present: {has_hf_tok}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_completed_ids(out_path)

    # Handle direct local opencode.db export first (no API calls; idempotent across resumes).
    local_quota = plan.pop("local_opencode", 0)
    already_local = sum(1 for sid in done_ids if sid.startswith("local_oc_"))
    remaining_local = max(0, local_quota - already_local)
    local_exported = 0
    if remaining_local > 0:
        families = tuple(x.strip().lower() for x in args.local_families.split(",") if x.strip())
        local_recs = export_local_opencode_deepseek(remaining_local, done_ids, allowed_families=families)
        if local_recs:
            with out_path.open("a", encoding="utf-8") as fh:
                for rec in local_recs:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_ids.add(rec["sample_id"])
            local_exported = len(local_recs)
        print(f"  exported {local_exported:4d}/{remaining_local:<4d} real traces ({','.join(families)}) from local opencode.db (total local={already_local + local_exported})")
    elif local_quota > 0:
        print(f"  local opencode.db quota already met ({already_local}/{local_quota}), skipping export")

    cache_dir = Path("data/prompts_cache")
    all_samples: list[PromptSample] = []
    for src, cnt in plan.items():
        if src == "hle" and not has_hf_tok:
            print(f"[INFO] Skipping gated dataset `{src}` (set HF_TOKEN to include).")
            continue
        loaded = load_source_samples(src, cnt, seed=args.seed, cache_dir=cache_dir)
        print(f"  loaded {len(loaded):4d}/{cnt:<4d} from {src}")
        all_samples.extend(loaded)

    pending = [s for s in all_samples if s.sample_id not in done_ids]
    print(f"API samples loaded: {len(all_samples)} | Already done: {len(all_samples) - len(pending)} | Pending: {len(pending)}")
    if not pending:
        print("Nothing left to collect.")
        return

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    stats = {"ok": 0, "fail": 0, "total_raw_chars": 0, "total_chunks": 0}

    async with httpx.AsyncClient(timeout=httpx.Timeout(240.0, connect=15.0)) as client:

        async def _worker(idx: int, sample: PromptSample) -> None:
            # Keep paired OpenCode vs Claude Code SWE-bench issues on identical effort ("medium") for apples-to-apples comparison!
            if sample.source in ("swebench_opencode", "swebench_claudecode"):
                effort = "medium"
            else:
                effort = efforts[idx % len(efforts)]
            protocol = "anthropic" if sample.agent_style == "claude_code_agent" else "openai"
            if args.base_url:
                base_url = args.base_url
            else:
                base_url = prof.anthropic_base_url if protocol == "anthropic" else prof.openai_base_url
            async with sem:
                rec = await _collect_one(
                    client,
                    sample,
                    base_url=base_url,
                    api_key=api_key,
                    session_id=f"{prof.session_id}_collect",
                    model=args.model,
                    effort=effort,
                    max_tokens=args.max_tokens,
                    protocol=protocol,
                )
            if rec is None:
                stats["fail"] += 1
                return
            async with write_lock:
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["ok"] += 1
                stats["total_raw_chars"] += rec["raw_chars"]
                stats["total_chunks"] += rec["chunk_count"]
                print(
                    f"[{stats['ok']}/{len(pending)}] {rec['sample_id']:28s} "
                    f"proto={rec['protocol']:9s} effort={effort:6s} "
                    f"chars={rec['raw_chars']:6d} chunks={rec['chunk_count']:2d} "
                    f"tools={str(rec['has_tool_calls']):5s} ({rec['latency_ms']}ms)",
                    flush=True,
                )

        await asyncio.gather(*(_worker(i, s) for i, s in enumerate(pending)))

    print(
        f"\nDone! Saved {stats['ok']} trajectories ({stats['fail']} skipped/failed) -> {out_path}\n"
        f"Total raw CoT chars: {stats['total_raw_chars']:,} | Pre-sliced chunks: {stats['total_chunks']:,}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Phase 1 DeepSeek CoT trajectories across AA Index, HLE, and agent tasks.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="pilot")
    parser.add_argument("--sources", default="", help="Optional comma-separated subset of sources")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--base-url", default="", help="Optional explicit upstream OpenAI/Anthropic base URL override")
    parser.add_argument("--api-key", default="", help="Optional explicit API key override")
    parser.add_argument("--local-families", default="deepseek", help="Comma-separated open-weight model families to export from local opencode.db (e.g. deepseek or deepseek,qwen4)")
    parser.add_argument("--efforts", default="high,xhigh,max", help="Comma-separated reasoning efforts to stratify across")
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/raw_trajectories/deepseek_pilot.jsonl")
    args = parser.parse_args()
    asyncio.run(run_collection(args))


if __name__ == "__main__":
    main()
