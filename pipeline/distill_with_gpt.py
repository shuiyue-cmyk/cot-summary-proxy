from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any

import httpx

from cot_proxy.summarizer import SYSTEM_PROMPT_HYBRID, build_user_prompt, normalize_hybrid_output

TEACHER_SYSTEM_PROMPT = """你是一名顶级数据标注专家，正在为一个本地 1B 实时思考进度摘要模型构造高质量的因果增量训练数据。

你会看到一段 AI 内部原始思考（CoT）被实时切分成的有序片段列表 `chunks[0..N-1]`。
请你**严格按流式因果视角**逐条为每个片段标注动作（标注第 i 条时，只能依据 0..i 已经出现的内容，严禁剧透后面片段的结论！）。

每个片段必须输出以下三种动作之一：
1. `PHASE`（约占 15%~25%）：仅在开篇第一个有意义片段、明显切换到新大阶段、或出现重大思路推翻（如 `Wait, actually...` 推翻原假设）时使用。
   - `header`：4~12 个中文字的精炼阶段标题（不要带 `**` 符号）；重大推翻时必须以 `转折：` 开头（例如 `转折：改查时间戳单位`）。
   - `summary`：一句自然、具体的中文进度播报，必须以 `我在` 开头，不超过 35 字，以 `。` 结尾。
2. `STEP`（约占 40%~55%）：仍在当前阶段内推进，有新的具体动作、检查对象、假设或验证结果。
   - `header`：空字符串 `""`。
   - `summary`：一句以 `我在` 开头、不超过 35 字的中文进度播报，绝不重复前文已经说过的进度。
3. `SKIP`（约占 25%~40%）：当前片段只是重复前文、反复算术/符号验算、无方向的停顿自言自语、或信息量极低的过渡。
   - `header`：`""`，`summary`：`""`。

质量红线：
- 语言必须地道自然（像资深工程师结对编程实时报进度），禁止生硬机翻腔。
- 尽量保留具体锚点（文件名、函数/类名、核心变量、算法/定理名、报错根因），压缩掉所有推导废话。
- 不要连续两个相邻片段都标 `PHASE`（除非第二个是重大 `转折：`）。
- 严格返回 JSON 对象：`{"steps": [{"chunk_idx": 0, "action": "PHASE|STEP|SKIP", "header": "...", "summary": "..."}, ...]}`，数组长度必须与输入 `chunks` 数量完全一致。"""


def build_teacher_user_prompt(window: dict[str, Any]) -> str:
    lines: list[str] = []
    if window.get("user_intent"):
        lines.append(f"用户任务：{window['user_intent']}")
    if window.get("is_continuation"):
        lines.append("说明：以下片段截取自一段长思考的中后段，请自然承接其逻辑，首个有意义片段可作为新阶段 `PHASE`。")
    lines.append(f"共 {len(window['chunks'])} 个按时间顺序到达的原始思考片段：")
    for idx, ch in enumerate(window["chunks"]):
        lines.append(f"\n--- chunk[{idx}] ---\n{ch}")
    lines.append("\n请严格按 JSON 格式返回所有片段的逐条因果标注。")
    return "\n".join(lines)


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def unroll_window_to_sft(window: dict[str, Any], teacher_obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically unroll GPT whole-window labels into single-step MiniCPM5-1B SFT examples."""
    steps = teacher_obj.get("steps")
    chunks: list[str] = window.get("chunks") or []
    if not isinstance(steps, list) or not chunks:
        return []

    by_idx: dict[int, dict[str, Any]] = {}
    for s in steps:
        if isinstance(s, dict) and isinstance(s.get("chunk_idx"), int):
            by_idx[s["chunk_idx"]] = s

    examples: list[dict[str, Any]] = []
    current_stage = ""
    recent_updates: deque[str] = deque(maxlen=5)
    steps_since_header = 99
    user_intent = str(window.get("user_intent") or "")

    for idx, chunk in enumerate(chunks):
        step = by_idx.get(idx)
        if step is None:
            continue
        action = str(step.get("action") or "").strip().upper()
        raw_hdr = str(step.get("header") or "").strip().strip("*#：: ")
        raw_sum = str(step.get("summary") or "").strip()

        if action == "SKIP":
            target = "[SKIP]"
            norm_hdr: str | None = None
            norm_sent: str | None = None
        else:
            raw_combined = f"**{raw_hdr}**\n{raw_sum}" if (action == "PHASE" and raw_hdr) else raw_sum
            emitted, norm_hdr, norm_sent = normalize_hybrid_output(
                raw_combined,
                list(recent_updates),
                current_stage=current_stage,
                steps_since_header=steps_since_header,
                min_steps_between_headers=2,
                display_mode="zh_hybrid",
            )
            if not emitted:
                action = "SKIP"
                target = "[SKIP]"
                norm_hdr = None
                norm_sent = None
            else:
                target = emitted
                action = "PHASE" if norm_hdr else "STEP"

        user_prompt = build_user_prompt(
            user_intent=user_intent,
            recent_updates=list(recent_updates),
            chunk=chunk,
            allow_skip=True,
            style="zh_hybrid",
            current_stage=current_stage,
        )

        examples.append(
            {
                "id": f"{window['window_id']}__c{idx}",
                "split": window.get("split", "train"),
                "family": window.get("family", "unknown"),
                "source": window.get("source", "unknown"),
                "action": action,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_HYBRID},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": target},
                ],
            }
        )

        # Advance rolling causal state identically to live proxy runtime!
        if action != "SKIP":
            if norm_hdr:
                current_stage = norm_hdr
                steps_since_header = 0
            else:
                steps_since_header += 1
            if norm_sent:
                recent_updates.append(norm_sent)

    return examples


def export_openai_batch(
    *,
    windows_path: Path,
    batch_out_path: Path,
    model: str,
    max_tokens: int,
) -> None:
    count = 0
    batch_out_path.parent.mkdir(parents=True, exist_ok=True)
    with windows_path.open("r", encoding="utf-8") as fin, batch_out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            win = json.loads(line)
            req = {
                "custom_id": win["window_id"],
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                        {"role": "user", "content": build_teacher_user_prompt(win)},
                    ],
                },
            }
            fout.write(json.dumps(req, ensure_ascii=False) + "\n")
            count += 1
    print(f"Exported {count} OpenAI Batch API requests -> {batch_out_path}")


def import_openai_batch(
    *,
    windows_path: Path,
    batch_result_path: Path,
    sft_dir: Path,
) -> None:
    windows: dict[str, dict[str, Any]] = {}
    with windows_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                w = json.loads(line)
                windows[w["window_id"]] = w

    train_out = sft_dir / "minicpm5_train.jsonl"
    val_out = sft_dir / "minicpm5_val.jsonl"
    sft_dir.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    with (
        batch_result_path.open("r", encoding="utf-8") as fin,
        train_out.open("w", encoding="utf-8") as f_tr,
        val_out.open("w", encoding="utf-8") as f_va,
    ):
        for line in fin:
            if not line.strip():
                continue
            item = json.loads(line)
            cid = item.get("custom_id")
            win = windows.get(cid)
            if not win:
                continue
            body = ((item.get("response") or {}).get("body")) or {}
            choices = body.get("choices") or []
            if not choices:
                counts["failed"] += 1
                continue
            content = ((choices[0].get("message") or {}).get("content")) or ""
            parsed = _extract_json_obj(content)
            if not parsed:
                counts["bad_json"] += 1
                continue
            exs = unroll_window_to_sft(win, parsed)
            for ex in exs:
                target_fh = f_va if ex["split"] == "val" else f_tr
                target_fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
                counts[f"split:{ex['split']}"] += 1
                counts[f"action:{ex['action']}"] += 1
    print("Import complete:", dict(counts))


async def run_live_api(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing API key. Pass --api-key or set OPENAI_API_KEY.")

    windows_path = Path(args.windows)
    raw_labels_path = Path(args.raw_labels)
    raw_labels_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if raw_labels_path.exists():
        with raw_labels_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["window_id"])
                    except Exception:
                        pass

    windows: list[dict[str, Any]] = []
    with windows_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                w = json.loads(line)
                if w["window_id"] not in done_ids:
                    windows.append(w)

    if args.limit > 0:
        windows = windows[: args.limit]

    print(f"Distilling {len(windows)} windows with {args.model} @ {args.base_url} (already done: {len(done_ids)})")
    if not windows:
        return

    url = args.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    ok = 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=15.0)) as client:

        async def _worker(win: dict[str, Any]) -> None:
            nonlocal ok
            body = {
                "model": args.model,
                "response_format": {"type": "json_object"},
                "temperature": 0.2,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                    {"role": "user", "content": build_teacher_user_prompt(win)},
                ],
            }
            async with sem:
                for attempt in range(3):
                    try:
                        r = await client.post(url, headers=headers, json=body)
                        if r.status_code in (429, 500, 502, 503, 504):
                            await asyncio.sleep(2.0 * (attempt + 1))
                            continue
                        r.raise_for_status()
                        content = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        parsed = _extract_json_obj(content)
                        if parsed:
                            async with lock:
                                with raw_labels_path.open("a", encoding="utf-8") as fout:
                                    fout.write(
                                        json.dumps({"window_id": win["window_id"], "teacher": parsed}, ensure_ascii=False)
                                        + "\n"
                                    )
                                ok += 1
                                print(f"[{ok}/{len(windows)}] labeled {win['window_id']} ({len(win['chunks'])} chunks)", flush=True)
                            return
                    except Exception as exc:
                        if attempt == 2:
                            print(f"[FAIL] {win['window_id']}: {exc}", flush=True)
                        await asyncio.sleep(2.0 * (attempt + 1))

        await asyncio.gather(*(_worker(w) for w in windows))

    # Automatically unroll all collected raw labels into train/val SFT files!
    unroll_raw_labels_file(windows_path=windows_path, raw_labels_path=raw_labels_path, sft_dir=Path(args.sft_dir))


def unroll_raw_labels_file(*, windows_path: Path, raw_labels_path: Path, sft_dir: Path) -> None:
    windows: dict[str, dict[str, Any]] = {}
    with windows_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                w = json.loads(line)
                windows[w["window_id"]] = w

    sft_dir.mkdir(parents=True, exist_ok=True)
    train_out = sft_dir / "minicpm5_train.jsonl"
    val_out = sft_dir / "minicpm5_val.jsonl"
    counts = Counter()

    with (
        raw_labels_path.open("r", encoding="utf-8") as fin,
        train_out.open("w", encoding="utf-8") as f_tr,
        val_out.open("w", encoding="utf-8") as f_va,
    ):
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            win = windows.get(rec["window_id"])
            if not win:
                continue
            exs = unroll_window_to_sft(win, rec["teacher"])
            for ex in exs:
                (f_va if ex["split"] == "val" else f_tr).write(json.dumps(ex, ensure_ascii=False) + "\n")
                counts[f"split:{ex['split']}"] += 1
                counts[f"action:{ex['action']}"] += 1

    print(f"Unrolled SFT dataset -> {train_out} & {val_out}: {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1B GPT causal distillation (Live API or OpenAI Batch API).")
    parser.add_argument("--mode", choices=["live", "export-batch", "import-batch", "unroll"], default="export-batch")
    parser.add_argument("--windows", default="data/distill_input/windows_for_gpt.jsonl")
    parser.add_argument("--batch-file", default="data/distill_input/openai_batch_requests.jsonl")
    parser.add_argument("--batch-result", default="data/distill_output/openai_batch_results.jsonl")
    parser.add_argument("--raw-labels", default="data/distill_output/gpt_window_labels.jsonl")
    parser.add_argument("--sft-dir", default="data/sft")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--max-tokens", type=int, default=3500)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "export-batch":
        export_openai_batch(
            windows_path=Path(args.windows),
            batch_out_path=Path(args.batch_file),
            model=args.model,
            max_tokens=args.max_tokens,
        )
    elif args.mode == "import-batch":
        import_openai_batch(
            windows_path=Path(args.windows),
            batch_result_path=Path(args.batch_result),
            sft_dir=Path(args.sft_dir),
        )
    elif args.mode == "unroll":
        unroll_raw_labels_file(
            windows_path=Path(args.windows),
            raw_labels_path=Path(args.raw_labels),
            sft_dir=Path(args.sft_dir),
        )
    else:
        asyncio.run(run_live_api(args))


if __name__ == "__main__":
    main()
