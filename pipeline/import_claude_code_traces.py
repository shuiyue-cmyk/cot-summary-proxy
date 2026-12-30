from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from cot_proxy.chunker import slice_full_cot
from pipeline.prepare_distill_batch import (
    _apply_coalescing_aug,
    _split_into_windows,
    load_jsonl,
)

DEFAULT_SOURCE_DIR = Path("data/claude_code_logs")


def extract_claude_code_traces(source_dir: Path, raw_out_path: Path, min_chars: int = 200) -> list[dict[str, Any]]:
    """Extract all deepseek-v4.1-flash thinking blocks from Claude Code CLI stream-json logs."""
    files = sorted(source_dir.glob("m*_out.jsonl"))
    records: list[dict[str, Any]] = []

    for fp in files:
        session_tag = fp.stem.replace("_out", "")
        # Try to read matching *_prompt.txt for a clean concise task intent (optional)
        prompt_hint = ""
        prompt_file = fp.with_name(f"{session_tag}_prompt.txt")
        if prompt_file.exists():
            try:
                prompt_hint = prompt_file.read_text(encoding="utf-8", errors="ignore").strip().replace("\n", " ")[:260]
            except Exception:
                prompt_hint = ""

        turn_idx = 0
        with fp.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                msg = obj.get("message")
                if not isinstance(msg, dict) or msg.get("role") != "assistant":
                    continue
                model = str(msg.get("model") or "deepseek-v4.1-flash")
                if "deepseek" not in model.lower():
                    continue
                for blk in msg.get("content") or []:
                    if not isinstance(blk, dict) or blk.get("type") != "thinking":
                        continue
                    txt = str(blk.get("thinking") or "").strip()
                    if len(txt) < min_chars:
                        continue
                    chunks = [c.strip() for c in slice_full_cot(txt) if c.strip()]
                    if not chunks:
                        continue
                    turn_idx += 1
                    records.append(
                        {
                            "sample_id": f"cc_{session_tag}_t{turn_idx:04d}",
                            "source": "claude_code_cli",
                            "session": session_tag,
                            "category": "agent_coding",
                            "model": model,
                            "reasoning_effort": "max",
                            "prompt": prompt_hint,
                            "thinking_chars": len(txt),
                            "chunks": chunks,
                        }
                    )

    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


def append_claude_code_windows(
    *,
    records: list[dict[str, Any]],
    master_windows_path: Path,
    wave3_windows_path: Path,
    d_input_dir: Path,
    chunk_budget: int = 3500,
    start_batch_num: int = 52,
    batch_size: int = 30,
    seed: int = 2027,
    val_ratio: float = 0.05,
    max_window_chunks: int = 24,
    max_windows_per_trace: int = 2,
) -> dict[str, Any]:
    existing_windows = load_jsonl(master_windows_path)
    existing_wids = {w["window_id"] for w in existing_windows}
    existing_traces = {(w["family"], str(w["sample_id"])) for w in existing_windows}
    existing_chunks = sum(len(w["chunks"]) for w in existing_windows)

    rng = random.Random(seed)

    # Group by session for round-robin balance across all 6 real coding runs
    by_session: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if ("deepseek", rec["sample_id"]) in existing_traces:
            continue
        by_session.setdefault(rec["session"], []).append(rec)

    # Within each session, stratify shuffle: keep a healthy mix of longer debugging traces & shorter tool turns
    for sess, items in by_session.items():
        rng.shuffle(items)

    ordered: list[dict[str, Any]] = []
    sess_keys = sorted(by_session.keys())
    idx_map = {k: 0 for k in sess_keys}
    while True:
        progressed = False
        for k in sess_keys:
            i = idx_map[k]
            if i < len(by_session[k]):
                ordered.append(by_session[k][i])
                idx_map[k] = i + 1
                progressed = True
        if not progressed:
            break

    new_windows: list[dict[str, Any]] = []
    stats_session = Counter()
    stats_split = Counter()
    continuation_windows = 0
    used_chunks = 0

    for rec in ordered:
        if used_chunks >= chunk_budget:
            break
        raw_chunks = [str(c).strip() for c in rec["chunks"] if str(c).strip()]
        if not raw_chunks:
            continue
        aug_chunks = _apply_coalescing_aug(raw_chunks, rng)
        windows = _split_into_windows(aug_chunks, max_window=max_window_chunks)
        if len(windows) > max_windows_per_trace:
            later = rng.sample(windows[1:], k=max_windows_per_trace - 1)
            later.sort(key=lambda pair: pair[0])
            picked = [windows[0], *later]
        else:
            picked = windows

        split_name = "val" if rng.random() < val_ratio else "train"
        user_intent = str(rec.get("prompt") or "").strip().replace("\n", " ")[:260]

        for win_idx, (chunk_offset, win_chunks) in enumerate(picked):
            if used_chunks + len(win_chunks) > chunk_budget + 18 and used_chunks > 0:
                continue
            window_id = f"deepseek__{rec['sample_id']}__w{win_idx}"
            if window_id in existing_wids:
                continue
            existing_wids.add(window_id)
            new_windows.append(
                {
                    "window_id": window_id,
                    "split": split_name,
                    "family": "deepseek",
                    "model": rec.get("model", "deepseek-v4.1-flash"),
                    "source": "claude_code_cli",
                    "category": "agent_coding",
                    "reasoning_effort": "max",
                    "sample_id": rec["sample_id"],
                    "chunk_offset": chunk_offset,
                    "is_continuation": chunk_offset > 0,
                    "user_intent": user_intent,
                    "chunks": win_chunks,
                }
            )
            used_chunks += len(win_chunks)
            stats_session[rec["session"]] += len(win_chunks)
            stats_split[split_name] += len(win_chunks)
            if chunk_offset > 0:
                continuation_windows += 1

    rng.shuffle(new_windows)

    # Backup before appending
    backup_path = master_windows_path.with_name(f"{master_windows_path.stem}_v2_{len(existing_windows)}.jsonl.bak")
    if not backup_path.exists():
        shutil.copy2(master_windows_path, backup_path)

    wave3_windows_path.parent.mkdir(parents=True, exist_ok=True)
    with wave3_windows_path.open("w", encoding="utf-8") as fh:
        for w in new_windows:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")

    with master_windows_path.open("a", encoding="utf-8") as fh:
        for w in new_windows:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")

    # Export to batch_52..jsonl
    d_input_dir.mkdir(parents=True, exist_ok=True)
    num_batches = (len(new_windows) + batch_size - 1) // batch_size
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_batches)]
    for i, w in enumerate(new_windows):
        buckets[i % num_batches].append(w)

    batch_desc: list[str] = []
    for offset, items in enumerate(buckets):
        bnum = start_batch_num + offset
        bp = d_input_dir / f"batch_{bnum}.jsonl"
        with bp.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        batch_desc.append(f"batch_{bnum}.jsonl ({len(items)}w/{sum(len(x['chunks']) for x in items)}c)")

    combined_family = Counter()
    combined_split = Counter()
    for w in existing_windows:
        combined_family[w["family"]] += len(w["chunks"])
        combined_split[w["split"]] += len(w["chunks"])
    combined_family["deepseek"] += used_chunks
    for k, v in stats_split.items():
        combined_split[k] += v

    return {
        "archived_raw_traces": len(records),
        "archived_raw_chunks": sum(len(r["chunks"]) for r in records),
        "new_windows": len(new_windows),
        "new_chunks": used_chunks,
        "new_continuation_windows": continuation_windows,
        "new_chunks_by_session": dict(stats_session),
        "new_chunks_by_split": dict(stats_split),
        "grand_total_windows": len(existing_windows) + len(new_windows),
        "grand_total_chunks": existing_chunks + used_chunks,
        "combined_chunks_by_family": dict(combined_family),
        "combined_chunks_by_split": dict(combined_split),
        "exported_batch_range": f"batch_{start_batch_num}.jsonl .. batch_{start_batch_num + num_batches - 1}.jsonl",
        "exported_batch_count": num_batches,
        "batches": batch_desc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive Claude Code CLI DeepSeek traces and export Wave 3 batches.")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--raw-out", default="data/raw_trajectories/claude_code_deepseek.jsonl")
    parser.add_argument("--master-windows", default="data/distill_input/windows_for_gpt.jsonl")
    parser.add_argument("--wave3-windows", default="data/distill_input/windows_wave3_claude_code.jsonl")
    parser.add_argument("--d-input-dir", default="data/distill_shards/input")
    parser.add_argument("--chunk-budget", type=int, default=3500)
    parser.add_argument("--start-batch-num", type=int, default=52)
    parser.add_argument("--batch-size", type=int, default=30)
    args = parser.parse_args()

    records = extract_claude_code_traces(Path(args.source_dir), Path(args.raw_out))
    summary = append_claude_code_windows(
        records=records,
        master_windows_path=Path(args.master_windows),
        wave3_windows_path=Path(args.wave3_windows),
        d_input_dir=Path(args.d_input_dir),
        chunk_budget=args.chunk_budget,
        start_batch_num=args.start_batch_num,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
