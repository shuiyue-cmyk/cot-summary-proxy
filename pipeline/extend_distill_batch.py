from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from pipeline.prepare_distill_batch import (
    _apply_coalescing_aug,
    _split_into_windows,
    load_jsonl,
)

# Extra chunk budgets per family to bring total from ~17,095 -> ~29,000 chunks
# using strictly unseen trajectories (zero trace overlap with existing 1,100 windows).
# Format: family -> (raw_filename, extra_chunk_budget, max_windows_per_trace)
EXTRA_FAMILY_PLAN: dict[str, tuple[str, int, int]] = {
    "mimo": ("mimo_v26_flash.jsonl", 850, 3),
    "qwen4": ("local_qwen4.jsonl", 2300, 2),
    "hy41": ("hy41_flash.jsonl", 4200, 2),
    "deepseek": ("deepseek_v41.jsonl", 4950, 2),
}


def extend_windows(
    *,
    raw_dir: Path,
    master_windows_path: Path,
    extra_windows_path: Path,
    d_input_dir: Path,
    start_batch_num: int = 25,
    batch_size: int = 30,
    seed: int = 2026,
    val_ratio: float = 0.05,
    max_window_chunks: int = 24,
) -> dict[str, Any]:
    existing_windows = load_jsonl(master_windows_path)
    existing_wids = {w["window_id"] for w in existing_windows}
    existing_traces = {(w["family"], str(w["sample_id"])) for w in existing_windows}
    existing_chunks = sum(len(w["chunks"]) for w in existing_windows)

    rng = random.Random(seed)
    new_windows: list[dict[str, Any]] = []
    stats_family = Counter()
    stats_source = Counter()
    stats_split = Counter()
    continuation_windows = 0

    for family, (fname, chunk_budget, max_wins_per_trace) in EXTRA_FAMILY_PLAN.items():
        fpath = raw_dir / fname
        recs = load_jsonl(fpath)
        if not recs:
            continue

        # Strictly unseen trajectories only (zero overlap with existing 1,100 windows)
        seen_ids: set[str] = set()
        by_source: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            sid = str(r.get("sample_id") or "")
            chunks = r.get("chunks") or []
            if not sid or sid in seen_ids or not chunks:
                continue
            if (family, sid) in existing_traces:
                continue
            seen_ids.add(sid)
            by_source.setdefault(str(r.get("source") or "unknown"), []).append(r)

        for src_items in by_source.values():
            rng.shuffle(src_items)

        # Round-robin across sources for balanced benchmark + agent coverage
        ordered_recs: list[dict[str, Any]] = []
        src_keys = sorted(by_source.keys())
        idx_map = {k: 0 for k in src_keys}
        while True:
            progressed = False
            for k in src_keys:
                i = idx_map[k]
                if i < len(by_source[k]):
                    ordered_recs.append(by_source[k][i])
                    idx_map[k] = i + 1
                    progressed = True
            if not progressed:
                break

        used_chunks = 0
        for rec in ordered_recs:
            if used_chunks >= chunk_budget:
                break
            raw_chunks = [str(c).strip() for c in (rec.get("chunks") or []) if str(c).strip()]
            if not raw_chunks:
                continue
            aug_chunks = _apply_coalescing_aug(raw_chunks, rng)
            windows = _split_into_windows(aug_chunks, max_window=max_window_chunks)

            if len(windows) > max_wins_per_trace:
                # Always keep opening window + random later windows to cover long-horizon tails
                later = rng.sample(windows[1:], k=max_wins_per_trace - 1)
                later.sort(key=lambda pair: pair[0])
                picked = [windows[0], *later]
            else:
                picked = windows

            split_name = "val" if rng.random() < val_ratio else "train"
            user_intent = str(rec.get("prompt") or "").strip().replace("\n", " ")[:280]
            if user_intent.startswith("(local OpenCode"):
                user_intent = ""

            for win_idx, (chunk_offset, win_chunks) in enumerate(picked):
                if used_chunks + len(win_chunks) > chunk_budget + 12 and used_chunks > 0:
                    continue
                window_id = f"{family}__{rec['sample_id']}__w{win_idx}"
                if window_id in existing_wids:
                    continue
                existing_wids.add(window_id)
                new_windows.append(
                    {
                        "window_id": window_id,
                        "split": split_name,
                        "family": family,
                        "model": rec.get("model", family),
                        "source": rec.get("source", "unknown"),
                        "category": rec.get("category", "unknown"),
                        "reasoning_effort": rec.get("reasoning_effort", ""),
                        "sample_id": rec["sample_id"],
                        "chunk_offset": chunk_offset,
                        "is_continuation": chunk_offset > 0,
                        "user_intent": user_intent,
                        "chunks": win_chunks,
                    }
                )
                used_chunks += len(win_chunks)
                stats_family[family] += len(win_chunks)
                stats_source[str(rec.get("source") or "unknown")] += len(win_chunks)
                stats_split[split_name] += len(win_chunks)
                if chunk_offset > 0:
                    continuation_windows += 1

    rng.shuffle(new_windows)

    # Backup original master windows file before appending (never overwrite existing backup)
    backup_path = master_windows_path.with_name(f"{master_windows_path.stem}_v1_{len(existing_windows)}.jsonl.bak")
    if not backup_path.exists():
        shutil.copy2(master_windows_path, backup_path)

    # Save wave2-only windows
    extra_windows_path.parent.mkdir(parents=True, exist_ok=True)
    with extra_windows_path.open("w", encoding="utf-8") as fh:
        for w in new_windows:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")

    # Append cleanly to master windows_for_gpt.jsonl (preserving existing 1,100 lines verbatim)
    with master_windows_path.open("a", encoding="utf-8") as fh:
        for w in new_windows:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")

    # Shard new windows into batch_{start_batch_num}..jsonl
    d_input_dir.mkdir(parents=True, exist_ok=True)
    num_batches = (len(new_windows) + batch_size - 1) // batch_size
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_batches)]
    for i, w in enumerate(new_windows):
        buckets[i % num_batches].append(w)

    batch_files: list[str] = []
    for offset, items in enumerate(buckets):
        bnum = start_batch_num + offset
        bp = d_input_dir / f"batch_{bnum}.jsonl"
        with bp.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        batch_files.append(f"batch_{bnum}.jsonl ({len(items)}w/{sum(len(x['chunks']) for x in items)}c)")

    # Combined totals
    combined_family = Counter()
    combined_split = Counter()
    for w in existing_windows:
        combined_family[w["family"]] += len(w["chunks"])
        combined_split[w["split"]] += len(w["chunks"])
    for k, v in stats_family.items():
        combined_family[k] += v
    for k, v in stats_split.items():
        combined_split[k] += v

    return {
        "backup": str(backup_path),
        "extra_windows_file": str(extra_windows_path),
        "existing_windows": len(existing_windows),
        "existing_chunks": existing_chunks,
        "new_windows": len(new_windows),
        "new_chunks": sum(stats_family.values()),
        "new_continuation_windows": continuation_windows,
        "grand_total_windows": len(existing_windows) + len(new_windows),
        "grand_total_chunks": existing_chunks + sum(stats_family.values()),
        "new_chunks_by_family": dict(stats_family),
        "new_chunks_by_split": dict(stats_split),
        "new_chunks_by_source": dict(stats_source.most_common()),
        "combined_chunks_by_family": dict(combined_family),
        "combined_chunks_by_split": dict(combined_split),
        "exported_batch_range": f"batch_{start_batch_num}.jsonl .. batch_{start_batch_num + num_batches - 1}.jsonl",
        "exported_batch_count": num_batches,
        "sample_batches": batch_files[:3] + ["..."] + batch_files[-2:] if len(batch_files) > 5 else batch_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extend distillation windows to ~29k total chunks and export Gemini App batches.")
    parser.add_argument("--raw-dir", default="data/raw_trajectories")
    parser.add_argument("--master-windows", default="data/distill_input/windows_for_gpt.jsonl")
    parser.add_argument("--extra-windows", default="data/distill_input/windows_wave2_extra.jsonl")
    parser.add_argument("--d-input-dir", default="data/distill_shards/input")
    parser.add_argument("--start-batch-num", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    args = parser.parse_args()

    summary = extend_windows(
        raw_dir=Path(args.raw_dir),
        master_windows_path=Path(args.master_windows),
        extra_windows_path=Path(args.extra_windows),
        d_input_dir=Path(args.d_input_dir),
        start_batch_num=args.start_batch_num,
        batch_size=args.batch_size,
        seed=args.seed,
        val_ratio=args.val_ratio,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
