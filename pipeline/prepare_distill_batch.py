from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

# Balanced target chunk budget per model family (~16,000–18,000 total chunks -> ~16k SFT step examples)
DEFAULT_FAMILY_BUDGETS: dict[str, tuple[str, int]] = {
    "deepseek": ("deepseek_v41.jsonl", 6500),
    "hy41": ("hy41_flash.jsonl", 3500),
    "qwen4": ("local_qwen4.jsonl", 2800),
    "mimo": ("mimo_v26_flash.jsonl", 2200),
    "glm53": ("glm_53_flash.jsonl", 2200),
}


def _apply_coalescing_aug(chunks: list[str], rng: random.Random, merge_prob: float = 0.14) -> list[str]:
    """Randomly merge adjacent chunks (~14%) to mirror online backpressure coalescing."""
    if len(chunks) <= 2:
        return chunks
    out: list[str] = []
    i = 0
    while i < len(chunks):
        if i + 1 < len(chunks) and rng.random() < merge_prob and (len(chunks[i]) + len(chunks[i + 1])) <= 1800:
            out.append(chunks[i] + "\n\n" + chunks[i + 1])
            i += 2
        else:
            out.append(chunks[i])
            i += 1
    return out


def _split_into_windows(chunks: list[str], max_window: int = 24) -> list[tuple[int, list[str]]]:
    """Split marathon trajectories into clean <=24-chunk windows so GPT stays sharp on every step."""
    windows: list[tuple[int, list[str]]] = []
    for start in range(0, len(chunks), max_window):
        sub = chunks[start : start + max_window]
        if sub:
            windows.append((start, sub))
    return windows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    recs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return recs


def prepare_windows(
    *,
    raw_dir: Path,
    out_path: Path,
    seed: int = 42,
    val_ratio: float = 0.06,
    max_window_chunks: int = 24,
    max_windows_per_trace: int = 2,
) -> dict[str, Any]:
    rng = random.Random(seed)
    all_windows: list[dict[str, Any]] = []
    stats_family = Counter()
    stats_source = Counter()
    stats_split = Counter()

    for family, (fname, chunk_budget) in DEFAULT_FAMILY_BUDGETS.items():
        fpath = raw_dir / fname
        recs = load_jsonl(fpath)
        if not recs:
            print(f"[WARN] Missing or empty file for family `{family}`: {fpath}")
            continue

        # Deduplicate by sample_id and group by source for round-robin domain balance.
        seen_ids: set[str] = set()
        by_source: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            sid = str(r.get("sample_id") or "")
            chunks = r.get("chunks") or []
            if not sid or sid in seen_ids or not chunks:
                continue
            seen_ids.add(sid)
            by_source.setdefault(str(r.get("source") or "unknown"), []).append(r)

        for src_items in by_source.values():
            rng.shuffle(src_items)

        # Round-robin across sources so every benchmark/domain gets fair representation.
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

            # For marathon trajectories (>2 windows), sample start + 1 later window so we cover
            # both opening analysis and mid/late-stage pivots without letting 1 trace dominate.
            if len(windows) > max_windows_per_trace:
                picked = [windows[0], rng.choice(windows[1:])]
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
                all_windows.append(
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

    rng.shuffle(all_windows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for w in all_windows:
            fh.write(json.dumps(w, ensure_ascii=False) + "\n")

    summary = {
        "output": str(out_path),
        "total_windows": len(all_windows),
        "total_chunks": sum(stats_family.values()),
        "chunks_by_family": dict(stats_family),
        "chunks_by_split": dict(stats_split),
        "chunks_by_source": dict(stats_source.most_common()),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced 5-family trajectory windows for GPT Phase 1B distillation.")
    parser.add_argument("--raw-dir", default="data/raw_trajectories")
    parser.add_argument("--output", default="data/distill_input/windows_for_gpt.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.06)
    parser.add_argument("--max-window-chunks", type=int, default=24)
    args = parser.parse_args()

    summary = prepare_windows(
        raw_dir=Path(args.raw_dir),
        out_path=Path(args.output),
        seed=args.seed,
        val_ratio=args.val_ratio,
        max_window_chunks=args.max_window_chunks,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
