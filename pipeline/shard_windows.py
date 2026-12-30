from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def make_shards(
    *,
    windows_path: Path,
    existing_labels_path: Path,
    shard_in_dir: Path,
    shard_size: int = 45,
) -> None:
    existing_ids = {r["window_id"] for r in _read_jsonl(existing_labels_path) if r.get("window_id")}
    windows = [w for w in _read_jsonl(windows_path) if w["window_id"] not in existing_ids]

    shard_in_dir.mkdir(parents=True, exist_ok=True)
    num_shards = (len(windows) + shard_size - 1) // shard_size
    # Distribute round-robin so every shard inherits identical 5-family + train/val balance!
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    for i, w in enumerate(windows):
        buckets[i % num_shards].append(w)

    for idx, items in enumerate(buckets):
        p = shard_in_dir / f"shard_{idx:02d}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"Created {num_shards} balanced shards ({len(windows)} pending windows; "
        f"{len(existing_ids)} already labeled) in {shard_in_dir}"
    )


def peek_shard(shard_name: str, *, offset: int, limit: int, shard_in_dir: Path, shard_out_dir: Path) -> None:
    in_path = shard_in_dir / f"{shard_name}.jsonl"
    out_path = shard_out_dir / f"{shard_name}.jsonl"
    done_ids = {r["window_id"] for r in _read_jsonl(out_path) if r.get("window_id")}
    pending = [w for w in _read_jsonl(in_path) if w["window_id"] not in done_ids]
    batch = pending[offset : offset + limit]
    print(f"=== {shard_name}: total_pending={len(pending)} showing {len(batch)} (offset={offset}) ===")
    for w in batch:
        print(f"\n### WINDOW_ID: {w['window_id']}")
        if w.get("user_intent"):
            print(f"Task: {w['user_intent'][:220]}")
        if w.get("is_continuation"):
            print("(continuation of a longer reasoning trace)")
        print(f"Chunks count: {len(w['chunks'])}")
        for ci, ch in enumerate(w["chunks"]):
            print(f"--- chunk[{ci}] ---\n{ch}")


def verify_shard(shard_name: str, *, shard_in_dir: Path, shard_out_dir: Path) -> int:
    in_path = shard_in_dir / f"{shard_name}.jsonl"
    out_path = shard_out_dir / f"{shard_name}.jsonl"
    in_windows = {w["window_id"]: w for w in _read_jsonl(in_path)}

    if not out_path.exists():
        print(f"[FAIL] Output file does not exist: {out_path}")
        return 1

    out_records: dict[str, dict[str, Any]] = {}
    bad_lines = 0
    with out_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                wid = obj["window_id"]
                out_records[wid] = obj
            except Exception as exc:
                print(f"[BAD JSON] line {lineno}: {exc}")
                bad_lines += 1

    missing_wids = [wid for wid in in_windows if wid not in out_records]
    incomplete_chunks: list[str] = []
    actions = Counter()

    for wid, win in in_windows.items():
        rec = out_records.get(wid)
        if not rec:
            continue
        steps = ((rec.get("teacher") or {}).get("steps")) or []
        got_idxs = {s.get("chunk_idx") for s in steps if isinstance(s, dict)}
        expected = set(range(len(win["chunks"])))
        if got_idxs != expected:
            incomplete_chunks.append(f"{wid} (expected {len(expected)}, got {len(got_idxs)})")
        for s in steps:
            if isinstance(s, dict):
                actions[str(s.get("action") or "").upper()] += 1

    total_steps = max(1, sum(actions.values()))
    ratios = {k: f"{v} ({v/total_steps*100:.1f}%)" for k, v in actions.items()}
    print(f"=== Verify {shard_name} ===")
    print(f"  windows: {len(out_records)}/{len(in_windows)} | bad_json={bad_lines} | incomplete={len(incomplete_chunks)}")
    print(f"  actions: {ratios}")
    if missing_wids:
        print(f"  missing_wids ({len(missing_wids)}): {missing_wids[:10]}")
    if incomplete_chunks:
        print(f"  incomplete ({len(incomplete_chunks)}): {incomplete_chunks[:10]}")

    return 0 if (bad_lines == 0 and not missing_wids and not incomplete_chunks) else 1


def merge_shards(
    *,
    shard_out_dir: Path,
    target_labels_path: Path,
) -> None:
    merged: dict[str, dict[str, Any]] = {}
    for rec in _read_jsonl(target_labels_path):
        if rec.get("window_id"):
            merged[rec["window_id"]] = rec
    before = len(merged)

    if shard_out_dir.exists():
        for sp in sorted(shard_out_dir.glob("shard_*.jsonl")):
            for rec in _read_jsonl(sp):
                if rec.get("window_id"):
                    merged[rec["window_id"]] = rec

    target_labels_path.parent.mkdir(parents=True, exist_ok=True)
    with target_labels_path.open("w", encoding="utf-8") as fh:
        for rec in merged.values():
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Merged shards into {target_labels_path}: {before} -> {len(merged)} unique windows (+{len(merged) - before})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard, peek, verify, and merge Phase 1B distillation windows.")
    parser.add_argument("--make-shards", action="store_true")
    parser.add_argument("--shard-size", type=int, default=45)
    parser.add_argument("--peek", default="", help="Shard name to peek pending windows, e.g. shard_00")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--verify-shard", default="", help="Shard name to verify, e.g. shard_00")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--windows", default="data/distill_input/windows_for_gpt.jsonl")
    parser.add_argument("--labels", default="data/distill_output/gpt_window_labels.jsonl")
    parser.add_argument("--shard-in-dir", default="data/distill_input/shards")
    parser.add_argument("--shard-out-dir", default="data/distill_output/shards")
    args = parser.parse_args()

    if args.make_shards:
        make_shards(
            windows_path=Path(args.windows),
            existing_labels_path=Path(args.labels),
            shard_in_dir=Path(args.shard_in_dir),
            shard_size=args.shard_size,
        )
    elif args.peek:
        peek_shard(
            args.peek,
            offset=args.offset,
            limit=args.limit,
            shard_in_dir=Path(args.shard_in_dir),
            shard_out_dir=Path(args.shard_out_dir),
        )
    elif args.verify_shard:
        raise SystemExit(
            verify_shard(
                args.verify_shard,
                shard_in_dir=Path(args.shard_in_dir),
                shard_out_dir=Path(args.shard_out_dir),
            )
        )
    elif args.merge:
        merge_shards(
            shard_out_dir=Path(args.shard_out_dir),
            target_labels_path=Path(args.labels),
        )


if __name__ == "__main__":
    main()
