from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def inspect_sft_file(path: Path, sample_n: int = 6) -> None:
    if not path.exists():
        print(f"Not found: {path}")
        return
    recs = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    actions = Counter(r.get("action") for r in recs)
    families = Counter(r.get("family") for r in recs)
    total = max(1, len(recs))
    print(f"=== {path} (n={len(recs):,}) ===")
    print("  actions:", {k: f"{v} ({v/total*100:.1f}%)" for k, v in actions.items()})
    print("  families:", dict(families))

    # Check output lengths
    out_lens = [len(r["messages"][-1]["content"]) for r in recs if r.get("action") != "SKIP"]
    if out_lens:
        out_lens.sort()
        print(f"  non-skip output chars: median={out_lens[len(out_lens)//2]}, p95={out_lens[int(len(out_lens)*0.95)]}, max={out_lens[-1]}")

    rng = random.Random(42)
    print("  spot check:")
    for ex in rng.sample(recs, min(sample_n, len(recs))):
        out = ex["messages"][-1]["content"].replace("\n", " / ")
        print(f"    [{ex.get('family')}|{ex.get('action')}] {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate distilled MiniCPM5-1B SFT JSONL files.")
    parser.add_argument("--sft-dir", default="data/sft")
    args = parser.parse_args()
    d = Path(args.sft_dir)
    inspect_sft_file(d / "minicpm5_train.jsonl")
    inspect_sft_file(d / "minicpm5_val.jsonl", sample_n=3)


if __name__ == "__main__":
    main()
