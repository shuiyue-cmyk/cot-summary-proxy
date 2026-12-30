from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_IN_DIR = Path("data/distill_shards/input")
DEFAULT_OUT_DIR = Path("data/distill_shards/output")

LAZY_RE = re.compile(
    r"(常规流程|标准流程|既定思路|初始设定|初始逻辑|前置分析|标准推导|当前推导|中间验证|当前构造方向|"
    r"常规排查|基本参数|前提已就绪|前提已明确|前提已确立|前提已明|完成收尾|逐步推进|持续推进|继续分析|"
    r"继续推导|常规思路|既定方向|按部就班|推进当前|标准步骤|常规步骤|既定步骤|继续排查|进一步分析)"
)
SPOIL0_RE = re.compile(r"(确认最终|最终结果|最终答案|最终采用|最终确定|结论是|锁定最终)")
ANCHOR_RE = re.compile(r"[A-Za-z0-9_#./\\$=%+-]{2,}")


def _read_jsonl_map(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    recs: dict[str, dict[str, Any]] = {}
    bad = 0
    if not path.exists():
        return recs, 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                wid = obj.get("window_id")
                if wid:
                    recs[wid] = obj
                else:
                    bad += 1
            except Exception:
                bad += 1
    return recs, bad


def peek_batch(batch_num: int, *, in_dir: Path, out_dir: Path, limit: int = 7) -> None:
    in_p = in_dir / f"batch_{batch_num}.jsonl"
    out_p = out_dir / f"batch_{batch_num}.jsonl"
    in_wins: list[dict[str, Any]] = []
    with in_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                in_wins.append(json.loads(line))
    done_map, _ = _read_jsonl_map(out_p)
    pending = [w for w in in_wins if w["window_id"] not in done_map]
    sub = pending[:limit]
    print(f"=== batch_{batch_num}: done={len(done_map)}/{len(in_wins)} | pending={len(pending)} | showing={len(sub)} ===")
    for w in sub:
        print(f"\n### WINDOW_ID: {w['window_id']} (chunks={len(w['chunks'])})")
        if w.get("user_intent"):
            print(f"Task: {w['user_intent'][:220]}")
        if w.get("is_continuation"):
            print("(continuation of a longer reasoning trace)")
        for ci, ch in enumerate(w["chunks"]):
            print(f"--- chunk[{ci}] ---\n{ch}")


def verify_one(batch_num: int, *, in_dir: Path, out_dir: Path, verbose: bool = True) -> dict[str, Any]:
    in_p = in_dir / f"batch_{batch_num}.jsonl"
    out_p = out_dir / f"batch_{batch_num}.jsonl"
    in_wins, _ = _read_jsonl_map(in_p)
    if not out_p.exists():
        return {"batch": batch_num, "exists": False, "expected": len(in_wins), "ok": False, "status": "MISSING_FILE"}

    out_recs, bad_j = _read_jsonl_map(out_p)
    acts = Counter()
    lens: list[int] = []
    sums: list[str] = []
    lazy_hits = 0
    anchor_hits = 0
    spoil0 = 0
    inc_wids: list[str] = []
    missing_wids = [wid for wid in in_wins if wid not in out_recs]
    anom = Counter()

    for wid, win in in_wins.items():
        rec = out_recs.get(wid)
        if not rec:
            continue
        steps = (rec.get("teacher") or rec).get("steps") or []
        by_idx = {s["chunk_idx"]: s for s in steps if isinstance(s, dict) and isinstance(s.get("chunk_idx"), int)}
        expected_idxs = set(range(len(win["chunks"])))
        if set(by_idx.keys()) != expected_idxs:
            inc_wids.append(f"{wid} (exp={len(expected_idxs)}, got={len(by_idx)})")

        prev_act = None
        for idx in range(len(win["chunks"])):
            st = by_idx.get(idx)
            if not st:
                continue
            act = str(st.get("action") or "").strip().upper()
            hdr = str(st.get("header") or "").strip()
            sm = str(st.get("summary") or "").strip()
            acts[act] += 1
            if act == "SKIP":
                if hdr or sm:
                    anom["skip_nonempty"] += 1
            else:
                sums.append(sm)
                lens.append(len(sm))
                if not sm.startswith("我在"):
                    anom["no_wozai"] += 1
                if not sm.endswith(("。", "！", "？")):
                    anom["no_period"] += 1
                if LAZY_RE.search(sm):
                    lazy_hits += 1
                if ANCHOR_RE.search(sm):
                    anchor_hits += 1
                if idx == 0 and len(win["chunks"]) >= 4 and SPOIL0_RE.search(sm):
                    spoil0 += 1
                if act == "PHASE":
                    if not hdr:
                        anom["phase_no_hdr"] += 1
                    elif not hdr.strip("* ").startswith("转折") and prev_act == "PHASE":
                        anom["consec_phase"] += 1
                elif act == "STEP":
                    if hdr:
                        anom["step_with_hdr"] += 1
                else:
                    anom["other_act"] += 1
            prev_act = act

    btot = max(1, sum(acts.values()))
    non_skip = max(1, len(sums))
    med_l = statistics.median(lens) if lens else 0.0
    uniq_pct = len(set(sums)) / non_skip * 100.0
    lazy_pct = lazy_hits / non_skip * 100.0
    anch_pct = anchor_hits / non_skip * 100.0
    phase_pct = acts["PHASE"] / btot * 100.0
    step_pct = acts["STEP"] / btot * 100.0
    skip_pct = acts["SKIP"] / btot * 100.0

    issues: list[str] = []
    if missing_wids:
        issues.append(f"MISS({len(missing_wids)})")
    if bad_j:
        issues.append(f"BADJ({bad_j})")
    if inc_wids:
        issues.append(f"INC({len(inc_wids)})")
    if lazy_pct >= 5.0:
        issues.append("LAZY!")
    if med_l < 20.0:
        issues.append("SHORT!")
    if anch_pct < 38.0:
        issues.append("LOW_ANCH!")
    if uniq_pct < 95.0:
        issues.append("DUP_SUM!")
    if spoil0 >= 5:
        issues.append(f"SPOIL0({spoil0})!")
    if skip_pct < 12.0 or skip_pct > 55.0:
        issues.append("SKIP_SKEW!")
    if phase_pct < 8.0 or phase_pct > 36.0:
        issues.append("PHASE_SKEW!")
    if sum(anom.values()) > 0:
        issues.append("FMT(" + ",".join(f"{k}={v}" for k, v in anom.items()) + ")")

    strict_ok = (not missing_wids) and (bad_j == 0) and (not inc_wids) and (sum(anom.values()) == 0) and (lazy_pct < 5.0) and (spoil0 < 5) and (anch_pct >= 38.0) and (uniq_pct >= 95.0)
    res = {
        "batch": batch_num,
        "exists": True,
        "got": len(out_recs),
        "expected": len(in_wins),
        "bad_j": bad_j,
        "inc": len(inc_wids),
        "phase_pct": phase_pct,
        "step_pct": step_pct,
        "skip_pct": skip_pct,
        "med_l": med_l,
        "uniq_pct": uniq_pct,
        "lazy_pct": lazy_pct,
        "anch_pct": anch_pct,
        "spoil0": spoil0,
        "steps": sum(acts.values()),
        "acts": dict(acts),
        "anom": dict(anom),
        "status": "OK" if not issues else "; ".join(issues),
        "ok": strict_ok,
        "missing_wids": missing_wids,
        "inc_wids": inc_wids,
    }
    if verbose:
        print(f"=== Verify batch_{batch_num} ===")
        print(f"  windows: {res['got']}/{res['expected']} | bad_json={bad_j} | incomplete={len(inc_wids)} | steps={res['steps']}")
        print(f"  actions: PHASE={phase_pct:.1f}% STEP={step_pct:.1f}% SKIP={skip_pct:.1f}%")
        print(f"  quality: med_len={med_l:.1f} uniq={uniq_pct:.1f}% lazy={lazy_pct:.1f}% anchor={anch_pct:.1f}% spoil0={spoil0} anom={dict(anom)}")
        print(f"  status : {res['status']} | strict_ok={strict_ok}")
        if missing_wids:
            print(f"  missing_wids ({len(missing_wids)}): {missing_wids[:10]}")
        if inc_wids:
            print(f"  inc_wids ({len(inc_wids)}): {inc_wids[:10]}")
    return res


def audit_all(*, in_dir: Path, out_dir: Path, max_batch: int = 63) -> None:
    print(f"{'Batch':<8} {'Wins':<6} {'BadJ':<4} {'Inc':<3} {'PHASE%':<7} {'STEP%':<7} {'SKIP%':<7} {'MedL':<5} {'Uniq%':<6} {'Lazy%':<6} {'Anch%':<6} {'Sp0':<3} {'Status'}")
    print("-" * 102)
    missing_files: list[int] = []
    severe: list[tuple[int, str]] = []
    tot_wins = 0
    tot_exp = 0
    tot_acts = Counter()
    for b in range(1, max_batch + 1):
        if not (in_dir / f"batch_{b}.jsonl").exists():
            continue
        r = verify_one(b, in_dir=in_dir, out_dir=out_dir, verbose=False)
        if not r["exists"]:
            missing_files.append(b)
            continue
        tot_wins += r["got"]
        tot_exp += r["expected"]
        for k, v in r["acts"].items():
            tot_acts[k] += v
        st = r["status"]
        if any(tag in st for tag in ("LAZY!", "SHORT!", "LOW_ANCH!", "DUP_SUM!", "SPOIL0", "BADJ", "MISS", "SKIP_SKEW", "PHASE_SKEW", "FMT")):
            severe.append((b, st))
        print(f"batch_{b:<2} {r['got']:2d}/{r['expected']:<3d} {r['bad_j']:<4d} {r['inc']:<3d} {r['phase_pct']:5.1f}%  {r['step_pct']:5.1f}%  {r['skip_pct']:5.1f}%  {r['med_l']:4.1f}  {r['uniq_pct']:5.1f}% {r['lazy_pct']:5.1f}% {r['anch_pct']:5.1f}% {r['spoil0']:<3d} {st}")
    ts = max(1, sum(tot_acts.values()))
    print(f"\n=== AUDIT SUMMARY (1..{max_batch}) ===")
    print(f"Checked: {tot_wins}/{tot_exp} windows ({ts} steps) | Missing files: {missing_files}")
    print(f"Actions: PHASE={tot_acts['PHASE']} ({tot_acts['PHASE']/ts*100:.1f}%), STEP={tot_acts['STEP']} ({tot_acts['STEP']/ts*100:.1f}%), SKIP={tot_acts['SKIP']} ({tot_acts['SKIP']/ts*100:.1f}%)")
    print(f"Severe flagged ({len(severe)}): {severe}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Peek, verify, and audit distillation batch shards.")
    parser.add_argument("--in-dir", default=str(DEFAULT_IN_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--peek", type=int, default=0)
    parser.add_argument("--limit", type=int, default=7)
    parser.add_argument("--verify", type=int, default=0)
    parser.add_argument("--audit-all", action="store_true")
    parser.add_argument("--max-batch", type=int, default=63)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    if args.peek > 0:
        peek_batch(args.peek, in_dir=in_dir, out_dir=out_dir, limit=args.limit)
    elif args.verify > 0:
        r = verify_one(args.verify, in_dir=in_dir, out_dir=out_dir, verbose=True)
        raise SystemExit(0 if r["ok"] else 1)
    elif args.audit_all:
        audit_all(in_dir=in_dir, out_dir=out_dir, max_batch=args.max_batch)


if __name__ == "__main__":
    main()
