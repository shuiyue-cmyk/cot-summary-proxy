from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LLAMA_IMATRIX = Path(os.environ.get("LLAMA_IMATRIX_BIN", "llama-imatrix"))
LLAMA_QUANTIZE = Path(os.environ.get("LLAMA_QUANTIZE_BIN", "llama-quantize"))
WORK_DIR = Path(os.environ.get("COT_WORK_DIR", "models/work"))
MODELS_DIR = Path(os.environ.get("COT_MODELS_DIR", "models"))

# Strictly lock candidate quant pool to {BF16, Q8_0, Q6_K}
# (ggml_type names only; mix aliases like iq2_m / iq3_m are not ggml_types)
EXCLUDE_TYPES = (
    "q1_0,iq1_s,iq1_m,tq1_0,tq2_0,q2_0,iq2_xxs,iq2_xs,iq2_s,q2_k,"
    "iq3_xxs,iq3_s,q3_k,mxfp4,q4_0,q4_1,iq4_nl,iq4_xs,q4_k,"
    "q5_0,q5_1,q5_k,f16,f32"
)

GENERAL_ZH_TECH_SNIPPETS = [
    """在分布式系统与异步 I/O 代理架构中，流式响应（Server-Sent Events, SSE）的核心挑战在于背压控制与低延迟转发。
当上游大模型持续输出思维链（Chain-of-Thought）增量 token 时，代理层需要通过状态机解析增量块，在不阻塞主输出流的前提下，
对已完成语义切分的片段触发并发摘要。为确保客户端多轮对话的上下文一致性，本地 SQLite WAL 缓存会以规范化哈希索引原始思考内容，
在后续请求回传历史消息时无损还原未压缩的原始推理轨迹，避免上游服务端出现推理状态漂移或签名校验失败。""",
    """现代大语言模型推理引擎（如 llama.cpp）依赖 KV Cache 前缀复用技术来大幅降低系统提示词的重复计算开销。
对于采用分组查询注意力（Grouped-Query Attention, GQA）且仅含 2 个 KV Head 的紧凑型 Transformer 架构，
4096 上下文长度的 FP16 KV Cache 仅占用约数十兆字节显存。因此在 1B~2.5B 参数量级下，保留未量化的 F16 KV Cache，
并将词嵌入层（token_embd）、输出投影层（output）及首尾关键注意力层保持在原生 BF16 精度，可在极低显存占用下实现近乎无损的指令遵循表现。""",
    """数据库事务隔离级别与并发控制机制直接决定了高并发写入场景下的吞吐量与一致性边界。
SQLite 开启 Write-Ahead Logging（WAL）模式后，读操作与写操作互不阻塞：读取端始终看到事务开始瞬间的一致性快照，
而写入端将增量页顺序追加到 WAL 文件，待检查点（checkpoint）触发时再批量写回主库文件。
在多协程 FastAPI 服务中配合连接池与超时重试，即可在零外部依赖条件下实现毫秒级持久化状态同步。""",
    """数值量化（Post-Training Quantization, PTQ）的本质是在有限比特预算下最小化权重扰动引起的激活输出误差。
重要性矩阵（Importance Matrix, imatrix）通过在代表性校准集上累计前向激活的二阶统计量（平方均值），
量化每个权重通道对真实任务输出的敏感度。动态混合精度分配器结合 imatrix 敏感度与张量大小，
把最关键的注意力输出投影与 FFN 下投影优先留在 Q8_0 或 BF16，仅对冗余度较高的局部权重适度下探至 Q6_K，
从而在相同平均比特宽度（BPW）下获得远超均匀量化的困惑度与任务精度表现。""",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_calibration_file(
    *,
    train_path: Path,
    val_path: Path,
    out_path: Path,
    tokenizer_id: str = "openbmb/MiniCPM5-1B-SFT",
    num_cot_samples: int = 300,
    general_token_ratio: float = 0.15,
    seed: int = 2026,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    rows = _load_jsonl(train_path) + _load_jsonl(val_path)

    # Stratify by (family, action) so all 5 families & PHASE/STEP/SKIP are well-represented
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[(str(r.get("family", "unknown")), str(r.get("action", "STEP")).upper())].append(r)
    for items in buckets.values():
        rng.shuffle(items)

    # Round-robin across (family, action) strata until num_cot_samples reached
    keys = sorted(buckets.keys())
    idx_map = {k: 0 for k in keys}
    picked: list[dict[str, Any]] = []
    while len(picked) < num_cot_samples:
        progressed = False
        for k in keys:
            if len(picked) >= num_cot_samples:
                break
            i = idx_map[k]
            if i < len(buckets[k]):
                picked.append(buckets[k][i])
                idx_map[k] = i + 1
                progressed = True
        if not progressed:
            break

    rng.shuffle(picked)
    cot_blocks: list[str] = []
    cot_tokens = 0
    fam_cnt = Counter()
    act_cnt = Counter()

    for r in picked:
        msgs = r["messages"]
        prompt = tok.apply_chat_template(
            msgs[:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full = prompt + str(msgs[2]["content"]).strip() + "<|im_end|>\n"
        cot_blocks.append(full)
        cot_tokens += len(tok.encode(full, add_special_tokens=False))
        fam_cnt[r.get("family", "unknown")] += 1
        act_cnt[r.get("action", "STEP")] += 1

    # Mix ~15% general EN/ZH technical & code text to avoid overly narrow activation stats
    target_gen_tokens = int(cot_tokens * (general_token_ratio / (1.0 - general_token_ratio)))
    gen_blocks: list[str] = []
    gen_tokens = 0

    for snippet in GENERAL_ZH_TECH_SNIPPETS:
        t = len(tok.encode(snippet, add_special_tokens=False))
        gen_blocks.append(snippet.strip() + "\n")
        gen_tokens += t

    # Add clean Python source chunks from repo (English/technical code diversity)
    repo_root = Path.cwd()
    code_files = sorted(list((repo_root / "src" / "cot_proxy").glob("*.py")) + list((repo_root / "pipeline").glob("*.py")))
    rng.shuffle(code_files)
    for cf in code_files:
        if gen_tokens >= target_gen_tokens:
            break
        txt = cf.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            continue
        # Slice into ~2500-char technical code segments
        for start in range(0, len(txt), 2500):
            if gen_tokens >= target_gen_tokens:
                break
            seg = f"# File: {cf.name}\n{txt[start : start + 2500].strip()}\n"
            t = len(tok.encode(seg, add_special_tokens=False))
            gen_blocks.append(seg)
            gen_tokens += t

    # Interleave general blocks evenly throughout CoT blocks so llama-imatrix chunks cover both distributions
    all_blocks: list[str] = []
    step = max(1, len(cot_blocks) // max(1, len(gen_blocks)))
    gi = 0
    for ci, blk in enumerate(cot_blocks):
        all_blocks.append(blk)
        if (ci + 1) % step == 0 and gi < len(gen_blocks):
            all_blocks.append(gen_blocks[gi])
            gi += 1
    while gi < len(gen_blocks):
        all_blocks.append(gen_blocks[gi])
        gi += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(all_blocks), encoding="utf-8")

    total_tokens = cot_tokens + gen_tokens
    summary = {
        "calib_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "cot_samples": len(cot_blocks),
        "cot_tokens": cot_tokens,
        "general_blocks": len(gen_blocks),
        "general_tokens": gen_tokens,
        "general_ratio_pct": round(gen_tokens / max(1, total_tokens) * 100, 2),
        "total_tokens": total_tokens,
        "families": dict(fam_cnt),
        "actions": dict(act_cnt),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run_imatrix(*, bf16_gguf: Path, calib_path: Path, imatrix_out: Path, ctx_size: int = 1024, chunks: int = 220) -> None:
    imatrix_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(LLAMA_IMATRIX),
        "-m",
        str(bf16_gguf),
        "-f",
        str(calib_path),
        "-o",
        str(imatrix_out),
        "-ngl",
        "99",
        "-c",
        str(ctx_size),
        "--chunks",
        str(chunks),
    ]
    print(">>> Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_quantize(
    *,
    bf16_gguf: Path,
    out_gguf: Path,
    imatrix_path: Path,
    state_file: Path,
    target_bpw: float,
    last_layer_idx: int,
    lock_edges: bool = True,
    dry_run: bool = False,
) -> None:
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(LLAMA_QUANTIZE),
        "--imatrix",
        str(imatrix_path),
        "--token-embedding-type",
        "bf16",
        "--output-tensor-type",
        "bf16",
        "--target-exclude",
        EXCLUDE_TYPES,
        "--target-bpw",
        f"{target_bpw:.2f}",
        "--state-file",
        str(state_file),
    ]
    if lock_edges:
        cmd += [
            "--tensor-type",
            r"blk\.0\..*=bf16",
            "--tensor-type",
            rf"blk\.{last_layer_idx}\..*=bf16",
        ]
    if dry_run:
        cmd.append("--dry-run")
    cmd += [str(bf16_gguf), str(out_gguf), "Q8_0"]
    print(">>> Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CoT calibration set, generate imatrix, and run UDQ8 quantization.")
    parser.add_argument("--build-calib", action="store_true")
    parser.add_argument("--train-file", default="data/sft/minicpm5_train.jsonl")
    parser.add_argument("--val-file", default="data/sft/minicpm5_val.jsonl")
    parser.add_argument("--calib-file", default=str(WORK_DIR / "cot_calib.txt"))
    parser.add_argument("--run-imatrix", action="store_true")
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bf16-gguf", default="")
    parser.add_argument("--out-gguf", default="")
    parser.add_argument("--imatrix", default="")
    parser.add_argument("--state-file", default="")
    parser.add_argument("--target-bpw", type=float, default=9.5)
    parser.add_argument("--last-layer", type=int, default=23, help="23 for 1B (24 layers), 41 for 2B (42 layers)")
    parser.add_argument("--no-lock-edges", action="store_true")
    parser.add_argument("--ctx-size", type=int, default=1024)
    parser.add_argument("--chunks", type=int, default=220)
    args = parser.parse_args()

    if args.build_calib:
        build_calibration_file(
            train_path=Path(args.train_file),
            val_path=Path(args.val_file),
            out_path=Path(args.calib_file),
        )
    if args.run_imatrix:
        run_imatrix(
            bf16_gguf=Path(args.bf16_gguf),
            calib_path=Path(args.calib_file),
            imatrix_out=Path(args.imatrix),
            ctx_size=args.ctx_size,
            chunks=args.chunks,
        )
    if args.quantize or args.dry_run:
        run_quantize(
            bf16_gguf=Path(args.bf16_gguf),
            out_gguf=Path(args.out_gguf),
            imatrix_path=Path(args.imatrix),
            state_file=Path(args.state_file),
            target_bpw=args.target_bpw,
            last_layer_idx=args.last_layer,
            lock_edges=not args.no_lock_edges,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
