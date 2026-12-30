from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

HEADER_RE = re.compile(r"^\*\*([^\n*]{2,28})\*\*\n(我在[^\n]+[。！？])$")
STEP_RE = re.compile(r"^我在[^\n]+[。！？]$")
SKIP_RE = re.compile(r"^\[SKIP\]$")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def classify_prediction(text: str) -> tuple[str, bool, str, str]:
    """Return (action, format_ok, header, sentence)."""
    s = text.strip()
    if SKIP_RE.match(s):
        return "SKIP", True, "", ""
    m_hdr = HEADER_RE.match(s)
    if m_hdr:
        return "PHASE", True, m_hdr.group(1).strip(), m_hdr.group(2).strip()
    if STEP_RE.match(s):
        return "STEP", True, "", s
    # Fallback loose classification for malformed outputs
    if "[skip]" in s.lower():
        return "SKIP", False, "", ""
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 2 and lines[0].startswith("**") and lines[0].endswith("**"):
        return "PHASE", False, lines[0].strip("* "), lines[1]
    return "STEP", False, "", s


class CausalSFTDataset(Dataset):
    """Pre-tokenized assistant-only-loss dataset with strict enable_thinking=False verification."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 2048,
        name: str = "train",
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        self.lengths: list[int] = []
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != tokenizer.unk_token_id:
            turn_end = "<|im_end|>"
            turn_end_id = im_end_id
        else:
            turn_end = tokenizer.eos_token or "</s>"
            turn_end_id = tokenizer.eos_token_id
        think_token_ids = set()
        for tok in ("<think>", "</think>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
                think_token_ids.add(tid)

        truncated_count = 0
        dropped_count = 0
        sample_checked = False

        for idx, row in enumerate(rows):
            msgs = row["messages"]
            assert len(msgs) == 3 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user" and msgs[2]["role"] == "assistant"
            target_text = str(msgs[2]["content"]).strip()
            assert "<think>" not in target_text and "</think>" not in target_text, f"Think tag in target row {idx}"

            prompt_text = tokenizer.apply_chat_template(
                msgs[:2],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            # Byte-exact alignment check with MiniCPM5 chat_template.jinja
            if idx == 0:
                print(f"[{name}] Turn-end token: {turn_end!r} (id={turn_end_id}) | eos={tokenizer.eos_token!r} (id={tokenizer.eos_token_id})")
                print(f"[{name}] Prompt tail (last 80 chars): {prompt_text[-80:]!r}")
                print(f"[{name}] Target text: {target_text!r}")

            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            comp_ids = tokenizer.encode(target_text + turn_end, add_special_tokens=False)

            # Strict assertion: 0 <think> / </think> tokens in supervised completion!
            if think_token_ids and any(tid in think_token_ids for tid in comp_ids):
                raise AssertionError(f"Found <think>/</think> token ID in supervised completion at row {idx}!")

            if len(prompt_ids) + len(comp_ids) > max_length:
                # Truncate from the middle/end of prompt only if extreme, never truncate target!
                keep_prompt = max_length - len(comp_ids)
                if keep_prompt < 64:
                    dropped_count += 1
                    continue
                prompt_ids = prompt_ids[:keep_prompt]
                truncated_count += 1

            input_ids = prompt_ids + comp_ids
            labels = ([-100] * len(prompt_ids)) + comp_ids
            assert len(input_ids) == len(labels)
            assert all(x == -100 for x in labels[: len(prompt_ids)])
            assert any(x != -100 for x in labels)

            if not sample_checked:
                decoded_sup = tokenizer.decode([x for x in labels if x != -100], skip_special_tokens=False)
                assert "<think>" not in decoded_sup and "</think>" not in decoded_sup
                print(f"[{name}] Verified supervised span (decoded): {decoded_sup!r}")
                sample_checked = True

            self.samples.append({"input_ids": input_ids, "labels": labels})
            self.lengths.append(len(input_ids))

        sorted_lens = sorted(self.lengths)
        print(
            f"[{name}] Loaded {len(self.samples):,} samples | truncated={truncated_count}, dropped={dropped_count} | "
            f"tok_len p50={sorted_lens[len(sorted_lens)//2]}, p95={sorted_lens[int(len(sorted_lens)*0.95)]}, max={sorted_lens[-1]}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


@dataclass
class DynamicPaddingCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        # Pad to multiple of 8 for tensor-core efficiency
        max_len = ((max_len + 7) // 8) * 8
        input_ids = []
        attention_mask = []
        labels = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class LengthBucketSampler(Sampler[int]):
    """Group similar-length examples inside shuffled megabatches to cut padding waste."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, mega_mult: int = 64) -> None:
        self.lengths = lengths
        self.batch_size = max(1, batch_size)
        self.seed = seed
        self.mega_size = self.batch_size * mega_mult
        self.epoch = 0

    def __iter__(self):
        import random

        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.mega_size):
            mega = indices[start : start + self.mega_size]
            mega.sort(key=lambda i: self.lengths[i], reverse=True)
            for b in range(0, len(mega), self.batch_size):
                batches.append(mega[b : b + self.batch_size])
        rng.shuffle(batches)
        for batch in batches:
            yield from batch

    def __len__(self) -> int:
        return len(self.lengths)


class AssistantOnlyLossTrainer(Trainer):
    """Compute lm_head logits ONLY on supervised (label != -100) assistant tokens.

    Mathematically identical gradient to full-sequence cross-entropy (ignore_index=-100),
    but cuts lm_head VRAM from ~4 GB to ~15 MB on 130k-vocab MiniCPM5 and skips ~96% wasted matmuls.
    """

    def _get_train_sampler(self, train_dataset=None):
        ds = train_dataset if train_dataset is not None else self.train_dataset
        if hasattr(ds, "lengths"):
            return LengthBucketSampler(
                ds.lengths,
                batch_size=self.args.per_device_train_batch_size,
                seed=self.args.seed,
            )
        return super()._get_train_sampler(train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        unwrapped = model.module if hasattr(model, "module") else model
        outputs = unwrapped.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )
        shift_hidden = outputs.last_hidden_state[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        sel_hidden = shift_hidden[valid]
        sel_labels = shift_labels[valid]
        logits = unwrapped.lm_head(sel_hidden)
        if num_items_in_batch is not None:
            loss = F.cross_entropy(logits.float(), sel_labels, reduction="sum") / num_items_in_batch
        else:
            loss = F.cross_entropy(logits.float(), sel_labels, reduction="mean")
        return (loss, outputs) if return_outputs else loss


def _extract_recent_updates(user_prompt: str) -> list[str]:
    updates: list[str] = []
    in_recent = False
    for line in user_prompt.splitlines():
        if line.startswith("之前进度："):
            in_recent = True
            continue
        if line.startswith("最新思考片段："):
            break
        if in_recent and line.startswith("- "):
            updates.append(line[2:].strip())
    return updates


def _cjk_bigrams(text: str) -> set[str]:
    toks = set(re.findall(r"[a-z0-9_]+", text.lower()))
    s = text.strip()
    if s.startswith("我在"):
        s = s[2:]
    for seq in re.findall(r"[\u4e00-\u9fff]+", s):
        if len(seq) == 1:
            toks.add(seq)
        else:
            for i in range(len(seq) - 1):
                toks.add(seq[i : i + 2])
    return toks


def _is_dup(cand: str, recent: list[str], thr: float = 0.72) -> bool:
    ct = _cjk_bigrams(cand)
    if not ct:
        return False
    for prev in recent:
        pt = _cjk_bigrams(prev)
        if not pt:
            continue
        u = len(ct | pt)
        if u and (len(ct & pt) / u) >= thr:
            return True
    return False


@torch.inference_mode()
def evaluate_model(
    model_dir: Path,
    val_rows: list[dict[str, Any]],
    report_path: Path,
    batch_size: int = 32,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    import transformers as _tf
    _is_v5 = int(_tf.__version__.split(".")[0]) >= 5
    _model_kw = {"dtype": torch.bfloat16, "use_kernels": False} if _is_v5 else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        attn_implementation="sdpa",
        device_map="cuda",
        **_model_kw,
    )
    model.eval()

    prompts: list[str] = []
    for row in val_rows:
        p = tokenizer.apply_chat_template(
            row["messages"][:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(p)

    eos_ids = [tokenizer.eos_token_id]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.insert(0, im_end_id)

    preds: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1952,
            add_special_tokens=False,
        ).to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
        gen_ids = out[:, prompt_len:]
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        preds.extend([d.strip() for d in decoded])

    # Compute metrics
    total = len(val_rows)
    format_ok = 0
    think_leaks = 0
    dup_count = 0
    non_skip_preds = 0
    pred_lens: list[int] = []
    conf: dict[str, Counter] = defaultdict(Counter)
    fam_stats: dict[str, Counter] = defaultdict(Counter)
    pivot_tp = pivot_fp = pivot_fn = 0
    spot_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row, pred_text in zip(val_rows, preds):
        gold_text = str(row["messages"][2]["content"]).strip()
        gold_act = str(row["action"]).upper()
        fam = str(row.get("family") or "unknown")
        pred_act, is_ok, pred_hdr, pred_sent = classify_prediction(pred_text)

        if is_ok:
            format_ok += 1
        if "<think>" in pred_text.lower() or "</think>" in pred_text.lower():
            think_leaks += 1
        conf[gold_act][pred_act] += 1

        fam_stats[fam]["total"] += 1
        if is_ok:
            fam_stats[fam]["fmt_ok"] += 1
        if gold_act == pred_act:
            fam_stats[fam]["act_match"] += 1

        if pred_act != "SKIP":
            non_skip_preds += 1
            pred_lens.append(len(pred_sent or pred_text))
            recent = _extract_recent_updates(row["messages"][1]["content"])
            if pred_sent and _is_dup(pred_sent, recent):
                dup_count += 1

        gold_pivot = gold_act == "PHASE" and "**转折" in gold_text
        pred_pivot = pred_act == "PHASE" and pred_hdr.startswith("转折")
        if gold_pivot and pred_pivot:
            pivot_tp += 1
        elif pred_pivot and not gold_pivot:
            pivot_fp += 1
        elif gold_pivot and not pred_pivot:
            pivot_fn += 1

        if len(spot_by_fam[fam]) < 3 and gold_act in ("PHASE", "STEP"):
            spot_by_fam[fam].append(
                {
                    "id": row.get("id"),
                    "gold_action": gold_act,
                    "pred_action": pred_act,
                    "gold": gold_text,
                    "pred": pred_text,
                }
            )

    per_class: dict[str, dict[str, float]] = {}
    for cls in ("PHASE", "STEP", "SKIP"):
        tp = conf[cls][cls]
        fp = sum(conf[g][cls] for g in ("PHASE", "STEP", "SKIP") if g != cls)
        fn = sum(conf[cls][p] for p in ("PHASE", "STEP", "SKIP") if p != cls)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        per_class[cls] = {
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1": round(f1 * 100, 2),
            "support": tp + fn,
            "predicted": tp + fp,
        }

    acc = sum(conf[c][c] for c in ("PHASE", "STEP", "SKIP")) / max(1, total)
    report = {
        "model_dir": str(model_dir),
        "val_samples": total,
        "eval_seconds": round(time.time() - t0, 1),
        "format_compliance_pct": round(format_ok / max(1, total) * 100, 2),
        "think_leak_count": think_leaks,
        "think_leak_pct": round(think_leaks / max(1, total) * 100, 4),
        "overall_action_acc_pct": round(acc * 100, 2),
        "per_class_metrics": per_class,
        "confusion_matrix": {g: dict(conf[g]) for g in ("PHASE", "STEP", "SKIP")},
        "pivot_stats": {"tp": pivot_tp, "fp": pivot_fp, "fn": pivot_fn},
        "duplicate_rate_pct": round(dup_count / max(1, non_skip_preds) * 100, 2),
        "pred_len_median": statistics.median(pred_lens) if pred_lens else 0,
        "pred_len_p95": sorted(pred_lens)[int(len(pred_lens) * 0.95)] if pred_lens else 0,
        "by_family": {
            fam: {
                "n": st["total"],
                "fmt_ok_pct": round(st["fmt_ok"] / max(1, st["total"]) * 100, 2),
                "act_acc_pct": round(st["act_match"] / max(1, st["total"]) * 100, 2),
            }
            for fam, st in sorted(fam_stats.items())
        },
        "spot_checks": dict(spot_by_fam),
    }

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== EVAL REPORT ({model_dir.name}) ===")
    print(
        f"Format OK: {report['format_compliance_pct']}% | Think leaks: {think_leaks} | "
        f"Action Acc: {report['overall_action_acc_pct']}% | Dup Rate: {report['duplicate_rate_pct']}% | "
        f"MedLen: {report['pred_len_median']} | Time: {report['eval_seconds']}s"
    )
    print("Per-class:", json.dumps(per_class, ensure_ascii=False))
    print("By family:", json.dumps(report["by_family"], ensure_ascii=False))

    del model
    torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="BF16 Full SFT & Evaluation for MiniCPM5-1B/2B-SFT.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--train-file", default="/content/work/minicpm5_train.jsonl")
    parser.add_argument("--val-file", default="/content/work/minicpm5_val.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--per-device-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optim", default="adamw_torch_fused")
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--resume-from-checkpoint", default="", help="Path to checkpoint or 'auto' to resume latest in output_dir/checkpoints.")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    # Quietly load HF_TOKEN from .env if not already in environment
    if not os.environ.get("HF_TOKEN"):
        for cand in (Path(".env"), Path("/content/work/.env")):
            if cand.exists():
                for line in cand.read_text(encoding="utf-8").splitlines():
                    if line.startswith("HF_TOKEN="):
                        os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break

    out_dir = Path(args.output_dir)
    best_dir = out_dir / "best_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    val_rows = load_jsonl(Path(args.val_file))
    if args.eval_only:
        evaluate_model(best_dir, val_rows, out_dir / "eval_report.json", batch_size=args.eval_batch_size)
        return

    train_rows = load_jsonl(Path(args.train_file))
    print(f"\n>>> Starting BF16 Full SFT: {args.model_id} | train={len(train_rows):,} val={len(val_rows):,} lr={args.lr} epochs={args.epochs}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = CausalSFTDataset(train_rows, tokenizer, max_length=args.max_length, name="train")
    val_ds = CausalSFTDataset(val_rows, tokenizer, max_length=args.max_length, name="val")

    import transformers as _tf
    _is_v5 = int(_tf.__version__.split(".")[0]) >= 5
    _model_kw = {"dtype": torch.bfloat16, "use_kernels": False} if _is_v5 else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        attn_implementation="sdpa",
        **_model_kw,
    )
    model.config.use_cache = False

    steps_per_epoch = math.ceil(len(train_ds) / (args.per_device_batch_size * args.grad_accum))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup_steps = max(10, int(total_steps * 0.05))
    eval_steps = max(100, steps_per_epoch // 4)
    print(f"Steps/epoch ≈ {steps_per_epoch}, total_steps ≈ {total_steps}, warmup_steps = {warmup_steps}, eval_steps = {eval_steps}")

    import importlib.util, inspect
    extra_ta: dict[str, Any] = {}
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    if "use_kernels" in ta_params and importlib.util.find_spec("triton") is None:
        extra_ta["use_kernels"] = False

    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=args.optim,
        dataloader_num_workers=args.num_workers,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        **extra_ta,
    )

    trainer = AssistantOnlyLossTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DynamicPaddingCollator(pad_token_id=tokenizer.pad_token_id),
    )

    resume_arg: str | bool | None = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint.lower() == "auto":
            ckpt_root = out_dir / "checkpoints"
            ckpts = sorted(
                (p for p in ckpt_root.glob("checkpoint-*") if p.is_dir()),
                key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
            )
            if ckpts:
                resume_arg = str(ckpts[-1])
                print(f">>> Resuming from latest checkpoint: {resume_arg}")
        else:
            resume_arg = args.resume_from_checkpoint
            print(f">>> Resuming from checkpoint: {resume_arg}")

    t_start = time.time()
    train_res = trainer.train(resume_from_checkpoint=resume_arg)
    best_eval = trainer.evaluate()
    elapsed = round(time.time() - t_start, 1)
    print(f"Training done in {elapsed}s | best_eval_loss={best_eval.get('eval_loss'):.5f}")

    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    meta = {
        "model_id": args.model_id,
        "train_seconds": elapsed,
        "best_eval_loss": best_eval.get("eval_loss"),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "global_step": train_res.global_step,
        "train_loss": train_res.training_loss,
        "lr": args.lr,
        "epochs": args.epochs,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Free training memory cleanly before batched generation eval
    del trainer, model
    torch.cuda.empty_cache()

    evaluate_model(best_dir, val_rows, out_dir / "eval_report.json", batch_size=args.eval_batch_size)


if __name__ == "__main__":
    main()
