from __future__ import annotations

import json
import os
import random
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

DS_SERVER = "https://datasets-server.huggingface.co"


@dataclass
class PromptSample:
    sample_id: str
    source: str
    category: str
    language: str
    prompt: str
    agent_style: str = "raw"  # "raw" | "opencode_agent" | "claude_code_agent"
    system_prompt: str | None = None
    tools: list[dict[str, Any]] | None = None
    pre_tool_file: str | None = None
    pre_tool_content: str | None = None
    meta: dict[str, Any] | None = None


def _extract_buggy_snippet_from_patch(patch: str) -> tuple[str | None, str | None]:
    """Reconstruct the pre-fix file path and buggy code lines from a unified diff (excluding '+' fix lines)."""
    if not patch:
        return None, None
    file_path: str | None = None
    lines_out: list[str] = []
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("--- a/"):
            if file_path is None:
                file_path = line[6:].strip()
            elif lines_out:
                break
        elif line.startswith("+++ "):
            continue
        elif line.startswith("@@ "):
            in_hunk = True
            if lines_out:
                lines_out.append("")
        elif in_hunk:
            if line.startswith("+"):
                continue  # Never leak the fix!
            if line.startswith("-") or line.startswith(" "):
                lines_out.append(line[1:])
    if not file_path or not lines_out:
        return None, None
    return file_path, "\n".join(lines_out[:120])


OPENCODE_AGENT_SYSTEM = (
    "You are OpenCode, an interactive CLI coding agent. "
    "Use the available tools (`read`, `grep`, `glob`, `edit`, `bash`) to inspect the repository, "
    "reproduce issues, and plan minimal, verified fixes. Think carefully before calling tools."
)

OPENCODE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the local workspace with optional line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents using regex.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

CLAUDE_CODE_AGENT_SYSTEM = (
    "You are Claude Code, Anthropic's official CLI for Claude. "
    "Follow repository instructions carefully, inspect files with Read/Grep/Glob before editing, "
    "and verify fixes with Bash tests.\n"
    "<system-reminder>\n"
    "Always inspect existing code and tests before proposing changes. Keep edits minimal and idiomatic.\n"
    "</system-reminder>"
)

CLAUDE_CODE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Reads a file from the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Grep",
            "description": "Ripgrep-based search across the codebase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Executes a bash command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def get_hf_token() -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip().strip("\"'")
                if val:
                    return val
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.exists():
        t = tok_path.read_text(encoding="utf-8").strip()
        return t or None
    return None


def _hf_headers() -> dict[str, str]:
    tok = get_hf_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _fetch_hf_rows(
    client: httpx.Client,
    *,
    dataset: str,
    config: str,
    split: str,
    limit: int,
    offset: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cur = offset
    headers = _hf_headers()
    while len(rows) < limit:
        batch = min(100, limit - len(rows))
        resp = client.get(
            f"{DS_SERVER}/rows",
            params={
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": cur,
                "length": batch,
            },
            headers=headers,
        )
        if resp.status_code in (401, 403, 404):
            return []
        resp.raise_for_status()
        items = resp.json().get("rows") or []
        if not items:
            break
        rows.extend(it["row"] for it in items)
        cur += len(items)
        if len(items) < batch:
            break
    return rows


def _format_mcq(question: str, options: list[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options) if i < len(letters))
    return f"{question}\n\nOptions:\n{opts}\n\nReason step by step and give the final answer."


def load_source_samples(
    source: str,
    limit: int,
    *,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> list[PromptSample]:
    """Load up to `limit` prompts from a named AA Index / HLE / daily-work benchmark."""
    if limit <= 0:
        return []

    cache_file = (cache_dir / f"{source}_{limit}_{seed}.json") if cache_dir else None
    if cache_file and cache_file.exists():
        raw_list = json.loads(cache_file.read_text(encoding="utf-8"))
        return [PromptSample(**item) for item in raw_list]

    rng = random.Random(seed)
    samples: list[PromptSample] = []

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        if source == "math500":
            rows = _fetch_hf_rows(client, dataset="HuggingFaceH4/MATH-500", config="default", split="test", limit=min(500, max(limit * 2, limit)))
            rng.shuffle(rows)
            for i, r in enumerate(rows[:limit]):
                samples.append(
                    PromptSample(
                        sample_id=f"math500_{r.get('unique_id', i)}",
                        source="math500",
                        category="aa_math",
                        language="en",
                        prompt=str(r["problem"]),
                        meta={"subject": r.get("subject"), "level": r.get("level")},
                    )
                )

        elif source == "aime":
            rows25 = _fetch_hf_rows(client, dataset="MathArena/aime_2025", config="default", split="train", limit=30)
            rows24 = _fetch_hf_rows(client, dataset="Maxwell-Jia/AIME_2024", config="default", split="train", limit=30)
            combined = [("2025", r.get("problem_idx", i), r["problem"]) for i, r in enumerate(rows25)]
            combined += [("2024", r.get("ID", i), r["Problem"]) for i, r in enumerate(rows24)]
            rng.shuffle(combined)
            for yr, pid, prob in combined[:limit]:
                samples.append(
                    PromptSample(
                        sample_id=f"aime_{yr}_{pid}",
                        source="aime",
                        category="aa_math",
                        language="en",
                        prompt=str(prob),
                    )
                )

        elif source == "mmlu_pro":
            rows = _fetch_hf_rows(client, dataset="TIGER-Lab/MMLU-Pro", config="default", split="test", limit=min(400, max(limit * 2, limit)))
            rng.shuffle(rows)
            for i, r in enumerate(rows[:limit]):
                samples.append(
                    PromptSample(
                        sample_id=f"mmlu_pro_{r.get('question_id', i)}",
                        source="mmlu_pro",
                        category="aa_knowledge",
                        language="en",
                        prompt=_format_mcq(str(r["question"]), list(r.get("options") or [])),
                        meta={"category": r.get("category")},
                    )
                )

        elif source == "ifbench":
            rows = _fetch_hf_rows(client, dataset="allenai/IFBench_test", config="default", split="train", limit=min(300, max(limit * 2, limit)))
            rng.shuffle(rows)
            for i, r in enumerate(rows[:limit]):
                samples.append(
                    PromptSample(
                        sample_id=f"ifbench_{r.get('key', i)}",
                        source="ifbench",
                        category="aa_instruction",
                        language="en",
                        prompt=str(r["prompt"]),
                    )
                )

        elif source == "gdpval":
            rows = _fetch_hf_rows(client, dataset="openai/gdpval", config="default", split="train", limit=min(220, max(limit * 2, limit)))
            rng.shuffle(rows)
            for i, r in enumerate(rows[:limit]):
                p = str(r.get("prompt") or "").strip()
                if not p:
                    continue
                samples.append(
                    PromptSample(
                        sample_id=f"gdpval_{r.get('task_id', i)}",
                        source="gdpval",
                        category="aa_work",
                        language="en",
                        prompt=p[:8000],
                        meta={"sector": r.get("sector"), "occupation": r.get("occupation")},
                    )
                )

        elif source == "scicode":
            rows = _fetch_hf_rows(client, dataset="SciCode1/SciCode", config="default", split="test", limit=min(80, max(limit * 2, limit)))
            rng.shuffle(rows)
            for i, r in enumerate(rows[:limit]):
                desc = str(r.get("problem_description_main") or "")
                bg = str(r.get("problem_background_main") or "")
                io_spec = str(r.get("problem_io") or "")
                prompt = f"Scientific coding task: {r.get('problem_name', '')}\n\nBackground:\n{bg[:2500]}\n\nDescription:\n{desc[:3500]}\n\nI/O:\n{io_spec[:1500]}"
                samples.append(
                    PromptSample(
                        sample_id=f"scicode_{r.get('problem_id', i)}",
                        source="scicode",
                        category="aa_coding",
                        language="en",
                        prompt=prompt.strip(),
                    )
                )

        elif source == "livecodebench":
            # Stream direct JSONL from latest LiveCodeBench split (test6.jsonl / test5.jsonl).
            loaded: list[dict[str, Any]] = []
            for fname in ("test6.jsonl", "test5.jsonl"):
                url = f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/{fname}"
                with client.stream("GET", url, headers=_hf_headers()) as resp:
                    if resp.status_code != 200:
                        continue
                    for line in resp.iter_lines():
                        if not line.strip():
                            continue
                        try:
                            loaded.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
                        if len(loaded) >= max(limit * 2, 120):
                            break
                if len(loaded) >= max(limit * 2, 120):
                    break
            rng.shuffle(loaded)
            for i, r in enumerate(loaded[:limit]):
                title = r.get("question_title") or f"problem_{i}"
                content = str(r.get("question_content") or "")
                starter = str(r.get("starter_code") or "")
                prompt = f"Solve the following programming problem in Python:\n\nTitle: {title}\n\n{content[:5000]}"
                if starter.strip():
                    prompt += f"\n\nStarter code:\n```python\n{starter[:1500]}\n```"
                samples.append(
                    PromptSample(
                        sample_id=f"lcb_{r.get('question_id', i)}",
                        source="livecodebench",
                        category="aa_coding",
                        language="en",
                        prompt=prompt,
                        meta={"difficulty": r.get("difficulty"), "platform": r.get("platform")},
                    )
                )

        elif source in ("swebench_raw", "swebench_opencode", "swebench_claudecode"):
            rows = _fetch_hf_rows(client, dataset="princeton-nlp/SWE-bench_Lite", config="default", split="test", limit=min(300, max(limit * 2, limit)))
            rng.shuffle(rows)
            for i, r in enumerate(rows[:limit]):
                repo = str(r.get("repo") or "")
                iid = str(r.get("instance_id") or i)
                prob = str(r.get("problem_statement") or "")[:4500]
                bug_file, bug_code = _extract_buggy_snippet_from_patch(str(r.get("patch") or ""))
                if source == "swebench_opencode":
                    samples.append(
                        PromptSample(
                            sample_id=f"swe_oc_{iid}",
                            source=source,
                            category="agent_opencode",
                            language="en",
                            agent_style="opencode_agent",
                            system_prompt=OPENCODE_AGENT_SYSTEM,
                            tools=OPENCODE_TOOLS,
                            pre_tool_file=bug_file,
                            pre_tool_content=bug_code,
                            prompt=f"Repository: `{repo}`\n\nFix the following issue. Inspect the relevant code, identify the exact root cause, and plan or execute the next tool step.\n\n{prob}",
                            meta={"repo": repo, "bug_file": bug_file},
                        )
                    )
                elif source == "swebench_claudecode":
                    samples.append(
                        PromptSample(
                            sample_id=f"swe_cc_{iid}",
                            source=source,
                            category="agent_claudecode",
                            language="en",
                            agent_style="claude_code_agent",
                            system_prompt=CLAUDE_CODE_AGENT_SYSTEM,
                            tools=CLAUDE_CODE_TOOLS,
                            pre_tool_file=bug_file,
                            pre_tool_content=bug_code,
                            prompt=f"Repository: `{repo}`\n\nInvestigate and fix this issue. Identify the exact root cause and decide your next step:\n\n{prob}",
                            meta={"repo": repo, "bug_file": bug_file},
                        )
                    )
                else:
                    code_ctx = (
                        f"\n\nRelevant source excerpt from `{bug_file}`:\n```python\n{bug_code}\n```"
                        if bug_file and bug_code
                        else ""
                    )
                    samples.append(
                        PromptSample(
                            sample_id=f"swe_raw_{iid}",
                            source=source,
                            category="swe_debug",
                            language="en",
                            prompt=f"Repository: `{repo}`\n\nAnalyze the root cause and propose a concrete fix for this GitHub issue:\n\n{prob}{code_ctx}",
                            meta={"repo": repo, "bug_file": bug_file},
                        )
                    )

        elif source in ("wildchat_en", "wildchat_zh"):
            target_lang = "Chinese" if source == "wildchat_zh" else "English"
            rows = _fetch_hf_rows(client, dataset="allenai/WildChat-1M", config="default", split="train", limit=500, offset=rng.randint(0, 5000))
            rng.shuffle(rows)
            for i, r in enumerate(rows):
                if r.get("language") != target_lang:
                    continue
                conv = r.get("conversation") or []
                if not conv or not isinstance(conv[0], dict):
                    continue
                user_msg = str(conv[0].get("content") or "").strip()
                if len(user_msg) < 25 or len(user_msg) > 3500:
                    continue
                samples.append(
                    PromptSample(
                        sample_id=f"{source}_{str(r.get('conversation_hash', i))[:12]}",
                        source=source,
                        category="daily_chat",
                        language="zh" if target_lang == "Chinese" else "en",
                        prompt=user_msg,
                    )
                )
                if len(samples) >= limit:
                    break

        elif source == "aa_lcr":
            rows = _fetch_hf_rows(client, dataset="ArtificialAnalysis/AA-LCR", config="default", split="test", limit=100)
            zip_dir = (cache_dir or Path("data/prompts_cache"))
            zip_dir.mkdir(parents=True, exist_ok=True)
            zip_path = zip_dir / "AA-LCR_extracted-text.zip"
            if not zip_path.exists():
                url = "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/resolve/main/extracted_text/AA-LCR_extracted-text.zip"
                with client.stream("GET", url, headers=_hf_headers(), timeout=120.0) as resp:
                    resp.raise_for_status()
                    with zip_path.open("wb") as fh:
                        for chunk in resp.iter_bytes():
                            fh.write(chunk)

            rng.shuffle(rows)
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
                by_basename = {Path(n).name: n for n in names if not n.endswith("/")}
                for i, r in enumerate(rows):
                    if len(samples) >= limit:
                        break
                    fnames = [x.strip() for x in str(r.get("data_source_filenames") or "").split(";") if x.strip()]
                    doc_parts: list[str] = []
                    total_chars = 0
                    max_doc_chars = 28000
                    for fn in fnames:
                        member = by_basename.get(fn)
                        if not member:
                            continue
                        try:
                            txt = zf.read(member).decode("utf-8", errors="ignore").strip()
                        except Exception:
                            continue
                        if not txt:
                            continue
                        remaining = max_doc_chars - total_chars
                        if remaining <= 500:
                            break
                        snippet = txt[:remaining]
                        doc_parts.append(f"=== Document: {fn} ===\n{snippet}")
                        total_chars += len(snippet)
                    if not doc_parts:
                        continue
                    q = str(r.get("question") or "").strip()
                    prompt = (
                        "Read the following documents carefully and answer the question based strictly on them.\n\n"
                        + "\n\n".join(doc_parts)
                        + f"\n\nQuestion:\n{q}"
                    )
                    samples.append(
                        PromptSample(
                            sample_id=f"aa_lcr_{r.get('document_set_id', i)}_{r.get('question_id', i)}",
                            source="aa_lcr",
                            category="aa_long_context",
                            language="en",
                            prompt=prompt,
                            meta={
                                "document_category": r.get("document_category"),
                                "doc_chars": total_chars,
                            },
                        )
                    )

        elif source == "hle":
            # Requires HF_TOKEN + gated agreement on https://huggingface.co/datasets/cais/hle
            rows = _fetch_hf_rows(client, dataset="cais/hle", config="default", split="test", limit=min(400, max(limit * 3, limit)))
            text_only = [r for r in rows if not r.get("image") and str(r.get("question") or "").strip()]
            rng.shuffle(text_only)
            for i, r in enumerate(text_only[:limit]):
                samples.append(
                    PromptSample(
                        sample_id=f"hle_{r.get('id', i)}",
                        source="hle",
                        category="frontier_hle",
                        language="en",
                        prompt=str(r["question"])[:6000],
                        meta={"category": r.get("category"), "raw_subject": r.get("raw_subject")},
                    )
                )

        elif source == "gpqa_diamond":
            rows = _fetch_hf_rows(client, dataset="Idavidrein/gpqa", config="gpqa_diamond", split="train", limit=min(198, max(limit * 2, limit)))
            if not rows:
                rows = _fetch_hf_rows(client, dataset="Wanfq/gpqa", config="gpqa_diamond", split="train", limit=min(198, max(limit * 2, limit)))
            rng.shuffle(rows)
            for i, r in enumerate(rows[:limit]):
                opts = [
                    str(r.get("Correct Answer") or ""),
                    str(r.get("Incorrect Answer 1") or ""),
                    str(r.get("Incorrect Answer 2") or ""),
                    str(r.get("Incorrect Answer 3") or ""),
                ]
                rng.shuffle(opts)
                samples.append(
                    PromptSample(
                        sample_id=f"gpqa_{r.get('Record ID', i)}",
                        source="gpqa_diamond",
                        category="aa_science",
                        language="en",
                        prompt=_format_mcq(str(r.get("Question") or ""), opts),
                        meta={"domain": r.get("High-level domain"), "subdomain": r.get("Subdomain")},
                    )
                )

    if cache_file and samples:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps([asdict(s) for s in samples], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return samples
