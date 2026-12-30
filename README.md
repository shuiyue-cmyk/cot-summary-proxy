# CoT Summary Proxy

A local **streaming Chain-of-Thought (CoT) progress-summary proxy** and TUI dashboard for **OpenCode**, **Claude Code**, and any OpenAI/Anthropic-compatible client.

Instead of staring at walls of verbose raw English/Chinese reasoning tokens from open-weight reasoning models (DeepSeek, Qwen, GLM, MiMo, etc.), this proxy intercepts the reasoning stream **incrementally in real time** and replaces it with clean, Claude-style Chinese progress updates powered by a fine-tuned local 1B model ([`999Cirno999/MiniCPM5-1B-CoT-Summary`](https://huggingface.co/999Cirno999/MiniCPM5-1B-CoT-Summary)) at **~87 ms latency** — while **losslessly restoring the original raw CoT** on multi-turn tool-call replays via SQLite-backed **Shadow CoT Replay**.

---

## Highlights / 核心特性

- **True Streaming Summarization (~87 ms local latency)**: Segments incoming reasoning streams online on semantic boundaries (paragraph breaks, pivots like `Wait`/`Actually`, code-fence-safe splits) and emits concise updates without waiting for the entire thinking block to finish.
- **Three-Action Causal Protocol (`zh_hybrid`)**:
  - `PHASE` (~17%): `**4~12字阶段短标题**\n我在...。` (major pivots automatically use `**转折：...**`)
  - `STEP` (~52%): `我在...。` (concrete progress update retaining filenames, symbols, formulas)
  - `SKIP` (~31%): `[SKIP]` (filters out filler, hesitation, and redundant arithmetic checks)
  - A single fine-tuned model projects seamlessly into **3 Chinese display modes** (`zh_hybrid`, `zh_wozai`, `zh_outline`) with zero KV-cache invalidation.
- **Lossless Shadow CoT Replay (SQLite WAL)**: Persists `(canonical_hash(summary), signature) -> raw_thinking` locally so whenever a client replays history (including Anthropic `thinking` + `signature` blocks or OpenAI `reasoning_content` / `reasoning_details`), the upstream model always receives its **original untouched CoT**.
- **Zero Protocol Translation**: Native pass-through SSE framing for both `/openai/v1/chat/completions` and `/anthropic/v1/messages` (preserving `signature_delta` ordering before `content_block_stop`).
- **Interactive Textual TUI**: One-click start/stop for both the proxy (`:18765`) and local `llama-server` (`:8081`), hot-switching display styles & models, multi-profile API key management, OpenCode provider sync (with full `reasoningEffort` variants), and live trace diff inspection.

---

## Dedicated Local Model / 配套微调小模型

- **Hugging Face**: [`999Cirno999/MiniCPM5-1B-CoT-Summary`](https://huggingface.co/999Cirno999/MiniCPM5-1B-CoT-Summary) (Apache-2.0, fine-tuned from `openbmb/MiniCPM5-1B-SFT` via native BF16 Full SFT on 32.3k multi-family causal CoT windows across 5 open-weight reasoning model families)
- **Quantized Release**: `MiniCPM5-1B-cot-summary-UDQ8.gguf` (**1.45 GiB** — BF16 moat on `token_embd`, `output`, `blk.0`, `blk.23` + CoT `imatrix`-guided `{Q8_0, Q6_K}` allocation across middle layers)

### Held-Out Validation & Live Benchmark (RTX 4080 Laptop 12GB)

| Metric | Result |
| :--- | :--- |
| Format Compliance (1,443 unseen trajectories) | **100.0%** |
| `<think>` Leakage (`enable_thinking=False`) | **0 (0.00%)** |
| Near-Duplicate Rate vs Recent Updates | **0.0%** |
| `PHASE` Precision / Median Summary Length | **85.03%** / **30 chars** |
| Live `llama-server` Latency (`UDQ8`, `-c 8192 -np 4`) | **p50 = 86.7 ms** (p95 = 105.3 ms, prefill 10.9 ms) |
| KV Prefix Cache Hit Rate | **100% (50/50)** |
| Decode Throughput / VRAM Overhead | **~275 tok/s** / **~1.8 GB VRAM** |

---

## Quick Start / 快速上手

### 1. Install dependencies
```bash
git clone https://github.com/shuiyue-cmyk/cot-summary-proxy.git
cd cot-summary-proxy
uv sync --extra dev
cp .env.example .env
```

### 2. Download the local 1B GGUF model & configure `.env`
Download `MiniCPM5-1B-cot-summary-UDQ8.gguf` from [`999Cirno999/MiniCPM5-1B-CoT-Summary`](https://huggingface.co/999Cirno999/MiniCPM5-1B-CoT-Summary) into `./models/` (or any local folder), and set your paths in `.env`:

```dotenv
LLAMA_SERVER_BIN=/path/to/llama-server
LOCAL_MODEL_1B_PATH=/path/to/MiniCPM5-1B-cot-summary-UDQ8.gguf
```

### 3. Launch the TUI Dashboard
```bash
uv run cot-proxy-tui
# On Windows you can also double-click launch_tui.cmd
```
Inside the TUI:
- Press **`s`** (or click **启动代理**) to start the local proxy on `http://127.0.0.1:18765`.
- Press **`l`** (or click **启动 1B 引擎**) to start `llama-server` on `http://127.0.0.1:8081`.
- Press **`t`** (or click **测试摘要器**) to verify live ~87 ms Chinese progress summaries.

*(Or run `llama-server` manually:)*
```bash
llama-server \
  -m models/MiniCPM5-1B-cot-summary-UDQ8.gguf \
  --host 127.0.0.1 --port 8081 \
  -ngl 99 -c 8192 -np 4 --jinja --cache-reuse 256 \
  --alias minicpm5-1b-cot-summary
```

### 4. Connect OpenCode / Claude Code

- **OpenCode**: Open Tab `2 模型与播报` in the TUI and click **同步模型与思考强度到 OpenCode**, or add a custom provider pointing `baseURL` to `http://127.0.0.1:18765/openai/v1`.
- **Claude Code**: Point `ANTHROPIC_BASE_URL` to `http://127.0.0.1:18765/anthropic`.

---

## Training & Quantization Pipeline (Code Included)

The repository includes the full reproducible training and quantization toolchain under `pipeline/` (training datasets are intentionally excluded):

- `pipeline/benchmarks.py` & `pipeline/collect_trajectories.py`: Multi-benchmark raw CoT collection across reasoning families.
- `pipeline/prepare_distill_batch.py`, `pipeline/distill_with_gpt.py`, `pipeline/validate_sft_data.py`: Causal windowing, coalescing augmentation, and deterministic SFT unrolling matching online proxy state transitions.
- `pipeline/colab_train_minicpm5.py`: Native BF16 Full SFT trainer with exact `<|im_end|>` supervision, strict zero-`<think>` assertions, `AssistantOnlyLossTrainer` (computes 130k-vocab `lm_head` only on supervised tokens with `0.00e+00` loss diff), `LengthBucketSampler`, and held-out greedy evaluation.
- `pipeline/build_calib_and_quantize.py`: Stratified CoT + technical calibration builder, `llama-imatrix` runner, and `{BF16, Q8_0, Q6_K}` dynamic `UDQ8` quantization wrapper.

---

## Development & Tests

```bash
uv run pytest -v
```

## License

Apache-2.0 (see [LICENSE](LICENSE)). The companion fine-tuned model derives from [`openbmb/MiniCPM5-1B-SFT`](https://huggingface.co/openbmb/MiniCPM5-1B-SFT) (Apache-2.0).
