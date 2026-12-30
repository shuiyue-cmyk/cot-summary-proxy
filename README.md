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
- **Rust terminal dashboard**: Start/stop controls for both the proxy (`:18765`) and local `llama-server` (`:8081`), hot-switching display styles & models, multi-profile API key management, OpenCode provider sync (with full `reasoningEffort` variants), and live trace diff inspection.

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

The native proxy and terminal dashboard run without Python. Both read the existing `.env`, `proxy_state.json`, SQLite cache and trace settings. Run one proxy at a time. The Python implementation remains available for comparison, and the training tools still use Python.

### 1. Build the native programs

Install a current stable Rust toolchain and a C compiler for bundled SQLite. On Windows, the MSVC toolchain uses Visual Studio Build Tools with Desktop development with C++.

```bash
git clone https://github.com/shuiyue-cmyk/cot-summary-proxy.git
cd cot-summary-proxy
cargo build --locked --release --manifest-path rust/Cargo.toml
```

On Windows, `build_native.cmd` builds both programs and copies them to the project root. The launch scripts run the build if a binary is missing. After editing Rust sources, close the dashboard, stop the proxy and run the build script again. For a new setup, copy `.env.example` to `.env`. Keep existing configuration files when upgrading.

### 2. Download the local 1B GGUF model & configure `.env`
Download `MiniCPM5-1B-cot-summary-UDQ8.gguf` from [`999Cirno999/MiniCPM5-1B-CoT-Summary`](https://huggingface.co/999Cirno999/MiniCPM5-1B-CoT-Summary) into `./models/` (or any local folder), and set your paths in `.env`:

```dotenv
LLAMA_SERVER_BIN=/path/to/llama-server
LOCAL_MODEL_1B_PATH=/path/to/MiniCPM5-1B-cot-summary-UDQ8.gguf
```

### 3. Launch the TUI Dashboard
```bash
# Windows: double-click launch_tui.cmd
# Linux/macOS: run from the repository root
./rust/target/release/cot-proxy-tui
# To run just the server
./rust/target/release/cot-proxy
```
Click the tabs or press **1–4** to open the overview, model settings, key profiles, or request traces. The overview shows connection instructions while the proxy is offline, then switches to live metrics and recent traces. On a narrow terminal the panels stack vertically.

- Press **`s`** (or click **启动代理**) to start the local proxy on `http://127.0.0.1:18765`.
- Press **`l`** to start `llama-server` on `http://127.0.0.1:8081`. The dashboard uses the saved 1B or 2B selection even before the proxy starts. For MiniCPM5-2B, set the local file path in LOCAL_MODEL_2B_PATH and select 本地 2B under 模型与播报. On Windows, start_summarizer_2b.cmd also starts that engine directly. Remote model selection and OpenCode synchronization are opt-in. Changing a preset does not restart a running engine.
- Press **`t`** (or click **测试摘要器**) to check the current summarizer and its response time.
- In **模型与播报**, selecting a preset fills the form. Click **保存并立即应用** to apply it or **恢复当前配置** to discard edits. The mode and style buttons on the overview apply immediately.
- In **请求轨迹**, click a row or press Enter to compare the summary and original text. Times are local. The overview chart shows first-summary latency from oldest to newest for up to 25 recent traces with timing data.
- Use Tab or Shift+Tab and Enter to select controls. Click a blue option to cycle its values. For text fields, Enter accepts the edit, Esc cancels it and Ctrl+U clears it. Scroll with the mouse wheel or Page Up/Down. Stopping services from the dashboard is Windows-only and asks for confirmation.
- Press **`r`** to refresh or **`q`** to close the dashboard. Closing it leaves the services running.

*(Or run `llama-server` manually:)*
```bash
llama-server \
  -m models/MiniCPM5-1B-cot-summary-UDQ8.gguf \
  --host 127.0.0.1 --port 8081 \
  -ngl 99 -c 8192 -np 4 --jinja --cache-reuse 256 \
  --alias minicpm5-1b-cot-summary
```

### 4. Connect OpenCode / Claude Code

- **OpenCode**: Open Tab `2 模型与播报` in the TUI and click **同步到 OpenCode**, or add a custom provider pointing `baseURL` to `http://127.0.0.1:18765/openai/v1`.
- **Claude Code**: Point `ANTHROPIC_BASE_URL` to `http://127.0.0.1:18765/anthropic`.

---

## Verification and Python fallback

Run `cargo test --locked --release --manifest-path rust/Cargo.toml` for native checks. After building the release binaries, `uv sync --extra dev` followed by `uv run pytest` also runs the loopback integration tests in `tests/test_native.py`. They use temporary state and a simulated upstream. The benchmark numbers above describe the original model evaluation, not a Rust vs Python comparison.

For the Python implementation, stop the Rust services first. Use `uv run cot-proxy-tui` for the Python dashboard or `uv run cot-proxy` for the Python proxy. The Windows launch scripts use the Rust executables.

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
