<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bare-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bare-wordmark.svg">
    <img src="assets/bare-wordmark.svg" alt="BARE" width="220">
  </picture>
</p>

# Qwen4-35B-A3B on a Single NVIDIA DGX Spark (BARE v0.6 + DFlash2 + Native Multi-LoRA)

Zero-Python, zero-Docker, **100% lossless** single-node recipe for serving **[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (35B MoE, ~3B active: 30 Gated DeltaNet + 10 QSA Top-512 sparse attention layers, 4-stream hyper-connections, 256 NVFP4 experts, FP8 PLE n-gram table, 248,320 vocab) with **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative decoding and **Native Multi-LoRA** on **1× NVIDIA DGX Spark (GB10 `sm_121a`)**, powered by **[BARE](https://github.com/thefullctx/bare-engine)** (a single ~12 MB Rust + CUDA binary).

<p align="center">
  <img src="benchmarks/bare-qwen4-decode-benchmark.png" alt="BARE Qwen4-35B-A3B Decode Benchmark" width="49%">
  <img src="benchmarks/bare-qwen4-prefill-benchmark.png" alt="BARE Qwen4-35B-A3B Prefill Benchmark (8K, 32K, 128K)" width="49%">
</p>

> **Highlights on 1× NVIDIA DGX Spark (GB10, Stock Top-8 Routing, 0-ULP Lossless Target Verification):**
> * **Cold Boot Time:** `~3–5 min` container warmup → **~16–18 seconds** (8-worker streaming `pread` upload + `POSIX_FADV_DONTNEED`, **~810 MiB host RSS**)
> * **Single-Stream Speculative Decode (`temp=0`, Stock `top-8`):** **211.8 – 213.2 tok/s** (Copy & Edit, `99.4%` accept) · **140.9 / 135.3 tok/s** (Rust Code CLI / HTTP, **`+45–50%` over TensorFold's `93–94 tok/s`**) · **137.5 tok/s** (Strict `json_schema` DFA) · **131.7 tok/s** (Math & Proof Reasoning, `effort=high`) · **147.4 tok/s** (Warm `.bssd` multi-turn follow-up)
> * **Native Multi-LoRA on Frozen 4-Bit `NVFP4` (`v0.6`):** Auto-downloads and serves public Hugging Face PEFT, Unsloth `rsLoRA`, and Tinker `.safetensors` adapters across **both dense trunk projections and all 256 routed MoE experts** (`< 3 µs` per-request `"model"` hot-swap, **0 CUDA-graph recaptures**, **0 token drift** with `DFlash2`, shared-weight multi-lane concurrent serving, and **121.4 tok/s** `+35.2%` on `Pi-Hermes-Concise` with `--lora-merge` at `effort=low`)
> * **Sub-Quadratic Long-Context Cold Prefill (`2K → 128K`):** **1.53 s (`1,445 tok/s`)** @ `2K` · **6.12 s (`1,417 tok/s`)** @ `8K` · **25.93 s (`1,350 tok/s`)** @ `32K` · **116.26 s (`1,206 tok/s`)** @ `140K` *(retains **85.1%** of `8K` speed at `140K` tokens via chunk-64 Tensor-Core DeltaNet + QSA Top-512 sparse attention)*
> * **Lossless 64K FP8 Draft Shortlist + Fused `Seq::Accept` Graph:** Verifies every speculative block against the full 248,320-token target head on-device in one captured CUDA graph (`0` token drift vs. plain greedy across code, prose, `<think>` reasoning, and active LoRA adapters)
> * **Full 6-Component L1 + `.bssd` NVMe SSD Prefix Cache:** Checkpoints tokens/logits, 30 DeltaNet conv+SSM states, 10 QSA KV + indexer block keys + 0–3 raw tail, PLE n-gram/conv state, and the 2,048-slot DFlash2 ring, scoped by 128-bit `LoraFingerprint` (`bssd_warm_equals_cold: PASS`)
> * **Unified Memory Headroom:** `39.1 GiB` active `--fp8-dense` weights + `0.64 GiB` DFlash2 + `5.22 GiB` state @ `262K` context (**~45 GiB total**, leaving `~75+ GiB` free on 128 GB Spark; supports up to **`1,048,576` tokens** single-lane or `8` lanes)
> * **Agent Ready:** Native OpenAI `/v1/chat/completions` + native Anthropic **`/v1/messages`** (direct **Claude Code** & **Hermes** support, discrete `reasoning_effort: off|low|high|xhigh`, XML `<|tool_call>` streaming, and strict `json_schema`).
>
> Companion Spark recipe: [inkling-2-mini-bare-dgx-spark](https://github.com/thefullctx/inkling-2-mini-bare-dgx-spark) · Engine repo: [bare-engine](https://github.com/thefullctx/bare-engine)

---

## DGX Spark Benchmarks (`RadixArk/Qwen4-35B-A3B-NVFP4`, Stock Top-8, 0-ULP Lossless)

| Decode Workload (`1× GB10`, `temp=0.0`) | Throughput | `mean_k` | Acceptance | Speedup vs. Plain |
| :--- | :---: | :---: | :---: | :---: |
| **Copy / Edit (`SuffixLookup` + `DFlash2`, 384 tok)** | **211.8 – 213.2 tok/s** | `7.68` | `99.4%` | **4.14×** |
| **Multi-Turn `.bssd` Warm Prefix Hit (128 tok)** | **147.4 tok/s** | — | — | **2.88×** |
| **Rust Code Generation (`effort=off`, 256 tok CLI / HTTP)** | **140.9 / 135.3 tok/s** | `4.57 / 4.41` | `84.7% / 83.1%` | **2.75× / 2.64×** |
| **Strict `json_schema` (`DFA` + `DFlash2`, 220 tok)** | **137.5 tok/s** | `4.68` | `86.4%` | **2.69×** |
| **Math & Proof Reasoning (`effort=high`, 384 tok)** | **131.7 tok/s** | `4.36` | `83.1%` | **2.57×** |
| **Technical Prose (`effort=off`, 256 tok)** | **61.7 – 66.3 tok/s** | `1.72 – 1.91` | `44.7% – 46.2%` | **1.21× – 1.29×** |
| **Plain Target Baseline (`top-8` W4A4 + FP8 dense)** | **51.2 tok/s** | `1.00` | — | **1.00×** |

| Cold HTTP Prefill (`0%` Prefix Reuse) | Prompt Tokens | Prefill Throughput | Cold TTFT |
| :--- | :---: | :---: | :---: |
| **`2K`** | `2,209` | **1,445.2 tok/s** | **1.53 s** |
| **`8K`** | `8,673` | **1,416.6 tok/s** | **6.12 s** |
| **`32K`** | `34,990` | **1,349.6 tok/s** | **25.93 s** |
| **`128K`** | `140,224` | **1,206.1 tok/s** | **116.26 s** |

*(Also compatible out of the box with `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark` `top-4` routing — `bare inspect` and the CUDA router automatically read `num_experts_per_tok` from `config.json`.)*

---

## Quick Start

```bash
export PATH="$HOME/.local/bin:$PATH"
curl -fsSL https://raw.githubusercontent.com/thefullctx/bare-engine/master/install.sh | bash
git clone https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark.git
cd qwen4-35b-a3b-bare-dgx-spark
cp .env.example .env   # set BARE_API_KEY before exposing the server on a LAN
./start.sh
```

*(First launch automatically downloads `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2` via `curl` / BARE if not already cached in `~/.cache/bare/models` or `~/.cache/huggingface`.)*

Manage the server and inspect live Prometheus + `.bssd` NVMe SSD cache stats:

```bash
./status.sh
./logs.sh
./stop.sh
```

### Persistent `systemd` User Service

```bash
mkdir -p ~/.config/systemd/user
cp systemd/qwen4-35b-a3b-bare.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now qwen4-35b-a3b-bare.service
loginctl enable-linger "$USER"
```

---

## Connect Coding Agents

### 1. Claude Code (Native Anthropic `/v1/messages`)
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
claude --model RadixArk/Qwen4-35B-A3B-NVFP4
```

### 2. Hermes / OpenCode / Aider / Open WebUI (`/v1/chat/completions`)
Point `base_url` at `http://<spark-ip>:8080/v1` with model `RadixArk/Qwen4-35B-A3B-NVFP4`.
- Set `"reasoning_effort": "off"` (or Anthropic `thinking: {"type": "disabled"}`) for zero-thinking instant code generation (`135–141 tok/s`), or `"low"` / `"high"` / `"xhigh"` for explicit `<think>` reasoning traces.

---

## Configuration Knobs (`.env`)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `BARE_BIN` | `bare` | Path to the installed `bare` binary |
| `BARE_MODEL` | `RadixArk/Qwen4-35B-A3B-NVFP4` | Hugging Face repo ID or local checkpoint directory |
| `BARE_DRAFTER_REPO` | `RadixArk/Qwen4-35B-A3B-Dflash2` | Hugging Face repo ID for auto-fetching `Dflash2` when not bundled in `BARE_MODEL` |
| `BARE_HOST` / `BARE_PORT` | `0.0.0.0` / `8080` | Bind address and TCP port |
| `BARE_API_KEY` | empty | Optional bearer / `x-api-key` secret |
| `BARE_CORS_ORIGIN` | empty | Optional allowed browser origin |
| `BARE_SPEC` | `1` | `1` enables `DFlash2` speculative decoding (`0` disables) |
| `BARE_DRAFT_STEPS` | `auto` | Adaptive draft length (`auto`) or fixed `1..7` |
| `BARE_SHORTLIST_LEN` | `65536` | Lossless `DFlash2` FP8 draft-head shortlist size (`BARE_NO_SHORTLIST=1` disables) |
| `BARE_FP8_DENSE` | `1` | `1` quantizes dense trunk + LM head to rowwise E4M3 FP8 (`39.05 GiB`); `0` keeps BF16 (`41.21 GiB`) |
| `BARE_BATCH_LANES` | `1` | `1` = max single-stream speed; `2..8` = shared-weight multi-lane concurrent serving & Multi-LoRA |
| `BARE_LORAS` | empty | Space-separated `[name=]path_or_hf_repo` LoRA specs (dense + 256-expert routed MoE; auto-downloads HF repos) |
| `BARE_DEFAULT_LORA` | empty | Default adapter name when requests pass the base model ID |
| `BARE_LORA_SCALE` | empty (`1.0`) | Optional global LoRA multiplier |
| `BARE_LORA_MERGE` | `0` | `1` folds a single dense-trunk LoRA into weights at load (`0 µs` runtime overhead) |
| `BARE_MAX_SEQ_LEN` | `262144` | Context capacity per lane (up to `1048576` on 128 GB GB10) |
| `BARE_MAX_MEM_GB` | empty | Optional unified memory cap in GiB (e.g. `64`) |
| `BARE_SSD_CACHE_DIR` | `~/.cache/bare/qwen4-ssd` | Directory for 6-component `.bssd` NVMe SSD prefix cache tier |
| `BARE_SSD_CACHE_GB` | `32` | Disk budget in GiB for `.bssd` prefix cache files |

## License
This recipe is licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights have their own licenses.
