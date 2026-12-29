<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bare-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bare-wordmark.svg">
    <img src="assets/bare-wordmark.svg" alt="BARE" width="220">
  </picture>
</p>

# Qwen4-35B-A3B on a Single NVIDIA DGX Spark (BARE v0.13.0 + DFlash2 + Native Multi-LoRA)

Zero-Python, zero-Docker, **100% lossless** single-node recipe for serving **[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (35B MoE, ~3B active: 30 Gated DeltaNet + 10 QSA Top-512 sparse attention layers, 4-stream hyper-connections, 256 NVFP4 experts, FP8 PLE n-gram table, 248,320 vocab) with **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** speculative decoding and **Native Multi-LoRA** on **1× NVIDIA DGX Spark (GB10 `sm_121a`)**, powered by **[BARE v0.13.0](https://github.com/thefullctx/bare-engine)** (a single 27.19 MB stripped Rust + CUDA binary; `8.74 MB` tarball). Also supports `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark` (`top-4`) and `AEON-7/AEON4-35B-A3B-LIBERATED-NVFP4` (128 GB mixed-precision checkpoint).

<p align="center">
  <img src="benchmarks/bare-qwen4-decode-benchmark.png" alt="BARE v0.9.1 Qwen4-35B-A3B decode benchmark: 224.5 tok/s copy/edit, 141.4 JSON schema, 138.1 code, 103.8 reasoning, 78.0 prose, 53.1 plain target" width="49%">
  <img src="benchmarks/bare-qwen4-prefill-benchmark.png" alt="BARE v0.9.1 Qwen4-35B-A3B cold prefill benchmark: 3,115.3 tok/s at 2K, 2,987.2 at 8K, 2,836.9 at 32K, 2,539.7 at 128K" width="49%">
  <br>
  <sub>Measured on BARE <code>v0.9.1</code> on 1× NVIDIA DGX Spark (median of 3 runs, base model, no LoRA). Prompts, raw JSON reports, and chart script: <a href="https://github.com/thefullctx/bare-engine/blob/master/benchmarks/v0.9-qwen4/README.md">bare-engine/benchmarks/v0.9-qwen4</a>.</sub>
</p>

> **Highlights on 1× NVIDIA DGX Spark (GB10, Stock Top-8 Routing, 0-ULP Lossless Target Verification):**
> * **Cold Boot Time:** `~3–5 min` container warmup → **~17–18 seconds** (8-worker streaming `pread` + `POSIX_FADV_DONTNEED`, **~810 MiB host RSS**)
> * **Single-Stream Speculative Decode (`v0.9.1`, `temp=0`, Stock `top-8`):** **224.5 tok/s** (Copy & Edit, `99.1%` accept, `7.53` tok/step) · **141.4 tok/s** (Strict `json_schema` DFA) · **138.1 tok/s** (Rust Code, `effort=off`) · **103.8 tok/s** (Reasoning, `effort=high`) · **78.0 tok/s** (Technical Prose) vs. **53.1 tok/s** plain target
> * **Sub-Quadratic Long-Context Cold Prefill (`v0.9.1`, `2K → 128K`, 0% Reuse):** **0.66 s (`3,115.3 tok/s`)** @ `2K` · **2.74 s (`2,987.2 tok/s`)** @ `8K` · **11.55 s (`2,836.9 tok/s`)** @ `32K` · **51.61 s (`2,539.7 tok/s`)** @ `128K` *(retains **81.5%** of `2K` speed at `128K`, with **`117.2 tok/s`** post-prefill decode)*
> * **`EXACT` vs. `FAST` Modes & `v0.9.2–v0.10.0` Runtime Upgrades:** Bit-exact `EXACT` default (`0` token drift between plain and `DFlash2`); opt-in `--mode fast` for same-precision tensor-core HC/WY prefill (reported via `X-Bare-Execution`); native server-side `--default-*` / `BARE_DEFAULT_*` sampling defaults (`v0.9.5`); single-pass CUDA speculative tree verification; conditioned sparse sampled `DFlash2` (`temperature > 0`, `top_p`, `top_k`, `presence_penalty`, `repetition_penalty`); cancellable windowed prefill; and background `.bssd` NVMe spills off the request path. `v0.10.0` also fixes cold `.bssd` NVMe prefix restores by binding the CUDA context on fresh SSD worker threads in the shared `ssd_cache.rs` ([PR #61](https://github.com/thefullctx/bare-engine/pull/61))
> * **Native Multi-LoRA on Frozen 4-Bit `NVFP4`:** Auto-downloads HF PEFT, Unsloth `rsLoRA`, and Tinker `.safetensors` adapters across dense trunk + all 256 routed MoE experts (`< 3 µs` `"model"` hot-swap, **0 CUDA-graph recaptures**, **0 token drift** with `DFlash2`, up to **`16` shared-weight paged lanes** with `--batch-lanes 1..=16`, and `--lora-merge` zero-overhead folding)
> * **Full 6-Component L1 + `.bssd` NVMe SSD Prefix Cache:** Checkpoints tokens/logits, 30 DeltaNet conv+SSM states, 10 QSA KV + indexer block keys + 0–3 raw tail, PLE n-gram/conv state, and the 2,048-slot DFlash2 ring, scoped by 128-bit `LoraFingerprint`, plus `--prefix-cache-ram-percent` RAM cache sizing
> * **Multi-Checkpoint Compatibility:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`top-8`), `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark` (`top-4`), and `AEON-7/AEON4-35B-A3B-LIBERATED-NVFP4` (128 GB profile, `59.0 GiB` weights, native per-channel FP8 projections + BF16 PLE; **`128.2 tok/s`** code / **`74.5 tok/s`** prose with external `DFlash2` + `--fp8-dense`)
> * **Agent Ready & Built-In Ops:** Native OpenAI `/v1/chat/completions` + native Anthropic **`/v1/messages`** (direct **Claude Code** & **Hermes** support), `bare chat` (with `/model` auto-discovery), live `bare monitor` (or press `m` in `bare serve`), and `bare service` lifecycle control
> * **`v0.13.0` — CUDA VMM Demand-Paged KV Slabs:** On by default with 2 MiB physical granules and fixed virtual addresses (preserving CUDA Graph captures and `0`-ULP `EXACT` parity). Side-by-side GB10 (`:8080` Qwen4 262K + `:8082` Muse 2-lane 65K) drops idle KV RAM from `6.78 GiB → 0.00 GiB` (**`+6.91 GiB`** free unified RAM immediately; Qwen4 alone `5.156 GiB → 0.000 GiB` idle, `60 MiB` after 1 turn; **`+6.38 GiB`** free after 1 turn on both, `98.4%` less KV RAM). Opt-in `--vmm-shrink` / `BARE_VMM_SHRINK=1` releases unused 2 MiB granules back to the OS on reset (verified `140.0 MiB → 60.0 MiB`, `80.0 MiB` freed on Qwen4 262K). Live `bare_vmm_*` Prometheus metrics on `/metrics` (single-lane & multi-lane) and `VMM KV` section in `bare inspect`. See [docs/VMM_KV_SLABS.md](https://github.com/thefullctx/bare-engine/blob/master/docs/VMM_KV_SLABS.md).
> * **`v0.12.0` — `.bssd` v2 Incremental NVMe Checkpoints & Tooling:** 64-token incremental pages, CRC-32C `pins.log`, exclusive `state.lock`, tiered guarantees (`bitwise_continuation`, `kv_restore`, `context_only`), authenticated `/v1/bare/checkpoints*` HTTP routes, `bare chat` slash commands (`/save`, `/load`, `/checkpoints`, `/verify`, `/unpin`), `bare run --save-checkpoint`/`--restore-checkpoint`, `bare cache checkpoints|verify|unpin|gc|prune-legacy`, `bare xray` live token-source viewer, OpenAI `/v1/responses` API, and `bare monitor` model switching. See [docs/CHECKPOINTS.md](https://github.com/thefullctx/bare-engine/blob/master/docs/CHECKPOINTS.md).
>
> Companion Spark recipes: [muse-glimmer-1.5-30b-bare-dgx-spark](https://github.com/thefullctx/muse-glimmer-1.5-30b-bare-dgx-spark) · [inkling-2-mini-bare-dgx-spark](https://github.com/thefullctx/inkling-2-mini-bare-dgx-spark) · Engine repo: [bare-engine](https://github.com/thefullctx/bare-engine) · Full engine recipe: [recipes/qwen4-35b-a3b.md](https://github.com/thefullctx/bare-engine/blob/master/recipes/qwen4-35b-a3b.md)

---

## DGX Spark Benchmarks (`RadixArk/Qwen4-35B-A3B-NVFP4`, Stock Top-8, 0-ULP Lossless)

Measured on `v0.9.1` (1× GB10, 128 GB unified memory, `--fp8-dense --drafter dflash2`, 64K FP8 shortlist, `temperature=0.0`, median of 3 runs, base model, no LoRA). With `--verify-baseline`, `DFlash2` matched the plain target output hash on the code prompt (`975921900103185955`, 0 token drift).

| Decode Workload (`1× GB10`, `temp=0.0`) | Throughput | `tok/step` | Acceptance | Speedup vs. Plain |
| :--- | :---: | :---: | :---: | :---: |
| **Copy / Edit (`SuffixLookup` + `DFlash2`, 384 tok)** | **224.5 tok/s** | `7.53` | `99.1%` | **4.23×** |
| **Strict `json_schema` (`DFA` + `DFlash2`, 256 tok)** | **141.4 tok/s** | `4.13` | `80.1%` | **2.66×** |
| **Code — Rust (`LRU cache`, `effort=off`, 256 tok)** | **138.1 tok/s** | `4.13` | `81.8%` | **2.60×** |
| **Reasoning (`proofs`, `effort=high`, 384 tok)** | **103.8 tok/s** | `2.95` | `70.1%` | **1.95×** |
| **Technical Prose (`effort=off`, 256 tok)** | **78.0 tok/s** | `2.03` | `55.6%` | **1.47×** |
| **Plain Target Baseline (`top-8` W4A4 + FP8 dense)** | **53.1 tok/s** | `1.00` | — | **1.00×** |

| Cold Prefill (`0%` Prefix Reuse) | Prompt Tokens | Prefill Throughput | Cold TTFT | Decode After |
| :--- | :---: | :---: | :---: | :---: |
| **`2K`** | `2,048` | **3,115.3 tok/s** | **0.66 s** | **169.8 tok/s** |
| **`8K`** | `8,192` | **2,987.2 tok/s** | **2.74 s** | **169.4 tok/s** |
| **`32K`** | `32,768` | **2,836.9 tok/s** | **11.55 s** | **143.1 tok/s** |
| **`128K`** | `131,072` | **2,539.7 tok/s** | **51.61 s** | **117.2 tok/s** |

### Server Sampling Defaults (`v0.9.5`)

`bare serve` supports native `--default-temperature`, `--default-top-p`, `--default-top-k`, `--default-presence-penalty`, and `--default-repetition-penalty` flags (with `BARE_DEFAULT_*` env fallbacks). Defaults apply only when a request omits the field — explicit client values always win, including `temperature: 0`, `top_k: 0` / `-1`, `presence_penalty: 0`, and `repetition_penalty: 1`. `/v1/messages` caps a default temperature above `1.0` at `1.0`, and `GET /v1/models` exposes configured defaults under `default_sampling`.

Measured on GB10 (`DFlash2`, `EXACT` mode) vs. the earlier `0.7 / 0.95 / 20 / presence 0.5 / repetition 1.05` agent preset:

| Workload | Baseline (`0.7 / 0.95 / 20 / 0.5 / 1.05`) | Recommended (`0.4 / 0.85 / 12 / 0.0 / 1.0`) | Gain |
| :--- | ---: | ---: | ---: |
| Code — Rust (decode tok/s) | 126.0 | 145.1 | **+15.1%** *(+30.8% vs. upstream `T=1.0`)* |
| Technical Prose (decode tok/s) | 79.2 | 85.1 | **+7.5%** |
| Stage 2 `high` reasoning mean (decode tok/s) | 79.8 | 88.1 | **+10.4%** *(`93.4%` of greedy)* |
| `DFlash2` acceptance | 60.9% | 67.6% | **+6.7 pts** |

If long multi-turn agent sessions ever start repeating, pass `--default-presence-penalty 0.2` (up to `0.3`) as an easy fallback.

### Compatible Checkpoints

- **`piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark` (`top-4` routing):** Works out of the box — `bare inspect` and the CUDA router automatically read `num_experts_per_tok` from `config.json`.
- **`AEON-7/AEON4-35B-A3B-LIBERATED-NVFP4` (128 GB profile):** Mixed-precision text checkpoint (`59.0 GiB` weights, including `38.1 GiB` BF16 PLE shards + 320 native per-channel FP8 projections). No bundled `Dflash2/`, so pass `--drafter /path/to/Qwen4-35B-A3B-Dflash2` (or set `BARE_DRAFTER`). On `v0.9.2` (256 greedy tokens, `--fp8-dense`): **128.2 tok/s** code (`79.6%` accept vs. `54.8 tok/s` plain) and **74.5 tok/s** prose (`54.0%` accept vs. `54.4 tok/s` plain); without `--fp8-dense`, **122.8 tok/s** code (`82.3%` accept vs. `48.8 tok/s` plain).

---

## Quick Start

### Option A: One command with `bare serve`

```bash
# 1. Install BARE v0.13.0 (SHA-256 verified)
curl -fsSL https://raw.githubusercontent.com/thefullctx/bare-engine/master/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"

# 2. Serve on loopback (add --host 0.0.0.0 with BARE_API_KEY for LAN access)
bare serve RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 \
  --port 8080 \
  --fp8-dense \
  --spec \
  --default-temperature 0.4 \
  --default-top-p 0.85 \
  --default-top-k 12 \
  --default-presence-penalty 0.0 \
  --default-repetition-penalty 1.0 \
  --ssd-cache-dir ~/.cache/bare/qwen4-ssd

# 3. Chat or monitor from another terminal (or press m inside bare serve)
bare chat
bare monitor
```

### Option B: Turnkey scripts (`start.sh` / `status.sh` / `stop.sh` / `logs.sh`)

```bash
git clone https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark.git
cd qwen4-35b-a3b-bare-dgx-spark
cp .env.example .env   # keep BARE_HOST=127.0.0.1 or set BARE_API_KEY before binding 0.0.0.0
./start.sh
./status.sh
./logs.sh
./stop.sh
```

*(First launch automatically downloads `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2` via `curl` / BARE if not already cached in `~/.cache/bare/models` or `~/.cache/huggingface`.)*

### Option C: Persistent `systemd` user service + `bare service`

```bash
mkdir -p ~/.config/systemd/user
cp systemd/qwen4-35b-a3b-bare.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now qwen4-35b-a3b-bare.service
loginctl enable-linger "$USER"

# Inspect or manage via bare service
bare service --unit qwen4-35b-a3b-bare.service status
bare service --unit qwen4-35b-a3b-bare.service logs -f
bare service --unit qwen4-35b-a3b-bare.service restart
```

---

## Connect Coding Agents

### 1. Claude Code (Native Anthropic `/v1/messages`)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144 \
claude --model RadixArk/Qwen4-35B-A3B-NVFP4
```

### 2. Hermes / OpenCode / Aider / Open WebUI (`/v1/chat/completions`)

Point `base_url` at `http://127.0.0.1:8080/v1` with model `RadixArk/Qwen4-35B-A3B-NVFP4` (or use `http://<spark-ip>:8080/v1` with `BARE_HOST=0.0.0.0` and `BARE_API_KEY` set).
- **Reasoning effort:** `"reasoning_effort": "off"` (or Anthropic `thinking: {"type": "disabled"}`) skips `<think>` traces for fast direct code generation; `"low"`, `"high"`, or `"xhigh"` enables explicit reasoning.
- **Sampling:** Omit client sampling overrides in Hermes / OpenCode / Aider to inherit this recipe's native server defaults (`0.4 / 0.85 / 12 / pres=0.0 / rep=1.0`, exposed via `default_sampling` on `GET /v1/models`). Explicit request values always win — including `temperature: 0` when you want bit-exact `EXACT` greedy decoding. If long multi-turn sessions ever repeat, bump `--default-presence-penalty` to `0.2–0.3`.

---

## Configuration Knobs (`.env`)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `BARE_BIN` | `bare` | Path to the installed `bare` binary |
| `BARE_MODEL` | `RadixArk/Qwen4-35B-A3B-NVFP4` | Hugging Face repo ID or local checkpoint directory |
| `BARE_DRAFTER_REPO` | `RadixArk/Qwen4-35B-A3B-Dflash2` | Hugging Face repo ID for auto-fetching `Dflash2` when not bundled in `BARE_MODEL` |
| `BARE_DRAFTER` | empty | Optional explicit local path override for `DFlash2` (e.g. external drafter for AEON4) |
| `BARE_HOST` / `BARE_PORT` | `127.0.0.1` / `8080` | Bind address and TCP port (set `BARE_API_KEY` before binding `0.0.0.0`) |
| `BARE_API_KEY` | empty | Optional bearer / `x-api-key` secret (exported to `bare` via env; also used by `status.sh` for `/metrics`, which now prints live `bare_vmm_*` gauges alongside existing metrics) |
| `BARE_CORS_ORIGIN` | empty | Optional allowed browser origin |
| `BARE_MODE` | `exact` | `exact` (bit-identical default) or `fast` (opt-in same-precision tensor-core HC/WY prefill) |
| `BARE_DEFAULT_TEMPERATURE` | `0.4` | Native server default `temperature` (`0.0..=2.0`; blank leaves unset; explicit request wins) |
| `BARE_DEFAULT_TOP_P` | `0.85` | Native server default `top_p` (`0.0..=1.0`; blank leaves unset) |
| `BARE_DEFAULT_TOP_K` | `12` | Native server default `top_k` (`>=0`, or `0`/`-1` disabled; blank leaves unset) |
| `BARE_DEFAULT_PRESENCE_PENALTY` | `0.0` | Native server default `presence_penalty` (`-2.0..=2.0`; blank leaves unset) |
| `BARE_DEFAULT_REPETITION_PENALTY` | `1.0` | Native server default `repetition_penalty` (`(0.0, 4.0]`; blank leaves unset) |
| `BARE_SPEC` | `1` | `1` enables `DFlash2` speculative decoding (`0` disables) |
| `BARE_DRAFT_STEPS` | `auto` | Adaptive draft length (`auto`) or fixed `1..7` |
| `BARE_SHORTLIST_LEN` / `BARE_NO_SHORTLIST` | `65536` / `0` | Lossless `DFlash2` FP8 draft-head shortlist size (`BARE_NO_SHORTLIST=1` disables) |
| `BARE_FP8_DENSE` | `1` | `1` quantizes dense trunk + LM head to rowwise E4M3 FP8 (`39.05 GiB`); `0` keeps BF16 (`41.21 GiB`) |
| `BARE_BATCH_LANES` | `1` | `1` = max single-stream speed; `2..16` = shared-weight concurrent paged lanes & Multi-LoRA |
| `BARE_LORAS` | empty | Space-separated `[name=]path_or_hf_repo` LoRA specs (dense + 256-expert routed MoE; auto-downloads HF repos) |
| `BARE_DEFAULT_LORA` | empty | Default adapter name when requests pass the base model ID |
| `BARE_LORA_SCALE` | empty (`1.0`) | Optional global LoRA multiplier |
| `BARE_LORA_MERGE` | `0` | `1` folds a single dense-trunk LoRA into weights at load (`0 µs` runtime overhead) |
| `BARE_MAX_SEQ_LEN` | `262144` | Context capacity per lane (up to `1048576` on 128 GB GB10) |
| `BARE_PREFIX_SLOTS` | empty (`auto`) | Optional override for retained prefix-cache conversation slots (`0` disables reuse) |
| `BARE_PREFIX_CACHE_RAM_PERCENT` | empty (`95`) | Optional RAM prefix-cache ceiling (`0..=95`% of free RAM after load minus OS reserve) |
| `BARE_MAX_MEM_GB` | empty | Optional unified memory cap in GiB (e.g. `64`) |
| `BARE_SSD_CACHE_DIR` | `~/.cache/bare/qwen4-ssd` | Directory for 6-component `.bssd` NVMe SSD prefix cache tier, including `.bssd` v2 incremental checkpoints; each `bare serve` instance needs its own `--ssd-cache-dir` |
| `BARE_SSD_CACHE_GB` | `32` | Disk budget in GiB for `.bssd` prefix cache files |
| `BARE_VMM_SHRINK` | `0` | Opt-in `--vmm-shrink` to release unused 2 MiB VMM KV granules back to the OS on reset (single-lane contiguous slabs) |
| `BARE_DISABLE_VMM` | `0` | Kill-switch passing `--no-vmm-kv` to force eager `cuMemAlloc` instead of demand-paged VMM KV slabs |
| `HF_TOKEN` | empty | Optional Hugging Face token for gated/private model & LoRA downloads |

## License

This recipe is licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights have their own licenses.
