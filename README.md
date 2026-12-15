# Llama.cpp Server with Docker with 6GB VRAM

![NVIDIA RTX A2000 6GB](rtx_a2000.jpg)

Docker-based deployment of an OpenAI-compatible LLM API server powered by [llama.cpp](https://github.com/ggml-org/llama.cpp) with CUDA and MTP speculative decoding, optimized for **NVIDIA GPUs with 6 GB VRAM** (RTX A2000).

Three production models run in parallel on separate RTX A2000 machines, serving ~27–33 tok/s each — fully private, fully local.

## 🖥️ Can I run Qwen4 35B-A3B on my machine?

Yes — **Qwen4 35B-A3B in `IQ3_S`** (a 35-billion-parameter MoE) runs on a **6 GB card**. It works on ordinary, cheap hardware because the routed experts are kept in host RAM and the engram shard on disk; the GPU only holds the attention/shared weights plus a 1 GB hot-expert cache. The figures below are for the `IQ3_S` GGUF at `n_ctx=131072` with `q8_0` KV; the `Q4_K_XL` variant needs more host RAM.

| Requirement | Minimum | Works well at |
|---|---|---|
| **GPU VRAM** | **6 GB** (RTX A2000 6 GB — measured; 5624 MiB used at 128K `q8_0` KV) | 8–12 GB gives headroom |
| **Host RAM** | **24 GB** | **30 GB** (prod `.19` measured: 12,5 GiB spare at peak) / 40 GB (22,8 GiB spare) |
| **Disk** | ~28 GB free for the GGUF shards | NVMe — the engram is streamed from disk |
| CPU / OS | any recent x86-64, Linux + Docker | AVX2 helps the CPU-side experts |

**At 24 GB host RAM, keep `load-mode = mmap`** in `configs/router.ini` — `mlock` pins ~15 GiB of RAM permanently and is only safe from ~30 GB up. `mmap` costs ~10% prefill (745–813 instead of 831–896 tok/s) but the file cache stays reclaimable, so the host cannot be pushed into swap. Details: [Host RAM budget](#host-ram-budget-of-the-active-config-measured-2026-12-15-dev-38-40-gb-host).

> ### 🏆 Record: Qwen4 35B-A3B on a 6 GB card (2026-12-15)
>
> A **35-billion-parameter MoE model** running on an **RTX A2000 6 GB** at **128K context with `q8_0` KV cache**:
>
> | Metric | Measured | Before |
> |---|---:|---:|
> | **Prefill** | **831–896 tok/s** | 376–394 tok/s |
> | **Decode** | **31,9–33,6 tok/s** | 30,7 tok/s |
> | Context | 131 072 tokens (`q8_0` KV) | unchanged |
> | VRAM | 5624 MiB peak | 5284 MiB |
>
> **+118% prefill** with no change to quantization, context size or KV format. Routed experts live in host RAM, the engram shard on disk, and a 1 GB hot-expert cache in VRAM.
>
> How it was achieved — two levers, nothing exotic:
> 1. **`-ub 512 → 1792`** (with `-b = 2 × -ub`). The cost of streaming the CPU-side experts is roughly constant per batch, so a larger physical batch amortizes it. `-ub 2048` is the ceiling: CUDA OOM.
> 2. **`load-mode = mmap → mlock`** — pin the model in host RAM instead of paging it off disk. ~10% on top, **zero VRAM cost**, host still keeps 22–24 GB available of 40 GB, swap ~0.
>
> Decode stayed memory-bandwidth-bound throughout (30,7 → 32–33,6 tok/s), so `moe-cache-mib=1024` was left untouched. Needle-in-a-haystack retrieval re-verified at **93 072 tokens** (867,8 tok/s, correct answer). Full measurement matrix: [Qwen4 35B-A3B on 6 GB](#qwen4-35b-a3b-on-6-gb).

---

## Table of Contents

- [Features](#features)
- [🖥️ Can I run Qwen4 35B-A3B on my machine?](#-can-i-run-qwen4-35b-a3b-on-my-machine)
- [Technologies](#technologies)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Qwen4 35B-A3B on 6 GB](#qwen4-35b-a3b-on-6-gb)
- [Router mode (default)](#router-mode-default)
- [Operations](#operations)
- [Project Structure](#project-structure)
- [CI/CD](#cicd)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [Known issues](#known-issues)
- [License](#license)

---

## Features

- OpenAI-compatible chat completions API (`/v1/chat/completions`)
- **Qwen4 35B-A3B IQ3\_S** on a 6 GB card — routed experts in host RAM, engram on disk, 128K context, **831–896 tok/s prefill**
- Optional MTP speculative decoding for models that support it (Gemma 4; Qwen4 has the head embedded but it is slower here)
- Multiple profiles: Qwen4, Gemma 4 26B, Gemma 4 E2B vision, plus specialized coding/abliterated variants
- Flash Attention, `q8_0` KV cache, 128K context (Qwen4)
- Prompt cache in system RAM (`--cache-ram`)
- **Router mode is the default** — one server, models loaded on demand via the `model` field (single-model compose remains a fallback)
- Gemma 4 E2B vision — multimodal image detection (camera loop ~500 ms/cycle, ~85–95 tok/s)
- GPU watchdog with self-heal (CPU fallback detection)
- One-command provisioning (`install-llama.sh`)
- CI/CD: GitHub Actions → GitHub Container Registry

## Technologies

| Component | Detail |
|---|---|
| **Runtime** | [llama.cpp](https://github.com/ggml-org/llama.cpp) `master` |
| **Server** | `llama-server` with CUDA, curl, OpenSSL |
| **GPU API** | CUDA 12.4 |
| **Container** | Docker + docker-compose |
| **GPU in Docker** | `nvidia-container-toolkit` |
| **Registry** | GitHub Container Registry (`ghcr.io/noxgle/llama-server`) |
| **Models** | HuggingFace GGUF: Qwen4 `UD-IQ3_S`, Gemma 4 via Unsloth (retired Qwen3.6 configs in `configs/archive/`) |
| **Quantization** | IQ3\_S, Q4\_K\_M, Q5\_K\_M, Q8\_K\_XL |

## Architecture

```
Proxmox Host
├── Prod LXC (.19) — prod-llama-6G: Qwen4 router (active), systemd unit llama-router.service
└── Dev LXC (.38) — retired 2026-12-15 (powered off); was the benchmarking/tuning box
```

Each deployment runs a Docker container with:
- `restart: unless-stopped` — auto-recovery
- GPU via `deploy.resources.reservations.devices` (compose) or `--runtime=nvidia` (router wrapper), **never `--gpus all`**
- model weights bind-mounted at `/models` (router) or in the HF cache volume (compose fallback)
- optional `llama-gpu-watchdog.timer` — detects CPU fallback, self-heals

Host pre-requisites: NVIDIA drivers, GPU passthrough (for Proxmox LXC), kernel modules auto-load.

> **Full provisioning details:** [`deploy/install-llama.sh`](deploy/install-llama.sh) (single-command install) or [`bootstrap/fresh-proxmox/`](bootstrap/fresh-proxmox/) (Proxmox → LXC → Docker bootstrap).

---

## Quick Start

### New machine (Debian 12+ / Ubuntu 22.04+)

```bash
# Qwen4 35B-A3B IQ3_S (128K context, q8_0 KV, RTX A2000 6 GB, ~30 GB free)
bash <(curl -fsSL https://raw.githubusercontent.com/noxgle/llama_6GB/master/deploy/install-llama.sh) qwen4

# Gemma4 26B (alternative, ~27 tok/s)
bash <(curl -fsSL https://raw.githubusercontent.com/noxgle/llama_6GB/master/deploy/install-llama.sh) gemma4
```

The script installs Docker, `nvidia-container-toolkit`, pulls the server image, downloads model weights, and starts the **router** on port 8089 (default mode). Base Qwen3.6 Q4/Q5 were retired on 2026-12-13 after an A/B against Qwen4 (see below); their configs are in `configs/archive/`.

> **Minimum disk:** 30 GB for Qwen4 IQ3_S (both shards), 70 GB for the full multi-model set. For Proxmox LXC: GPU passthrough required on host.

### Local build (host-optimized, ~18% faster)

By default, `install-llama.sh` pulls a pre-built CI image with `GGML_NATIVE=OFF` — a universal binary compatible with all x86-64 CPUs.

For maximum throughput, build directly on the target machine:

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/noxgle/llama_6GB/master/deploy/install-llama.sh) qwen4 --build-local
```

This sets `GGML_NATIVE=ON`, enabling `-march=native` optimization for the host CPU. Measured **+18% tok/s** on Ryzen 5600X (33.9 vs 28.6 tok/s in short-gen benchmarks). Build takes ~36 min — one-time cost per machine.

### Stable version (production)

Pin to a specific release tag instead of `master`:

```bash
# Current stable (stable-b12167-v1) — legacy models
bash <(curl -fsSL https://raw.githubusercontent.com/noxgle/llama_6GB/stable-b12167-v1/deploy/install-llama.sh) gemma4
# Qwen4 uses its own dedicated tag (b13186 + sm_86)
docker pull ghcr.io/noxgle/llama-server:qwen4-b13186-v1
```

> **Vision note:** Gemma 4 E2B vision history is in `AGENTS.md` (b10068 rollback). Qwen4 requires the dedicated `:qwen4-b13186-v1` tag.

### Verify

```bash
curl http://<server-ip>:8089/health
curl http://<server-ip>:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"model":"qwen4-iq3s","max_tokens":200,"reasoning_effort":"off"}' | jq .
```

---

## Configuration

### Model profiles

| Profile | Config file | Model source | Speed | VRAM |
|---|---|---|---|---:|
| **Gemma4 26B Q4\_K\_M + MTP** | `configs/gemma4-26b-q4-k-m-mtp.env` | Local GGUF (symlink) + draft head | ~27 tok/s | ~5.4 GiB |
| **Gemma 4 E2B Q4\_K\_M + vision + MTP** | `configs/gemma4-e2b-q4-k-m-mtp.env` | Local GGUF + mmproj + MTP draft | ~95 tok/s | ~4.4 GiB |
| **Gemma 4 E2B FAST v2** (camera) | `configs/gemma4-e2b-q4-k-m-mtp-fast-v2.env` | Local GGUF + mmproj + MTP draft | ~500 ms/cycle | ~4.4 GiB |
| **Gemma4 Q8\_K\_XL** (deprecated) | `configs/gemma4-26b-q8_0-mtp.env` | Local GGUF (symlink) + draft head | ~11 tok/s | ~4.0 GiB |
| **Qwen4 35B-A3B IQ3\_S** (6 GB) | `configs/qwen4-35b-a3b-iq3s-6gb.env` | Local 2-shard GGUF (IQ3\_S) | ~32 tok/s (prefill ~830–900 tok/s) | ~5.5 GiB |

### Switching models

```bash
# Fallback single-model mode (router must be stopped first)
cp configs/qwen4-35b-a3b-iq3s-6gb.env .env
docker compose down && docker compose up -d
```

Or use `llama.sh` (see [Operations](#operations)).

### Post-Install: Gemma4 manual steps

The `install-llama.sh gemma4` script pre-caches the main model but needs two manual steps:

**1. Download the MTP draft head:**
```bash
curl -L -o /opt/llama/models/gemma4-26b-q8-mtp.gguf \
  https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/MTP/gemma-4-26B-A4B-it-Q8_0-MTP.gguf
```

**2. Create symlinks (container paths only!):**
```bash
MAIN_HASH=$(find /var/lib/docker/volumes/llama_hf-cache/_data/hub/ \
  -name "*UD-Q4_K_M*" -type f -exec basename {} \; | head -1)
ln -sf \
  "/root/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/blobs/$MAIN_HASH" \
  /opt/llama/models/gemma4-26b-q4-k-m.gguf
```

Verify:
```bash
docker run --rm -v /opt/llama/models:/models -v llama_hf-cache:/root/.cache/huggingface \
  --entrypoint bash ghcr.io/noxgle/llama-server:latest \
  -c "head -c 4 /models/gemma4-26b-q4-k-m.gguf | od -A x -t x1z"
# Expected: 000000 47 47 55 46  >GGUF<
```

### Key environment variables

| Variable | Description | Qwen4 (default) |
|---|---|---|
| `MODEL` / `MODEL_FLAG` | Model source (`-m` local path) | `/models/qwen4/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf` |
| `CTX` | Context length | `131072` (128K) |
| `NGLAYERS` | GPU layers (999 = all) | `999` |
| `BATCH` / `UBATCH` | Batch sizes | `1024` / `512` |
| `CACHE_TYPE_K` / `CACHE_TYPE_V` | KV cache precision | `q8_0` / `q8_0` |
| `CACHE_RAM` | Prompt cache in system RAM (MB) | `2048` |
| `OT_VALUE` | Tensor override (`-ot`) | `per_layer_token_embd=CPU,exps=CPU` |
| `MOE_CACHE_MIB` | GPU hot-expert cache | `1024` |
| `LOAD_MODE` | Weight loading | `mmap` (`LAZY_MODE=on`) |
| `SPEC_TYPE` | Speculative decoding mode | `none` (MTP head embedded but slower) |
| `CPUMOE` | MoE expert placement | `exps=CPU` |
| `THREADS` / `THREADS_BATCH` | CPU threads (match LXC vCPU count) | `4` / `4` |

> **Important:** `.env` changes require `docker compose down && docker compose up -d` — `restart` does **not** re-read `.env`. The `.env` file is in `.gitignore` and excluded from `sync.sh push`. To apply config changes on a server: `cp configs/<name>.env .env && docker compose down && docker compose up -d`.

### Qwen4 35B-A3B on 6 GB

Qwen4 is a 35B MoE (3B active) with a 20B n-gram embedding table ("engram"). It runs on a 6 GB card because **only the dense part (~2.4 GB) and a small hot-expert cache are on the GPU**; the 256 routed experts stay in host RAM and the 11.5 GB engram is memory-mapped from disk.

```bash
# One-command install (image + both GGUF shards + .env)
bash deploy/install-llama.sh qwen4

# Or manually:
docker pull ghcr.io/noxgle/llama-server:qwen4-b13186-v1
cp configs/qwen4-35b-a3b-iq3s-6gb.env .env
docker compose down && docker compose up -d    # down+up, never restart
./llama.sh start qwen4                         # docker run alternative
```

API model id: `qwen4-35b-a3b-iq3s` (preset `qwen4-35b-a3b-iq3s-6gb`).

**Requirements:** llama.cpp **b13186+** (Qwen4 landed in PR #33626) with **sm\_86** CUDA kernels — the dedicated CI tag `qwen4-b13186-v1`. The normal `:stable-b12167-v1` image does not support Qwen4. ~30 GB free disk for both shards (29.8 GB), 40 GB RAM recommended (experts + mmap'd engram).

**How the profile fits in 6 GB:**

| Setting | Value | Reason |
|---|---|---|
| `CTX` / KV | `131072`, `q8_0`/`q8_0` | KV grows only in 10 sparse-attention layers (~1.25 GiB at 128K) |
| `LOAD_MODE` / `LAZY_MODE` | `mmap` / `on` | engram shard read on demand from disk |
| `OT_VALUE` | `per_layer_token_embd=CPU,exps=CPU` | engram + routed experts in host RAM |
| `MOE_CACHE_MIB` | `1024` | hot-expert cache; **≥1536 OOMs at 128K/q8_0** |
| `MOE_CACHE_CPU_SHARE` | `0.95` | +13% generation at no VRAM cost |
| `SPEC_TYPE` | `none` | MTP head is embedded but slower here |

**Measured (RTX A2000 6 GB, 4 vCPU, 40 GB RAM):**

| Setup | Gen | Prefill | VRAM |
|---|---:|---:|---:|
| 16K, `q4_0` KV, cache 3072 | 43,3 tok/s | 56 tok/s | 5498 MiB |
| 16K, `q4_0` KV, cache 256 | 32,4 tok/s | 44 tok/s | 2680 MiB |
| 128K, `q8_0` KV, cache 1024, `-b 1024 -ub 512`, `mmap` (baseline) | 30,7 tok/s @91k | 376–394 tok/s | 5284 MiB |
| **128K, `q8_0` KV, cache 1024, `-b 3584 -ub 1792`, `mlock` (active)** | **31,9–33,6 tok/s @60k–127k** | **831–896 tok/s** | **5624 MiB** |

**Prefill tuning (2026-12-15, dev `.38`, router `qwen4-iq3s`, `cache_prompt: false`, 3 runs):**

| `-ub` / `-b` | load-mode | 6k | 24k | 85k | 120k | peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| 512 / 1024 | `mmap` | 375,8 | 394,2 | 383,6 | 379,2 | 5284 MiB |
| 1024 / 2048 | `mmap` | 594,1 | 614,7 | 595,5 | 583,2 | 5388 MiB |
| 1536 / 3072 | `mmap` | 749,7 | 767,1 | 728,1 | 712,5 | 5526 MiB |
| 1792 / 3584 | `mmap` | 745,5 | 813,1 | 780,1 | 764,0 | 5592 MiB |
| 1920 / 3584 | `mmap` | 751,9 | 819,2 | 783,6 | 767,3 | 5612 MiB |
| **1792 / 3584** | **`mlock`** | **830,9** | **893,7** | **849,7** | **830,8** | **5624 MiB** |
| 1792 / 1024 | `mlock` | — | 698,8 | — | — | 5378 MiB |
| 2048 / 3584 | `mlock` | CUDA OOM — model fails to load | | | | — |

`-ub` is the lever for prefill on this model: the cost of streaming the CPU-pinned experts per batch is roughly constant, so a larger physical batch amortizes it. `mlock` (model pinned in host RAM instead of paged from disk) adds ~10% on top at no VRAM cost — the 40 GB host keeps ~22–24 GB available and swap stays ~0. Decode is essentially unchanged by either lever (30,7 → 31,9–33,6 tok/s), so `moe-cache-mib=1024` is kept untouched. If VRAM ever gets tighter, `-ub 1536 -b 3072` (5516 MiB, ~840 tok/s) is the fallback.

#### Host RAM budget of the active config (measured 2026-12-15, dev `.38`, 40 GB host)

| What | `mlock` (active) | `mmap` |
|---|---:|---:|
| `llama-server` RSS | 16,33 GiB (`VmHWM` 17,97 GiB) | ~1,5 GiB + reclaimable page cache |
| `docker stats llama-router` | 16,34 GiB = 40,8% of host | ~0,2 GiB |
| `VmLck` / `Unevictable` | **14,78 GiB — permanently pinned** | 0 |
| `MemAvailable` at load | 24,6 GiB | 38,9 GiB |
| `MemAvailable` during prefill 120k + decode 90k | **22,8 GiB** | 37,9 GiB |
| Swap used | ~0 (42 MiB) | ~0 |

`mlock` costs **≈ 15 GiB of unevictable RAM** — that is the whole price of the +10% prefill, and it is exactly the `VmLck` figure. The model is 17,03 GiB + 10,73 GiB engram on disk, but only ~14,8 GiB becomes resident because `lazy-mode` streams the engram layer by layer.

RAM headroom rule for this config:

| Host RAM | Verdict |
|---|---|
| **≥ 40 GB** | comfortable — 22,8 GiB spare even at peak load, swap untouched |
| **~30 GB** | works, but tight (~13 GiB spare; the pinned 14,8 GiB is not reclaimable) |
| **< ~24 GB** | **do not use `mlock`** — keep `load-mode = mmap`, where the file cache stays reclaimable; you pay ~10% prefill (745–813 tok/s instead of 831–896) and the host cannot be pushed into swap-death |

Check it live with `docker stats --no-stream llama-router`, `grep -E "MemAvailable|Unevictable" /proc/meminfo` and `grep VmLck /proc/$(pgrep -f "llama-server --cache-reuse")/status`.

#### Prod `.19` validation (2026-12-15, `prod-llama-6G`, 30 GB LXC, same preset)

The tuned preset (`ctx 131072`, `q8_0` KV, `-b 3584 -ub 1792`, `moe-cache-mib 1024`, `load-mode mlock`) was copied verbatim to prod `/opt/llama` (`configs/router.ini` md5 `3878fab7…`) and re-measured there. Same image `qwen4-b13186-v1`, same GPU, 4 vCPU pinned to host cores 0,4,8,11 (`cpu.max = max 100000`).

| Metric (prod `.19`, `mlock`) | Measured | Dev `.38` |
|---|---:|---:|
| Prefill 6k / 24k / 85k / 120k | 821,4 / **884,9** / 848,8 / 831,6 tok/s | 830,9 / 893,7 / 849,7 / 830,8 |
| Prefill, `load-mode = mmap` (fallback) | 750,4 / 813,3 / 779,9 / 765,0 tok/s | 745,5 / 813,1 / 780,1 / 764,0 |
| Decode (256-token window @20k / 65k / 111k / 127k) | **40,8 / 39,3 / 37,5 / 36,9** tok/s | 31,9–33,6 |
| Decode (512-token window @114,8k) | 37,2 tok/s | — |
| Peak VRAM | **5624 MiB** | 5624 MiB |
| `VmLck` / `Unevictable` | 14,78 GiB | 14,78 GiB |
| `VmRSS` | 16,0–17,5 GiB | 16,33 GiB |
| `MemAvailable` at peak (lxcfs view, 30 GB host) | **12,5–14,4 GiB** | 22,8 GiB (40 GB host) |
| Needle retrieval @92k / @125k | correct passphrase, 856,6 / 844,5 tok/s prefill | correct @93k, 867,8 tok/s |

Prod decode is **~15% faster** than the dev box (36,9–40,8 vs 31,9–33,6 tok/s) with identical flags — the prod LXC's 4 vCPUs are pinned to physical cores 0/4/8/11 instead of sharing cores 4 and 5 with neighbour VMs. Prefill matches dev within ±1%.

The 30 GB caveat on `mlock` was measured, not assumed: `/proc/meminfo` inside the LXC is an **lxcfs** view (`MemTotal: 31457280 kB`), and the 14,78 GiB pin is paid on the host. The container cgroup holds only **7,2 GiB of anon** — the rest of the RSS is the engram **page cache (30 GiB `file`)**, which is reclaimable, so there is no swap device on this host and `memory.events` shows `max/oom = 0`. Headroom ≈12,5 GiB matches the "~30 GB: works, but tight" row above. **`-ub 1920` was screened here and rejected**: the model log projects `needs on CUDA0: 6498–6632 MiB` vs 5692 MiB free (short by ~1,3 GiB) and peak stays 5616 MiB for +0,4% prefill — inside noise, so prod keeps `-ub 1792`.

Needle retrieval at 13K / 38K / 92,5K tokens all returned the correct value (re-verified at 93k after the tuning: prompt 93 072 tok @ 867,8 tok/s, answer correct). With `moe-cache-mib=2048` the model does not even load at 128K/q8_0 (466 MiB compute buffer allocation fails); `1536` loads but OOMs during a long prefill. `3072` is only valid for the 16K/`q4_0` configuration.

> The engram shard in `UD-IQ3_S` is **byte-identical** to the one in `UD-Q4_K_XL` (HF LFS OID `419b9385…`, 11 520 258 240 B). On a disk-constrained dev box you can download only shard 1 (18 288 935 008 B, SHA256 `f90fbe8b…`) and symlink shard 2 to the existing Q4_K_XL file. The installer downloads both shards by default.

### Why base Qwen3.6 was retired (A/B, 2026-12-13)

Three rounds on `.38` (RTX A2000 6 GB), identical prompts through the router:

- **10-task knowledge suite:** correctness was a tie, but Qwen4 averaged 14.9 s and 506 tokens per task vs 23.8 s / 605 tokens for Qwen3.6 (`finish=stop` 9/10 vs 8/10).
- **Coding (3 functions, automatically executed tests):** 3/3 PASS for both. **Polish language:** tie. **32K/64K needle:** both correct; Qwen3.6 had faster prefill (939/744 vs 610/594 tok/s) — its only clear margin.
- **Hard questions with thinking enabled:** Qwen4 produced a clean final answer in 3/6 cases, Qwen3.6 in 2/6 (in the rest, the whole budget went to `reasoning_content`, so the client never saw an answer).

Qwen3.6 also required the non-obvious `chat_template_kwargs: {"enable_thinking": false}` (`"reasoning": false` alone was not enough), plus a separate image and weight set. Its only real advantage was prefill speed; the cost was longer answers, less reliable answer delivery on hard tasks, and an extra image/weight set to maintain.

**What was removed (2026-12-13/14):**

- presets `qwen-q4` and `qwen-q5` from [`configs/router.ini`](configs/router.ini) — the router now has only `qwen4-iq3s`,
- `configs/qwen3.6-35ba3b-mtp-unsloth.env` and `configs/qwen3.6-35ba3b-mtp-unsloth-q5.env` → `configs/archive/`,
- the `qwen` and `qwen-q5` profiles from `install-llama.sh` and `llama.sh` (provisioning and CLI),
- 22.6 GB of Qwen3.6 weights from dev `.38` (freed ~21 GB of disk).

**What stayed:** specialized variants built on the same architecture but with different models — `qwen3.6-35ba3b-abliterated-mtp-q5k.env`, `-q6k.env`, `tiel-coder-35b-a3b-mtp-q5k-xl.env`, `cyber-tiel-coder-35b-mtp-q5-k-xl.env`. These are not plain Qwen3.6 and serve distinct purposes (coding, uncensored model).

Raw results from all three A/B rounds: `/tmp/ab-qwen4-vs-qwen36.json`, `/tmp/ab-round2.json`, `/tmp/ab-hard2.json` on `.38`; details in [`AGENTS.md`](AGENTS.md).

### Router mode (default)

`install-llama.sh` now starts the router by default; the single-model docker-compose stack is the fallback. The router is a single `llama-server` without a fixed model, with presets from [`configs/router.ini`](configs/router.ini):

```bash
# Start / resume the router (idempotent)
bash deploy/start-router.sh

# Optional systemd unit (auto-start on reboot)
bash deploy/install-llama.sh qwen4 --with-systemd

# List presets and switch models without a Docker restart
curl -s localhost:8089/models
curl -s localhost:8089/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-iq3s","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
# or explicitly: POST /models/load  {"model":"qwen4-iq3s"}
```

Preset: `qwen4-iq3s` (128K, requires the b13186/sm\_86 image). Base Qwen3.6 presets were removed on 2026-12-13. Only **one model fits in 6 GB** (`--models-max 1`), so the router unloads the previous preset before loading another. It is started with `--models-memory-margin 512` and `--metrics`.

| Env override | Default | Purpose |
|---|---|---|
| `LLAMA_IMAGE` | `ghcr.io/noxgle/llama-server:stable-b12167-v1` | `qwen4` installs select `:qwen4-b13186-v1` instead |
| `LLAMA_DIR` | repo root | install directory |
| `LLAMA_PORT` | `8089` | port |
| `LLAMA_ROUTER_CONTAINER` | `llama-router` | container name |
| `LLAMA_MODELS_MAX` | `1` | resident presets (6 GB) |
| `LLAMA_MODELS_DIR` | `$LLAMA_DIR/models` | host directory mounted at `/models` |
| `LLAMA_PRESET` | `$LLAMA_DIR/configs/router.ini` | preset file |

> **Fallback:** stop the router (`docker rm -f llama-router`) and use `cp configs/<name>.env .env && docker compose down && docker compose up -d`. `llama.sh start router` is kept as an alias to `deploy/start-router.sh`.
>
> **Known limitation:** a known VRAM leak on model swaps on 6 GB may require `docker restart llama-router`; keep `--models-max 1` and one active model.

---

## Gemma 4 E2B Vision (fast image detection)

Gemma 4 E2B (5.1B total / 2.3B active) is a lightweight multimodal model configured for **low-latency image detection loops** — ideal for camera → describe → camera → describe workflows.

### Available configs

| Config | Use case | Cycle latency | Details |
|--------|----------|:-------------:|---------|
| `configs/gemma4-e2b-q4-k-m-mtp.env` | General vision + full 128K context | ~610 ms | IMAGE\_MAX\_TOKENS=256, BATCH=1024 |
| `configs/gemma4-e2b-q4-k-m-mtp-fast-v2.env` | **Fast camera loop** (recommended) | **~500 ms** | IMAGE\_MAX\_TOKENS=128, UBATCH=512, NO\_HOST, REASONING=off |

### Tuned for speed

Key parameters optimized for the fast camera loop:

- **`IMAGE_MAX_TOKENS=128`** — fewer tokens per image → faster encoding (∆ −100 ms/cycle)
- **`REASONING=off`** — no internal thinking tokens in output
- **`UBATCH=512`** — smaller GPU compute buffers, better fit for 6 GB VRAM
- **`NO_HOST=--no-host`** — bypasses host buffer, freeing VRAM for GPU
- **`POLL=0`** — CPU sleeps while waiting for GPU (no polling overhead)
- **`MTP`** with `SPEC_DRAFT_N_MAX=3` — speculative decoding with dense-model-optimized draft length

Throughput: **~85–95 tok/s** generation, **~200 ms** time-to-first-token (TTFT), **~500 ms** total per cycle.

### Usage

Send a camera frame as base64-encoded image via the OpenAI-compatible API:

```bash
curl -s http://localhost:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<BASE64_FRAME>"}},
      {"type": "text", "text": "Describe this image in 1 short sentence."}
    ]}],
    "max_tokens": 50
  }'
```

The model returns a concise description without reasoning tokens — optimized for sub-second cycle times.

---

## Operations

### `llama.sh` — model control script

Manage models via `docker run` (testing/development):

```bash
/opt/llama/llama.sh start qwen4      # Start Qwen4 35B-A3B IQ3_S (6 GB image)
/opt/llama/llama.sh start router     # Alias to deploy/start-router.sh (default mode)
/opt/llama/llama.sh start gemma4     # Switch to Gemma4 (stops previous)
/opt/llama/llama.sh status           # List running containers
/opt/llama/llama.sh stop             # Stop all llama containers
/opt/llama/llama.sh logs qwen        # Tail logs
/opt/llama/llama.sh pull             # Pull latest image from GHCR
```

> **Note:** `llama.sh` uses `--gpus all` which may cause degraded performance after reboot on Docker 26.1.5 (see [Troubleshooting](#troubleshooting)). For production, use `docker-compose.yml`.

### `sync.sh` — local ↔ server sync

```bash
./sync.sh push          # Local → server (excludes .env, .git/)
./sync.sh deploy        # Push + docker compose down && up
./sync.sh health        # HTTP 200 + VRAM + RAM
./sync.sh status        # Container + GPU processes
./sync.sh logs          # Tail remote logs
./sync.sh ssh           # Open SSH session
./sync.sh config        # Show remote .env
```

Target server: `root@192.168.200.38:/opt/llama`.

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Server health check |
| `/v1/chat/completions` | POST | OpenAI-compatible chat |
| `/models/load` | POST | Switch model (router mode only) |

```bash
# Quick throughput probe
curl -s http://localhost:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Write ~500 chars."}],"model":"qwen4-iq3s","max_tokens":500,"reasoning_effort":"off"}' \
  | jq '.timings.predicted_per_second'
```

### GPU Watchdog

Systemd timer (`llama-gpu-watchdog.timer`) checks every 2 minutes for CPU fallback (0 MiB VRAM, `ggml_cuda_init: failed`). Self-heals: restart container → if still CPU → restart Docker. Max 2 attempts, 30 min cooldown.

```bash
# Deploy on a new server
cp scripts/gpu-watchdog.sh /opt/llama/scripts/
cp deploy/systemd/llama-gpu-watchdog.{service,timer} /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now llama-gpu-watchdog.timer
```

---

## Project Structure

```
├── .github/workflows/build.yml   CI/CD build workflow
├── configs/                       Model config profiles (*.env)
│   ├── qwen4-35b-a3b-iq3s-6gb.env          (Qwen4 35B-A3B, 6 GB)
│   ├── gemma4-26b-q4-k-m-mtp.env            (Gemma4)
│   ├── gemma4-e2b-q4-k-m-mtp.env            (Gemma 4 E2B vision + MTP)
│   ├── gemma4-e2b-q4-k-m-mtp-fast-v2.env    (Gemma 4 E2B fast camera loop)
│   ├── gemma4-26b-q8_0-mtp.env              (deprecated)
│   ├── qwen3.6-*-abliterated-*.env          (specialized variants)
│   ├── tiel-coder-*.env / cyber-tiel-coder-*.env  (coding variants)
│   ├── archive/                             (retired Qwen3.6 Q4/Q5, 2026-12-13)
│   ├── router.ini                          (default router preset — Qwen4 only)
│   ├── router-preset.ini                   (legacy router presets)
│   └── router.env                          (legacy router config)
├── deploy/
│   ├── install-llama.sh           Single-command provisioning
│   ├── install-llama-dev.sh        Dev variant
│   ├── start-router.sh            Router mode (default) — single source of flags
│   └── systemd/                   Systemd units (router, watchdog, llama@)
├── scripts/                       GPU watchdog, benchmarks
│   ├── gpu-watchdog.sh
│   ├── benchmark-batch.sh
│   ├── benchmark-knowledge.sh
│   └── benchmark-guarded-remote.sh
├── bootstrap/fresh-proxmox/       Full Proxmox LXC bootstrap
├── Dockerfile                     llama-server build
├── docker-compose.yml             Production deployment
├── docker-compose.test.yml        Test/PR deployment
├── llama.sh                       docker run wrapper
├── sync.sh                        Remote sync tool
├── server_check.sh                Quick server diagnostic
└── AGENTS.md                      Operational reference (gotchas, configs)
```

---

## CI/CD

Build workflow: `.github/workflows/build.yml`

| Trigger | Tags |
|---|---|
| Push to `master` | `ghcr.io/noxgle/llama-server:latest`, `:sha-<commit>` |
| Tag `b*` or `stable-b<version>-v*` | `ghcr.io/noxgle/llama-server:<tag>` |
| Tag `qwen4-b<version>-v*` | `ghcr.io/noxgle/llama-server:qwen4-b<version>-v*` (b13186 + sm\_86) |

- Source: `ggml-org/llama.cpp.git` (`docker-compose.yml` / `llama.sh` default ref `b12167`; CI overrides with `LLAMA_REF` from tag or `workflow_dispatch`)
- Build flag: `-DGGML_CUDA_NCCL=OFF` (single GPU, no libnccl)
- `GGML_CUDA_ARCH` build-arg (optional): empty for legacy images, `86` for the Qwen4 tag (RTX A2000 / sm\_86). Can also be set via `workflow_dispatch.cuda_arch`.
- **`GGML_NATIVE`:** CI builds use `GGML_NATIVE=OFF` (universal binary). For host-optimized performance, run `install-llama.sh <profile> --build-local` — this sets `GGML_NATIVE=ON` (`-march=native`), measured **+18% tok/s** on Ryzen 5600X.
- Image is public — no authentication needed for pull
- Self-hosted runner (6-core): ~60–90 min build; GitHub-hosted: ~3–4 h

---

## Performance

### Current production configs (RTX A2000 6 GB, LXC 4 vCPU, 30 GB RAM)

| Config | Model | Gen speed | Prefill (45K) | VRAM | RAM |
|---|---|---|---:|---:|---:|
| Gemma4 Q4\_K\_M + MTP draft, q4\_0 KV | ~17 GB + 462 MB | **~27 tok/s** | — | 5.4 GiB | 15 GiB |
| Gemma 4 E2B Q4\_K\_M + vision + MTP, q8\_0 KV | 3.0 GB + 940 MB + 94 MB | **~85–95 tok/s** | — | 4.4 GiB | 8 GiB |
| Qwen4 35B-A3B IQ3\_S, 128K q8\_0 KV, cache 1024 | 17,0 GiB + 10,7 GiB engram | **36,9–40,8 tok/s** | 821–885 t/s | 5,62 GiB | 15,65 GiB cgroup / 12,5 GiB spare |

Key findings:
- **Prefill lever is `UBATCH`** (2026-12-15 re-tune): `-ub 512 → 1792` (with `-b 2 × -ub`) took prefill from ~380 to ~830–900 tok/s at 128K/q8_0, peak VRAM 5284 → 5624 MiB. `-ub 2048` OOMs. The old "larger batches shrink compute headroom" note was true only for `moe-cache-mib ≥ 1536`, not for batch size itself
- **UBATCH must ≈ BATCH** — `-ub 1792` left at `BATCH=1024` gave 698,8 tok/s vs 893,7 tok/s at `BATCH=3584`
- **`LOAD_MODE=mlock` is a free ~10% prefill gain** on a 40 GB host (model pinned in RAM instead of paged from disk); VRAM and decode unchanged, swap ~0
- **MTP n_max=1 is optimal** — +10% vs MTP off; each extra draft token triggers CPU-side MoE overhead
- Generation speed is memory-bandwidth-bound, essentially unaffected by batch size (30,7 → 32–33,6 tok/s across the whole matrix)
- Numbers above are from CI builds (`GGML_NATIVE=OFF`). Local builds with `--build-local` (`GGML_NATIVE=ON`) achieve **~33.9 tok/s** (+18%) on the same hardware.

> **Full benchmark data:** `benchmark/benchmark-batch.sh`, `benchmark/benchmark-knowledge.sh`, and `benchmark/benchmark-knowledge-compare.md`.
>
> **Release gates (run these before trusting a config change):**
> ```bash
> HOST=root@192.168.200.19 MODEL=qwen4-iq3s python3 benchmark/benchmark-prod-gates.sh
> # CONTEXTS=20000,65000,110000,126000 NEEDLES=92000,125000 GEN_TOKENS=256 python3 benchmark/benchmark-prod-gates.sh
> ```
> Prefill/decode windows at 20k–126k plus needle retrieval at 92k/125k, with VRAM, `MemAvailable`,
> `Unevictable` and `VmLck` printed at every stage. Exit 0 = prefill ≥350 t/s, decode ≥30 t/s and both
> needles correct. Last run on prod `.19` (2026-12-15): **ALL GATES PASS** — prefill 827,9–903,1 t/s,
> decode 37,0–41,9 t/s, 5644 MiB VRAM, 12,4–12,9 GiB `MemAvailable`.

---

## Troubleshooting

### `--gpus all` → 1.5 tok/s after reboot (Docker 26.1.5)

The `--gpus all` flag (used by `llama.sh`) does not fully initialize the GPU runtime after boot on Docker 26.1.5. **Use `docker-compose.yml`** which uses `deploy.resources.reservations.devices` — verified 31.8 tok/s immediately after reboot.

### `.env` changes ignored

`docker compose restart` does **not** re-read `.env`. Always `docker compose down && docker compose up -d`.

### HF download bug (`get_hf_plan`)

Unsloth re-uploaded its GGUF repos as "Dynamic 2.0" (2026-08): the `UD-*` refs disappeared, so **pin by commit SHA**. The HF downloader (`get_hf_plan`) does not recurse into subdirectories (e.g. `MTP/`) — use local files with `MODEL_FLAG=-m` / `DRAFT_FLAG=-md`. `install-llama.sh qwen4` downloads both Qwen4 shards directly from a pinned revision into `models/qwen4/`, so Qwen4 is unaffected; the issue mainly hits Gemma 4 MTP draft heads.

### Symlinks must use container paths

Symlink targets must be **inside the container** (`/root/.cache/huggingface/hub/...`), not on the host. The HF cache volume mounts at `/root/.cache/huggingface`.

### Stale CUDA contexts

After crash-looping containers, stale `llama-server` processes may hold VRAM with no process visible in `nvidia-smi`. Fix:
```bash
fuser -v /dev/nvidia*   # Find PIDs
kill -9 <PID>           # Free VRAM
```

### Empty Qwen response

Qwen4: use top-level `"reasoning_effort": "off"` (or `"low"`) in the request — putting `reasoning_effort` inside `chat_template_kwargs` returns HTTP 500 (`Conflicting thinking settings`). The archived Qwen3.6 configs additionally needed `chat_template_kwargs: {"enable_thinking": false}`: plain `"reasoning": false` was not enough and made the model spend its whole token budget on visible thinking. Always leave enough `max_tokens` for the final answer.

### Qwen4: `no kernel image is available for execution on the device`

The normal image is built with sm\_89/sm\_120 CUDA kernels and cannot run on an RTX A2000 (sm\_86). Use `ghcr.io/noxgle/llama-server:qwen4-b13186-v1` (built with `GGML_CUDA_ARCH=86`) for Qwen4.

### Qwen4: `mlock` pins ~15 GiB of host RAM

`load-mode = mlock` is what buys the extra ~10% prefill, and it is paid entirely in host RAM: `VmLck`/`Unevictable` measured at **14,78 GiB** on the active `qwen4-iq3s` preset, with `MemAvailable` dropping from ~38,9 GiB (`mmap`) to ~22,8 GiB at peak load on the 40 GB dev box. On prod `.19` (30 GB LXC) the same preset pins the same 14,78 GiB and leaves **12,5–14,4 GiB** available with `memory.events` all zero and no swap device — safe but tight; on anything under ~24 GB it is not.

In an LXC with **lxcfs**, `/proc/meminfo` is a container view: `MemTotal` equals the LXC limit, `Unevictable` shows the pin, but the host's real pressure is only visible in the container cgroup — `grep -E "^anon|^file" /sys/fs/cgroup/memory.stat`. Most of the `llama-server` RSS is the engram **page cache** (`file`), which the kernel reclaims under pressure; only `anon` + the pinned pages are hard cost. Compare `grep VmLck /proc/<pid>/status` with `docker stats` before deciding.

Before enabling `mlock` on another host, read the [Host RAM budget](#host-ram-budget-of-the-active-config-measured-2026-12-15-dev-38-40-gb-host) table — if the box cannot keep a few GiB spare after the pin, set `load-mode = mmap` in `configs/router.ini` and accept 745–813 tok/s instead (measured on prod `.19`: 750–813 tok/s).

### Qwen4: OOM at 128K context

At `CTX=131072` with `q8_0` KV, `moe-cache-mib=2048` fails at load (466 MiB compute buffer) and `1536` OOMs during long prefills. Keep `1024` (~5304 MiB VRAM). Use `moe-cache-mib=3072` only with 16K/`q4_0`. Both Qwen4 shards must be present; if you use the symlink shortcut, the link target must be named `Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf` so the split manifest resolves.

> **More operational details:** [`AGENTS.md`](AGENTS.md) — deployment gotchas, recovery procedures, config conventions.

---

## Known issues

| Issue | Status / workaround |
|---|---|
| **One model at a time on 6 GB** | Router uses `--models-max 1`; switching presets can leak VRAM — `docker restart llama-router` if needed. |
| **Qwen4 OOM at 128K with `moe-cache-mib ≥ 1536`** | Keep `1024` (~5304 MiB VRAM). `2048` fails at load, `1536` OOMs on long prefills. `3072` is valid only with 16K/`q4_0`. |
| **`mlock` pins ~15 GiB host RAM** | `VmLck` 14,78 GiB on the active Qwen4 preset. Safe at ≥40 GB host RAM, tight at 30 GB, **avoid below ~24 GB** — use `load-mode = mmap` there (~10% slower prefill, reclaimable cache). |
| **sm\_86 requirement** | The normal CI image has sm\_89/sm\_120 kernels; Qwen4 needs `ghcr.io/noxgle/llama-server:qwen4-b13186-v1` (`GGML_CUDA_ARCH=86`). |
| **Gemma4 Q8\_K\_XL** | RAM-constrained (~27/30 GB) — deprecated, use Q4. |

Details and historical notes live in [`AGENTS.md`](AGENTS.md).

---

## License

MIT — see [LICENSE](LICENSE).
