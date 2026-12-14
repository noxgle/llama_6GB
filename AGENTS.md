# AGENTS.md

## Scope

| Role | Host | GPU | Purpose |
|------|------|:---:|---------|
| **Dev** | `root@192.168.200.38:/opt/llama` | RTX A2000 6 GB | Qwen4 router (default mode), compilation, benchmarking |
| **Prod** | `root@192.168.200.19:/opt/llama` | RTX A2000 6 GB | Legacy workloads: Qwen3.6 Q5 / Tiel-Coder (historical sections below) |

`.20` and `.21` are no longer active hosts; details about them remain only in the historical sections below.

SOTs: `llama.sh`, `configs/*.env`, `configs/router.ini`, `deploy/install-llama.sh`, `deploy/start-router.sh`, `deploy/systemd/llama-router.service`, `.github/workflows/build.yml`, `docker-compose.yml`.

## Deployment gotchas (read before touching servers)

### `--gpus all` → 1.5 tok/s after reboot (Docker 26.1.5)
**Never use `--gpus all`**. Use `deploy.resources.reservations.devices` (`docker-compose.yml` + `.env`) or `--runtime=nvidia` for `docker run` (llama.sh, benchmark scripts — fixed 2026-08-01). After boot, `--gpus all` triggers CPU-serialized CUDA JIT on first inference (1.5 vs 32 tok/s). Verified: docker-compose method gives 31.8 tok/s immediately. No systemd/nvidia-persistenced needed.

### `.env` changes require down+up, not restart
`docker compose restart` does NOT re-read `.env`. Always `docker compose down && docker compose up -d`.

### `.env` is never synced
In `.gitignore` and excluded by `sync.sh push`. Changing `configs/*.env` locally has no effect; on server: `cp configs/<name>.env .env && docker compose down && docker compose up -d`.

### HF download bug (get_hf_plan)
Unsloth re-uploaded its GGUF repos as "Dynamic 2.0" (2026-08): the `UD-*` refs disappeared, so **pin by commit SHA**. The HF downloader (`get_hf_plan`) does not recurse into subdirectories (e.g. `MTP/`) — use local files with `MODEL_FLAG=-m` / `DRAFT_FLAG=-md`. `install-llama.sh qwen4` downloads both Qwen4 shards directly from a pinned revision into `models/qwen4/`, so Qwen4 is unaffected; the issue mainly hits Gemma 4 MTP draft heads.

### Symlinks must use container paths, not host paths
Symlink targets must be **inside the container** (`/root/.cache/huggingface/hub/...`), not on the host (`/var/lib/docker/volumes/...`). The HF cache volume mounts at `/root/.cache/huggingface`. Verify with:
```bash
docker run --rm -v /opt/llama/models:/models -v llama_hf-cache:/root/.cache/huggingface \
  --entrypoint bash ghcr.io/noxgle/llama-server:stable-b12167-v1 \
  -c "head -c 4 /models/model.gguf | od -A x -t x1z"
```

### `deploy/install-llama.sh` — review required
This file is a critical provisioning script shared across deployments. Ad-hoc edits for config tweaks or local experiments are forbidden. **Exception (2026-12-13):** the Qwen4/router changes were explicitly approved by the user and committed (model profile `qwen4`, router default, `--with-systemd`). Further changes still require explicit review and approval.

## Historical: Qwen3.6 Q4_K_M (retired 2026-12-13)
Retired after the A/B below; config moved to `configs/archive/`. Kept for context only — do not deploy from this section.
- **Config:** `configs/archive/qwen3.6-35ba3b-mtp-unsloth.env`
- **Model:** `unsloth/Qwen3.6-35B-A3B-MTP-GGUF:5bc3e23` (HF, pinned commit — Dynamic 2.0, 22.7 GB; unsloth removed the `UD-Q4_K_M` ref on 2026-08, new filename `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`)
- **Key values:** `CTX=143360` | `NGLAYERS=999` | `BATCH=3072`/`UBATCH=1536` | `CACHE_RAM=4096` | `CACHE_REUSE=256` | `CTX_CHECKPOINTS=10` | `CACHE_TYPE_K/V=q8_0` | `SPEC_TYPE=draft-mtp` | `SPEC_DRAFT_N_MAX=1` | `SLOT_SAVE_PATH=/slots`
- **llama.cpp:** commit `b10068` (master, 2026-06-29 — beyond b9770). Previous build: `8c146a8`. b10213 tested 2026-08-01 but **deferred** — see "b10213 status" below.
- **Baseline throughput:** ~33.6 tok/s (knowledge suite, 10/10 A, 24K tok, 13.2 min), ~32.8 tok/s (long), prefill 507 t/s @ 85.8K prompt

## Qwen4 35B-A3B on RTX A2000 6 GB (added 2026-12-13)

- **Image:** CI tag `qwen4-b13186-v1` → `ghcr.io/noxgle/llama-server:qwen4-b13186-v1` (llama.cpp b13186, `GGML_CUDA_ARCH=86` / sm_86, `GGML_NATIVE=OFF`). `Dockerfile` has an optional `GGML_CUDA_ARCH` build-arg; `build.yml` has `workflow_dispatch.cuda_arch` (default `86`) and extracts `b[0-9]+` from any tag. Legacy images are unchanged (no arch override).
- **Why a separate tag:** b12167 has no Qwen4 support; the `llama_16GB` CI image is sm_120-only and fails on A2000 with `no kernel image is available`. Production defaults stay on b12167, so no vision/Qwen3.6 regression testing is needed.
- **Model:** `unsloth/Qwen4-35B-A3B-GGUF` @ `3260a77d6f04ad2a5b227b1915b6a1d148140fad`, `UD-IQ3_S`, two shards — shard 1 = 18 288 935 008 B (SHA256 `f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b`), shard 2 = 11 520 258 240 B engram (HF LFS OID `419b9385…`, byte-identical to the Q4_K_XL engram). `install-llama.sh qwen4` downloads and verifies both; on disk-constrained `.38` shard 2 is a symlink to the existing Q4_K_XL shard.
- **Config:** `configs/qwen4-35b-a3b-iq3s-6gb.env` — `CTX=131072`, `q8_0`/`q8_0` KV, `LOAD_MODE=mmap`, `LAZY_MODE=on`, `OT_VALUE='per_layer_token_embd=CPU,exps=CPU'`, `MOE_CACHE_MIB=1024`, `MOE_CACHE_CPU_SHARE=0.95`, `BATCH=1024`/`UBATCH=512`, MTP off.
- **Wrapper flags:** `docker-compose.yml` / `llama.sh` added `LOAD_MODE`, `LAZY_FLAG`+`LAZY_MODE`, `OT_VALUE` (falls back to `CPUMOE`), `MOE_CACHE_FLAG`+`MOE_CACHE_MIB`, `MOE_CACHE_CPU_SHARE_FLAG`+`MOE_CACHE_CPU_SHARE`. Empty values are filtered by the entrypoint; verified all 13 legacy configs still render `-ot exps=CPU` with no MoE flags. `llama.sh start qwen4` selects the qwen4 image unless `LLAMA_IMAGE` is explicitly set.
- **Measured on dev `.38` (RTX A2000 6 GB, 4 vCPU, 40 GB RAM):**
  - 16K/`q4_0` cache sweep: 256 → 32.4 tok/s @ 2680 MiB; 512 → 34.7 @ 2936; 1024 → 38.6 @ 3448; 2048 → 41.2 @ 4472; 3072 → 43.3 @ 5498; 4096 fails to load.
  - 128K/`q8_0`: `moe-cache-mib=2048` OOM at load (466 MiB compute buffer), `1536` loads but OOMs on a long prefill, `1280` works with no speed gain → **1024 chosen**: ~32 tok/s gen, ~590 tok/s prefill, 5304 MiB VRAM (834 MiB headroom). Needle retrieval at 13K / 38K / 92.5K passed.
- **Gotchas:** `--fit off` is intentional (fail loudly, never shrink context silently); do NOT add these MoE flags to dense models in general (archived Qwen3.6, Gemma 4 E2B have no routed experts); both shards are required unless the symlink is verified by size + SHA/OID; do not apply the `llama_16GB` router.ini (sm_120 image) to this host. Backups on `.38`: `configs/router.ini.bak-128k`, `deploy/start-router.sh.bak.*`.

## Base Qwen3.6 retired after A/B (2026-12-13/14)

Three-round A/B on dev `.38` (RTX A2000 6 GB), identical prompts through the router. Raw JSON: `/tmp/ab-qwen4-vs-qwen36.json`, `/tmp/ab-round2.json`, `/tmp/ab-hard.json`, `/tmp/ab-hard2.json`.

- **Round 1 (10 knowledge tasks, thinking off correctly):** correctness was a tie; Qwen4 14.9 s / 506 tokens per task, 9/10 `finish=stop`; Qwen3.6 23.8 s / 605 tokens, 8/10 `finish=stop`.
- **Round 2:** coding 3/3 PASS both; Polish tie; needle 32K/64K both correct (Qwen3.6 prefill 939/744 vs Qwen4 610/594 tok/s — its only clear margin); thinking on hard task: Qwen4 clean 585-token answer, Qwen3.6 leaked thinking into `content` and hit the limit.
- **Round 3 (6 hard questions, thinking on, 3072 tokens):** Qwen4 delivered a final `content` answer in 3/6 (math proof, knights, Monty Hall), Qwen3.6 in 2/6 (math proof, Rayleigh scattering). Several Qwen3.6 responses put everything into `reasoning_content`, so clients saw no answer.
- **Config gotchas:** Qwen3.6 needs `chat_template_kwargs: {"enable_thinking": false}` — plain `reasoning: false` is NOT enough. Qwen4 needs top-level `reasoning_effort: "off"`; putting it in `chat_template_kwargs` returns HTTP 500 (`Conflicting thinking settings`).
- **Decision:** base Qwen3.6 Q4/Q5 presets removed from `configs/router.ini`; their `.env` files moved to `configs/archive/`; `install-llama.sh` / `llama.sh` no longer offer `qwen` or `qwen-q5`; 22.6 GB Qwen3.6 weights removed from `.38`. Specialized descendants (abliterated Q5/Q6, Tiel-Coder, Cyber-Tiel-Coder) remain active configs.

## Stable b12167 line (2026-11-06) — CURRENT for legacy profiles; Qwen4 uses `qwen4-b13186-v1`

The Q5 rollout details below are historical: `.19` is the remaining production host, but `qwen-q5` is no longer offered by this repo (config in `configs/archive/`).
- **Stable refs:** branch `stable/2026-11-06`, tag `stable-b12167-v1`; CI builds `:stable-b12167-v1` from the b-tag embedded in the stable tag (`LLAMA_NATIVE=OFF` — backup/rollback image only).
- **Why this build:** first line after b11096 with the Gemma4 graph optimizations (#31356, huge E2B/E4B prefill gain) and the Gemma4 image-resize fix (#30922), plus ref-counted checkpoints (#30137), quantized-KV state fixes (#30541) and MTP conv snapshots (#31660). **No CLI flags removed** between b11096 and b12167.
- **Dev test 2026-11-06 (.38, `:b12167-native`, same-day A/B vs `:b11096-native`):**
  - knowledge suite 10/10 A: **31.7 tok/s vs 31.3** (+1.3%). The historical 34.4 figure is **not** a valid baseline — re-running b11096 the same day gives 31.3 (host drift).
  - server prefill (`cache_prompt=false`): **746 / 724 / 619 t/s** at 4.5K / 18K / 64K vs 631 / 614 / 541 on b11096 (**+18% / +18% / +14.5%**).
  - MTP sweep: n1 optimal **+7.8% vs off**; n2 +1.2% — ordering unchanged. `n_max>=3` still OOM-unsafe at CTX=143360 on 6 GB.
  - soak 40 requests × ~4.5K prompt: anon 2475→3461 MiB once, then flat; gen stable 32.5–33.1 t/s → **no #31392 leak** in this config.
  - vision E2B: **114.4 tok/s gen, TTFT 76–90 ms**, 3029 MiB (b11096: 117.7 tok/s / 167 ms — gen within noise, TTFT ~−50%).
- **Rollout (2026-11-06, done):** prod `.19` runs `:b12167-native` (local `GGML_NATIVE=ON` build, transferred dev→`.19` via `docker save | docker load`, image ID `51a50915265b`, ~3.9 GB disk delta) with the Q5 config: `CTX=122880`, `CACHE_RAM=8192`, `CTX_CHECKPOINTS=10`, `REASONING_BUDGET=8192`, `SPEC_DRAFT_N_MAX=1`, `MODEL=/models/qwen-q5-k-m.gguf`. Q5 knowledge suite: 10/10 `finish=stop`, **30.8 tok/s** (vs 30.7 on b11096), draft 89.7%, **0 `sched_graph_realloc`**; runtime 5343 MiB VRAM / 26.7 GiB RAM. Drop-in `/etc/systemd/system/llama@qwen-q5.service.d/image.conf` pins the image; backups `/root/qwen-q5-config-orig-20261106.env` and `/root/image.conf.bak.20261106`. Prod disk 9.1 GB free. **`.19` now runs the current `llama.sh`** (md5 `6cd54cf…`): `start` stops our own container before the port check (boot-safe — Docker recreates it from `--restart unless-stopped` first) and waits for `/health`; drop-in `timeout.conf` sets `TimeoutStartSec=300` because the 27 GB Q5 loads in ~80–120 s. Reboot test 2026-11-06 passed: unit `active`, health 200 after ~80 s, VRAM 5293 MiB. **Post-reboot Q5 suite: 10/10 `stop`, 29.5 tok/s** (31,039 tok, 18.0 min, draft 89.4%) vs 30.8 pre-reboot — same server flags; GPU stays in P2 (SM 1200 MHz, mem 5701 MHz of max 6001), `-lgc`/`-lmc` are accepted in the LXC but do not move the mem clock, so the ~4% delta is treated as environment (accepted 2026-11-06). Rollback: `:b11096` and `:b11096-native` are the same image `2acc46af93b0`. CI `:stable-b12167-v1` built OK (2026-11-06, `LLAMA_REF=b12167`, digest `sha256:44d29800…`) → `llama.sh` and `docker-compose.yml` defaults now point at `:stable-b12167-v1`; use `:b12167-native` on dev `.38` when local native speed matters.
- **Known open items:** #31302 (MTP+mmproj graph reallocation after an image) and #31392 (draft-mtp RSS growth) are still open upstream; #31392 did not reproduce in our soak.

## Stable b11096 line (2026-10-06) — SUPERSEDED by b12167 (2026-11-06)
- **Stable refs:** branch `stable/2026-10-01`, tag `stable-b11096-v1`; CI built `LLAMA_REF=b11096` → GHCR `:stable-b11096-v1` (`LLAMA_NATIVE=OFF`, backup/rollback image only).
- **Production Q5 (.19) runs the LOCAL `GGML_NATIVE=ON` build** (`:b11096-native`, built on dev .38, transferred via tarball — NOT the CI image): knowledge suite 10/10 `finish=stop`, **30.7 tok/s** (+5.9% vs b10665's 29.0), draft ~91%. Runtime ~5.4 GiB VRAM. Reboot-tested 2× (systemd auto-start OK).
- **Q4 dev results (.38):** knowledge 10/10, 34.4 tok/s (+2.4% vs b10068); prefill ~535 t/s @ 60K; MTP ordering unchanged (n1 optimal, +8.4% vs off) **BUT n_max=4 OOM-crashes** (cublas alloc fail) at CTX=143360 on 6 GB — never use n≥3 there.
- **Vision E2B gate: PASS 117.7 tok/s** (≥110) — fixes the b10665/b10428 regression; b11096 replaces b10068 as the vision image.
- **Breaking vs b10665:** `--mlock` and `--no-mmap` are REMOVED (were deprecated) → migrated to `--load-mode mlock` in `docker-compose.yml` + `llama.sh`.
- **Prod management:** `.19` is driven by systemd `llama@qwen-q5` (NOT docker restart-policy — the unit runs `llama.sh start`). Drop-in `/etc/systemd/system/llama@qwen-q5.service.d/image.conf` pins `LLAMA_IMAGE=:b11096` (local native build); without it a reboot falls back to the `:stable-b11096-v1` default (CI build — works, ~2% slower). `start` only stops (not removes) other containers and waits for `/health`; `restart` touches only the target model.
- **Rollback:** only copy of previous prod image is the b10665 tarball on dev .38 (`/root/llama-server-b10665.tar`); GHCR has NO `b10665` tag (`:latest` is untested upstream master — NEVER deploy it). Prod disk stays tight (~13 GB free) — two full images do not fit.
- **Previous line:** b10665 refs (`stable/2026-09-05`, `stable-b10665-v1`) superseded; see "Stable b10665 line" below for history.

## Stable b10665 line (2026-09-05) — SUPERSEDED by b11096 (2026-10-06)
- **Stable refs:** branch `stable/2026-09-05`, tag `stable-b10665-v1`; CI extracts `b10665` from that stable tag, so the resulting GHCR image is built from the pinned llama.cpp ref rather than current `master`.
- **Production Q5 (.19):** local `GGML_NATIVE=ON` build, `ghcr.io/noxgle/llama-server:b10665`; `CTX=122880`, `CACHE_RAM=3072`, `CTX_CHECKPOINTS=8`, `REASONING_BUDGET=8192`, `SPEC_DRAFT_N_MAX=1`.
- **Q5 result:** knowledge suite 10/10, **29.0 tok/s** average, 84–96% draft acceptance. Runtime uses ~5.3 GiB VRAM and 24–27 GiB RAM on the 6 GB A2000 / 31 GiB LXC.
- **Scope limit:** b10665 remains unsuitable for Gemma 4 E2B vision: 97.8 tok/s vs b10068 control 114.3 tok/s (−14.4%). Keep b10068 available as the vision rollback image.
- **New warnings:** b10665 deprecates `--mlock` and `--no-mmap` in favor of `--load-mode`; existing flags remain functional.

### New flags added (2026-06-28)
- `--cache-ram 4096` — prompt cache in system RAM (4 GiB). Works with all configs.
- `--cache-reuse 256` — KV cache reuse window. **Ineffective for MTP/SWA contexts** (Qwen3.6, Gemma4) — logs `not supported by this context` / `forcing full prompt re-processing`. Flag is harmless, just ignored.
- `--chat-template-kwargs {"preserve_thinking": false}` — Qwen internal reasoning tokens hidden in API.
- `--threads-http 2` — HTTP server threads.

### llama.cpp b10213 status (tested 2026-08-01, then reverted)
b10213 was fully tested on dev .38 (local `GGML_NATIVE=ON` build) and then **reverted to b10068** — text workloads showed no regression (+0.6% knowledge: 33.8 tok/s, guarded short 33.8 / long 32.8, MTP sweep ordering unchanged, batch 85.8K prefill 507 t/s), **BUT Gemma 4 E2B vision regressed: −10% gen speed (102.9 vs 114.3 tok/s) and +28% TTFT (213 vs 167 ms)** vs b10068 (07-30 run). Vision is the deciding factor — revert. Re-test after upstream fixes; b10213 image stays cached on .38.

### llama.cpp b10428 status (tested 2026-08-14, then reverted — vision regression persists)
b10428 (master @ `885c5bbe8`, 215 commits after b10213, incl. #26802 CUDA graphs for quantized MoE) was fully tested on dev .38 and then **reverted to b10068**. Results:
- **Text: no regression.** Knowledge avg 33.8 tok/s (10/10 tasks, vs 33.6 baseline), guarded short 33.8–34.5 / long 32.8–33.3, batch 85.8K prefill 504 t/s (vs 507), CUDA graphs active (`graphs reused = N`).
- **MTP sweep: ordering unchanged.** n_max=1 still optimal: n1 32.42 (+4.8% vs off), n2 32.26 (+4.3%), off 30.94, n3 29.01 (−6.2%, same as b10068), n4 27.36 (−11.6%).
- **Vision E2B: FAIL.** Baseline gen **99.8 tok/s vs 114.6 control on b10068 same day/same script (−12.9%)**, TTFT 168 ms vs 167 (FIXED vs b10213's 213 ms, but gen speed still −13%). Threshold gen ≥110 tok/s not met → bump rejected (ADR-002). #26802 did NOT fix the E2B vision path (dense model, not MoE).
- Breaking changes from b10213 confirmed unchanged on b10428: empty argv rejection (entrypoint filter works), slot API `?action=save|restore` + `filename` body (old `/slots/{id}/save` → 404), `--mmproj` as separate flag+path.
- **`-hf repo:commit` failure is NOT a b10428 regression** — identical `common_download_get_hf_plan: no GGUF files found` on b10068 (known unsloth repo re-upload issue, see HF download bug above). Workaround `MODEL_FLAG=-m` + local file/symlink works on both.
- b10428 image stays cached on .38. Re-test after upstream fixes the E2B generation regression.

### b10213 breaking changes (worth knowing for the next bump)
- **Empty argv elements rejected** — `--hf-repo-draft ""`, `--no-mmproj ""` etc. now fail with `error: invalid argument:`. Compose workaround (b10068-compatible): entrypoint filters empty args; draft model via env `LLAMA_ARG_SPEC_DRAFT_MODEL` / `LLAMA_ARG_SPEC_DRAFT_HF_REPO`; mmproj as separate flag+path elements (`--mmproj` + path — the `--mmproj=/path` equals-form is ALSO rejected). See `docker-compose.yml` + commits `6ca93f4`, `45431b8`, `ff31f6b`.
- **Slot save/restore endpoint changed:** `POST /slots/{id}?action=save|restore` (query param), old `/slots/{id}/save` → 404. Filename is relative to `--slot-save-path`. Requires the flag to be set (else 404 `File Not Found`). Wired: `SLOT_SAVE_PATH=/slots` in config → `llama.sh` passes `--slot-save-path`.
- **Slot save/restore is SLOWER than RAM prompt cache** on this setup: restore from 100 MB disk file + reprocess ≈ 5.0–5.3 s prefill vs 1.1 s with `cache_prompt=true` + `--cache-ram 4096`. Feature works but is not beneficial here.

### docker run on Docker 26 — use `--runtime=nvidia`, NOT `--gpus all`
`llama.sh` and `benchmark/benchmark-draft-mtp.sh` now use `--runtime=nvidia` (+ `NVIDIA_VISIBLE_DEVICES=all`) — `--gpus all` alone doesn't mount `libcuda.so.1` and triggers the post-reboot CPU-JIT gotcha. `llama.sh` defaults to `:stable-b12167-v1`; override per invocation (`LLAMA_IMAGE=... ./llama.sh start qwen4`, historical prod `.19` pinned `:b12167-native` via a systemd drop-in). `:latest` prints a warning (untested master).

### Batch tuning (RTX A2000 6 GB) — historical values for Qwen3.6
`UBATCH` must ≈ `BATCH` (1024/256 was −39%). For dense Qwen3.6 the optimum was **BATCH=3072, UBATCH=1536** (+88% prefill, −35% total time, ~86% VRAM); 4096/2048 worked at 93% VRAM but 5120/2560 OOMed. **Qwen4 uses `BATCH=1024`/`UBATCH=512`** — larger batches eat the VRAM needed for the MoE cache at 128K.

### MTP n_max tuning — historical values for Qwen3.6
For the archived Qwen3.6 configs, `SPEC_DRAFT_N_MAX=1` was optimal (vs n_max=2: +2%, vs n_max=3: −6%, vs MTP off: +10%); each extra draft token triggers CPU MoE computation. **Qwen4 keeps `SPEC_TYPE=none`** — its embedded MTP head was slower here.

## Operational commands
```bash
# Quick throughput probe on any server
ssh root@192.168.200.38 'curl -s http://localhost:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Write ~500 chars.\"}],\"model\":\"qwen4-iq3s\",\"max_tokens\":500,\"reasoning_effort\":\"off\"}"' \
  | jq '.timings.predicted_per_second'

# Guarded benchmark (fails on CPU fallback)
HOST=root@192.168.200.38 PROJECT_DIR=/opt/llama bash benchmark/benchmark-guarded-remote.sh

# Guarded health
curl -s http://192.168.200.38:8089/health

# Sync + restart (sync.sh)
./sync.sh push          # sync local → server (excludes .env)
./sync.sh deploy        # push + docker compose down && up -d
./sync.sh health        # HTTP 200 + VRAM + RAM
./sync.sh status        # container + GPU processes
```

## Production scripts

### `docker-compose.yml` (recommended)
- `restart: unless-stopped` for auto-recovery.
- GPU via `deploy.resources.reservations.devices` (not `--gpus all`).
- Reads `.env` — copy from `configs/<name>.env` then `down && up -d`.

### `llama.sh` (docker run wrapper, testing only)
**OK on Docker 26** since 2026-08-01 — uses `--runtime=nvidia` (+ `NVIDIA_VISIBLE_DEVICES=all`), not `--gpus all`. Image override: `LLAMA_IMAGE=ghcr.io/noxgle/llama-server:b12167-native`. Mounts `/opt/llama/slots → /slots` for slot save/restore; passes `--slot-save-path` when `SLOT_SAVE_PATH` is set in config. `start` stops our own container **before** the port check (boot-safe: Docker recreates it from `--restart unless-stopped` before systemd runs ExecStart), then waits for `/health` (fails loudly on timeout) and only removes the target container (others are stopped, not deleted); when used from systemd `Type=oneshot`, set `TimeoutStartSec>=300` for 27 GB models. Memory flags adapt to the image version (`--load-mode mlock` except known-old b-tags, which get `--mlock`/`--no-mmap`); `status` shows image versions.
```bash
/opt/llama/llama.sh start qwen4      # reads configs/qwen4-35b-a3b-iq3s-6gb.env
/opt/llama/llama.sh start router     # alias to deploy/start-router.sh (default mode)
/opt/llama/llama.sh start gemma4     # reads configs/gemma4-26b-q4-k-m-mtp.env
/opt/llama/llama.sh stop             # kills all llama containers
/opt/llama/llama.sh status           # list running
```

### Router mode (default since 2026-12-13)

`deploy/start-router.sh` is the single source of router flags (mirrors `llama_16GB`): `--models-preset /router.ini --models-max 1 --models-memory-margin 512 --host ... --alias router --jinja --threads-http 2 --fit off --metrics`. **No global `--load-mode`** — each preset sets its own (Qwen4 uses `mmap`). `install-llama.sh` starts the router by default; single-model compose is the fallback. `llama.sh start router` is a compatibility alias delegating to the script.

Presets live in `configs/router.ini` (**only `qwen4-iq3s`** since 2026-12-13); `configs/router-preset.ini` is legacy. Env overrides: `LLAMA_IMAGE`, `LLAMA_DIR`, `LLAMA_PORT`, `LLAMA_ROUTER_CONTAINER`, `LLAMA_MODELS_MAX`, `LLAMA_MODELS_DIR`, `LLAMA_PRESET`. For Qwen4 use `LLAMA_IMAGE=ghcr.io/noxgle/llama-server:qwen4-b13186-v1` and `LLAMA_MODELS_DIR` pointing at the directory containing `models/qwen4/`.

`--with-systemd` installs `deploy/systemd/llama-router.service` (Type=oneshot, `Conflicts=llama@.service`, image captured at install time). On 6 GB keep `--models-max 1`; a VRAM leak on model swaps may require `docker restart llama-router`.

## Build
- Source: `ggml-org/llama.cpp.git`, pinned by `LLAMA_REF` (`docker-compose.yml` / `llama.sh` default `b12167`; Dockerfile `ARG` still has legacy `b10665`; Qwen4 tag builds `b13186`).
- `-DGGML_CUDA_NCCL=OFF` — single GPU, no libnccl.so.2 dependency.
- **Images:** `ghcr.io/noxgle/llama-server:stable-b12167-v1` (legacy profiles, public) and `ghcr.io/noxgle/llama-server:qwen4-b13186-v1` (Qwen4, `GGML_CUDA_ARCH=86`). The historical native `.19` build used `GGML_NATIVE=ON`; GHCR images use `OFF`.
- CI/CD: `.github/workflows/build.yml` — push to `master` or tag `b*` / `stable*` / `qwen4-*` (`qwen4-b13186-v1` builds b13186 with `GGML_CUDA_ARCH=86`). A stable tag such as `stable-b12167-v1` builds its embedded b-tag. Self-hosted runner via `SELF_HOSTED_RUNNER=self-hosted` repo variable.
- **Build flags:** Dockerfile uses `ARG LLAMA_NATIVE=OFF` (configurable). CI pulls pre-built image (LLAMA_NATIVE=OFF, no AVX2 in generated code, relies on GGML runtime dispatch). `install-llama.sh --build-local` passes `LLAMA_NATIVE=ON` → `-march=native` on target CPU. **Do NOT use `-DCMAKE_CXX_FLAGS="-march=x86-64-v3"`** — causes SIGILL on Ryzen 5600X despite CPU feature support (root cause unclear).
- Do not modify `Dockerfile` unless explicitly asked.

## Provisioning gotchas (install-llama.sh)
- **Debian trixie:** Docker/NVIDIA repos don't exist — script maps `trixie` → `bookworm`.
- **Minimum disk:** 30 GB for Qwen4 IQ3_S (both shards); 70 GB for the full multi-model set (legacy Q5 variant).
- **GPU passthrough (Proxmox LXC):** Script aborts if `/dev/nvidia*` missing and prints required `lxc.*` config entries.
- **Model download:** `install-llama.sh qwen4` downloads both Qwen4 shards directly from a pinned HF revision into `models/qwen4/`; legacy profiles still pre-cache via `-hf` (script waits 60s, Docker restart policy takes over).

## GPU watchdog
- `deploy/systemd/llama-gpu-watchdog.{service,timer}` — detects CPU fallback (0 MiB VRAM, `ggml_cuda_init: failed`).
- Self-heals: restart container → if still CPU → restart Docker. Max 2 attempts, 30 min cooldown.
- Deploy on new server: `cp scripts/gpu-watchdog.sh deploy/systemd/llama-gpu-watchdog.{service,timer} /etc/systemd/system/ && systemctl daemon-reload && systemctl enable --now llama-gpu-watchdog.timer`

## Recovery
- Container crash / MTP segfault: `docker compose down && docker compose up -d`.
- VRAM exhausted: reduce `CTX`, reduce `BATCH`/`UBATCH`, or switch config.
- Stale CUDA contexts after crash-loop: `fuser -v /dev/nvidia*` → `kill -9 <PID>`.
- Router VRAM leak after preset switches: `docker restart llama-router`.

## Config conventions
- Active configs in `configs/`. Deprecated go to `configs/archive/`.
- `docker-compose.yml` defaults: `CTX=65536`, `NGLAYERS=40`, `BATCH=1024`, `UBATCH=1024`.
- `sync.sh` comments are partly Polish; ignore — script commands are in English.
- **Qwen thinking control:** for Qwen4 use top-level `"reasoning_effort": "off"` (or `"low"`) in the request; `reasoning_effort` inside `chat_template_kwargs` returns HTTP 500. The archived Qwen3.6 configs additionally needed `chat_template_kwargs: {"enable_thinking": false}` — `"reasoning": false` alone was not enough. Always leave enough `max_tokens` for the final answer.
