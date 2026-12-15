# Agent Instructions — llama_6GB

## Project overview

Dockerized `llama-server` (llama.cpp) tuned for **RTX A2000 6 GB**. Bash wrappers + Python benchmark scripts; **no test/lint/typecheck framework** — verification is `bash -n`, `docker compose config`, HTTP/VRAM probes. Router mode is the **default**; single-model compose is the fallback.

- Dev `.38` (`root@192.168.200.38:/opt/llama`): **testing only — do not touch unless explicitly asked**. Prod `.19` is legacy Qwen3.6 Q5 / Tiel-Coder.
- Sources of truth: `deploy/start-router.sh`, `configs/router.ini`, `llama.sh`, `docker-compose.yml`, `deploy/install-llama.sh`, `.github/workflows/build.yml`.

## Layout / entrypoints

| Path | Role |
|---|---|
| `deploy/start-router.sh` | Sole source of router flags; mounts preset at `/router.ini`, models dir at `/models` |
| `configs/router.ini` | Active presets — currently **only `qwen4-iq3s`** |
| `llama.sh` | Single-model docker-run wrapper; `start router` delegates to `start-router.sh` |
| `docker-compose.yml` | Fallback single-model stack; reads `.env` |
| `deploy/install-llama.sh` | Provisioning (root, Docker/NVIDIA, model download, router start) |
| `configs/*.env` / `configs/archive/` | Active profiles / retired profiles |
| `benchmark/*` | Python scripts with a `.sh` extension; generated `benchmark-kb-*` data is gitignored |

## Commands (exact)

```bash
# Router (default)
LLAMA_IMAGE=ghcr.io/noxgle/llama-server:qwen4-b13186-v1 \
LLAMA_MODELS_DIR=/path/to/dir/containing/models \
bash deploy/start-router.sh

# Single-model wrapper / fallback
./llama.sh start qwen4        # or gemma4 | router
./llama.sh status | logs qwen4 | stop | pull
cp configs/qwen4-35b-a3b-iq3s-6gb.env .env && docker compose down && docker compose up -d

# Validation before committing
bash -n llama.sh deploy/start-router.sh deploy/install-llama.sh
docker compose --env-file configs/qwen4-35b-a3b-iq3s-6gb.env config
git diff --check

# Health / throughput
curl -s localhost:8089/health
curl -s localhost:8089/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-iq3s","messages":[{"role":"user","content":"hi"}],"max_tokens":64,"reasoning_effort":"off"}'
```

`benchmark/benchmark-guarded-remote.sh` aborts on CPU fallback but checks `CONTAINER=llama-llama-server-1` via `docker compose ps` — it only works with the compose fallback, **not** the router container. `benchmark/benchmark-knowledge.sh` is Python (`python3 benchmark/benchmark-knowledge.sh`, `HOST`/`PORT`/`MODEL` env); its payload has no `model` field, so it needs adapting for router mode.

## Conventions and gotchas

- **Never `--gpus all`** (post-boot CUDA JIT → ~1.5 tok/s). Use `deploy.resources.reservations.devices` in compose or `--runtime=nvidia` in `llama.sh`/benchmarks.
- `.env` is gitignored and excluded by `sync.sh push`; `docker compose restart` does **not** re-read it — always `down && up -d`.
- Compose/`llama.sh` pass flag+value as separate elements and filter empty args; add new optional flags that way so legacy configs stay valid (`OT_VALUE` falls back to `CPUMOE`).
- Router CLI deliberately has **no global `--load-mode`** — each preset sets it. Keep `--models-max 1` on 6 GB; swap leaks VRAM → `docker restart llama-router`.
- HF: pin commits; `UD-*` refs were removed (Dynamic 2.0) and `get_hf_plan` cannot find files in subdirectories (`MTP/`) — use local files with `-m`/`-md`. `install-llama.sh qwen4` downloads both shards directly from a pinned revision.
- Symlink bind-mount targets must be **container paths** (`/root/.cache/huggingface/...`), not host volume paths.
- Active configs in `configs/`, retired ones in `configs/archive/`. `docker-compose.yml` defaults: `CTX=65536`, `NGLAYERS=40`, `BATCH=1024`, `UBATCH=1024`.

## Qwen4 specifics (6 GB)

- Requires a dedicated image: `ghcr.io/noxgle/llama-server:qwen4-b13186-v1` (b13186, `GGML_CUDA_ARCH=86`). The legacy `:stable-b12167-v1` image has no Qwen4 support; the `llama_16GB` image is sm_120-only (`no kernel image is available` on A2000).
- Profile `configs/qwen4-35b-a3b-iq3s-6gb.env`: `CTX=131072`, q8_0/q8_0 KV, `LOAD_MODE=mlock` + `lazy-mode=on`, `OT_VALUE='per_layer_token_embd=CPU,exps=CPU'`, `MOE_CACHE_MIB=1024`, `BATCH=3584`/`UBATCH=1792`, MTP off. Retuned 2026-12-15 on dev `.38`: prefill 831–896 t/s (was 376–394 at `mmap` `-b 1024 -ub 512`), decode 31,9–33,6 t/s at 60k–127k, peak VRAM 5624 MiB. `-ub 2048` fails with CUDA OOM. **Do not raise `moe-cache-mib` to ≥1536 at 128K** (OOM); 3072 is only valid at 16K/q4_0.
- **`LOAD_MODE=mlock` costs ≈15 GiB of unevictable host RAM** (measured `VmLck`/`Unevictable` 14,78 GiB; `llama-server` RSS 16,33 GiB; `MemAvailable` floor 22,8 GiB during prefill 120k + decode 90k on the 40 GB dev box, vs 37,9 GiB with `mmap`). Safe at ≥40 GB, tight at 30 GB, **do not enable it on a host below ~24 GB** — leave `load-mode = mmap` there (745–813 t/s instead of 831–896, but the file cache stays reclaimable). Budget table: README → “Host RAM budget of the active config”.
- Engram shard 2 is byte-identical to the Q4_K_XL engram (HF LFS OID `419b9385…`); on disk-constrained hosts shard 2 may be symlinked, but shard 1 (18 288 935 008 B, SHA256 `f90fbe8b…`) is required.
- Do **not** add MoE-cache flags to dense models; keep `--fit off` so context is never silently shrunk.
- Thinking control: Qwen4 uses **top-level** `"reasoning_effort":"off"`; putting it in `chat_template_kwargs` returns HTTP 500.

## CI / build

- Trigger: push to `master`, or tags `b*`, `stable*`, `qwen4-*`. `qwen4-b13186-v1` builds b13186 with `GGML_CUDA_ARCH=86`; `workflow_dispatch` accepts `llama_ref`, `cuda_arch`, `build_jobs`.
- `Dockerfile` has optional `ARG GGML_CUDA_ARCH` (empty = legacy behavior); **do not modify Dockerfile unless explicitly asked**.
- `deploy/install-llama.sh` needs explicit review before edits (Qwen4/router changes were approved 2026-12-13). `--build-local` sets `GGML_NATIVE=ON`; never use `-DCMAKE_CXX_FLAGS="-march=x86-64-v3"` (SIGILL on Ryzen 5600X).

## Retired / historical (labels only — details in README/git history)

- **Qwen3.6 Q4/Q5**: retired 2026-12-13 after a 3-round A/B against Qwen4; configs in `configs/archive/`, presets and `qwen`/`qwen-q5` CLI profiles removed, weights deleted from dev. Specialized descendants (abliterated, Tiel-Coder, Cyber-Tiel-Coder) remain active.
- **Build line**: b10068 → b11096 → b12167 (legacy images); b10213/b10428 were reverted over Gemma 4 E2B vision regressions. `:latest` is untested master — never deploy. `--mlock`/`--no-mmap` were removed in b11096+; use `--load-mode`.
- Slot save/restore works but is slower than the RAM prompt cache here; endpoint is `POST /slots/{id}?action=save|restore`.
