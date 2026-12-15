#!/usr/bin/env python3
"""
benchmark-prod-gates.sh — validate the qwen4-iq3s router preset against the release gates.

Python script with a .sh extension (repo convention; run it with python3).

Gates (from the Qwen4 tuning task):
  ctx >= 128K, KV q8_0, decode >= 30 tok/s, prefill >= 350 tok/s, needle retrieval correct.

Usage:
  HOST=root@192.168.200.19 MODEL=qwen4-iq3s python3 benchmark/benchmark-prod-gates.sh
  HOST=root@192.168.200.19 CONTEXTS=20000,65000,110000,126000 NEEDLES=92000,125000 \\
      GEN_TOKENS=256 python3 benchmark/benchmark-prod-gates.sh

Notes:
  - Prompts are sized with POST /tokenize (exact token counts), then sent as a file on the
    server ("curl -d @/tmp/..."). Inline -d payloads over ssh break above ~1 MB.
  - cache_prompt:false is forced, otherwise a repeated prompt is served from the prompt cache
    and prefill looks far better than it is.
  - Every stage prints the host's VRAM / MemAvailable / Unevictable and the process VmLck,
    so a gate run doubles as a RAM/VRAM budget check (see README -> Host RAM budget).
"""
import json
import os
import subprocess
import sys

HOST = os.environ.get("HOST", "root@192.168.200.19")
PORT = int(os.environ.get("PORT", 8089))
MODEL = os.environ.get("MODEL", "qwen4-iq3s")
CONTEXTS = [int(x) for x in os.environ.get("CONTEXTS", "20000,65000,110000,126000").split(",") if x]
NEEDLES = [int(x) for x in os.environ.get("NEEDLES", "92000,125000").split(",") if x]
GEN_TOKENS = int(os.environ.get("GEN_TOKENS", 256))
NEEDLE_TOKENS = int(os.environ.get("NEEDLE_TOKENS", 40))
CTX_LIMIT = int(os.environ.get("CTX_LIMIT", 131072))
REQ_TIMEOUT = int(os.environ.get("REQ_TIMEOUT", 900))
NEEDLE_TEXT = os.environ.get("NEEDLE_TEXT", "The secret passphrase for this test document is zebra-lantern-42.")

SENTENCES = [
    "The scheduler assigns work to threads and waits for completion.",
    "Memory bandwidth limits token generation on small GPUs.",
    "A quantized cache reduces video memory pressure at long context.",
    "Prompt processing is compute bound while decoding is bandwidth bound.",
    "Network packets travel through several layers of the protocol stack.",
    "The compiler optimizes loops and vectorizes the inner multiplication.",
    "Careful measurement separates real regressions from noise.",
    "A checkpoint stores the recurrent state so it can be restored later.",
    "Experts are routed per token in a mixture of experts architecture.",
    "Flash attention tiles the score matrix to fit in shared memory.",
    "The draft model proposes tokens that the target model then verifies.",
    "Graph reuse avoids rebuilding the execution plan on every batch.",
    "Quantization maps floating point weights onto a compact integer grid.",
    "The server keeps a prompt cache in host memory for fast reuse.",
    "Batch size and micro batch size interact with available video memory.",
    "Long conversations stress the key value cache and the scheduler.",
    "Numerical stability matters when accumulating many products in a row.",
    "The watchdog restarts the service when the GPU is not being used.",
    "Latency budgets are usually dominated by the first generated token.",
    "Version pinning keeps a known good binary in production.",
]

fails = []


def ssh(cmd, stdin=None, timeout=120):
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10", HOST, cmd],
                       input=stdin, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or f"ssh exit {r.returncode}")
    return r.stdout


def post(path, payload, timeout=REQ_TIMEOUT):
    """POST a JSON payload through a file on the server (ssh -d payloads are size-limited)."""
    remote = f"/tmp/gates-{os.getpid()}.json"
    ssh(f"cat > {remote}", stdin=json.dumps(payload), timeout=120)
    try:
        out = ssh(f"curl -sS --max-time {timeout} 'http://localhost:{PORT}{path}' "
                  f"-H 'Content-Type: application/json' -d '@{remote}'", timeout=timeout + 30)
    finally:
        subprocess.run(["ssh", HOST, f"rm -f {remote}"], capture_output=True, timeout=15)
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        raise RuntimeError(f"non-JSON reply: {out[:200]!r}")


def count_tokens(text):
    return len(post("/tokenize", {"content": text, "add_special": False, "model": MODEL}, 120)
                .get("tokens", []))


def base_text(target):
    parts, i = [], 0
    while sum(len(p) for p in parts) < target * 5.5:
        parts.append(f"Section {i}. " + " ".join(SENTENCES[(i + j) % len(SENTENCES)]
                                                for j in range(len(SENTENCES))))
        i += 1
    return "\n\n".join(parts)


def fit(text, target, needle=None):
    """Iteratively resize the prompt so /tokenize lands within 1% of target."""
    for _ in range(8):
        n = count_tokens(text)
        if n <= 0:
            break
        ratio = target / n
        if abs(1 - ratio) <= 0.01:
            break
        if ratio > 1:
            text = text + "\n\n" + text
            if needle and needle not in text:
                text = text[:len(text) // 2] + "\n\n" + needle + text[len(text) // 2:]
        else:
            cut = max(2000, int(len(text) * ratio))
            text = text[:cut]
            if needle and needle not in text:
                raise RuntimeError("needle fell outside the truncated prompt")
    return text


def chat(content, max_tokens):
    return post("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "cache_prompt": False,
        "stream": False,
        "reasoning_effort": "off",
    })


def report_state():
    try:
        out = ssh('printf "vram=%s MiB avail=%s MiB unev=%s MiB " '
                  '"$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" '
                  '"$(awk \'/MemAvailable/{printf \"%d\", $2/1024}\' /proc/meminfo)" '
                  '"$(awk \'/^Unevictable/{printf \"%d\", $2/1024}\' /proc/meminfo)"; '
                  'P=$(pgrep -x llama-server | sort -rn | head -1); '
                  'grep -E "^(VmRSS|VmLck)" /proc/$P/status | tr "\\n" " "')
        print("      " + " ".join(out.split()))
    except Exception as exc:  # state reporting must never fail the gates
        print("      (state probe failed: %s)" % exc)


def main():
    print("=== %s @ %s:%s ===" % (MODEL, HOST, PORT))
    print("health:", ssh(f"curl -sS --max-time 30 http://localhost:{PORT}/health").strip())

    print("\n--- decode / prefill windows ---")
    for target in CONTEXTS:
        text = fit(base_text(target), target)
        try:
            d = chat(text + "\n\nCount down from 400 to 1, one number per line.", GEN_TOKENS)
        except Exception as exc:
            print("  %7d  FAIL: %s" % (target, exc)); fails.append(f"ctx {target}"); continue
        if "error" in d:
            msg = str(d["error"].get("message", "?"))[:100]
            print("  %7d  FAIL: %s" % (target, msg)); fails.append(f"ctx {target}"); continue
        t = d["timings"]
        pre, dec = t["prompt_per_second"], t["predicted_per_second"]
        ok = pre >= 350 and dec >= 30
        print("  %7d  prompt=%d gen=%d prefill=%6.1f t/s decode=%5.1f t/s  %s"
              % (target, t["prompt_n"], d["usage"]["completion_tokens"], pre, dec,
                 "OK" if ok else "BELOW GATE"))
        if not ok:
            fails.append(f"ctx {target}: prefill {pre:.1f} / decode {dec:.1f}")
        report_state()

    print("\n--- needle retrieval ---")
    for target in NEEDLES:
        text = base_text(target)
        text = text[:len(text) // 2] + "\n\n" + NEEDLE_TEXT + text[len(text) // 2:]
        text = fit(text, target, needle=NEEDLE_TEXT)
        try:
            d = chat(text + "\n\nWhat is the secret passphrase in the document? "
                           "Answer with the passphrase only.", NEEDLE_TOKENS)
        except Exception as exc:
            print("  %7d  FAIL: %s" % (target, exc)); fails.append(f"needle {target}"); continue
        if "error" in d:
            msg = str(d["error"].get("message", "?"))[:100]
            print("  %7d  FAIL: %s" % (target, msg)); fails.append(f"needle {target}"); continue
        t = d["timings"]
        ans = d["choices"][0]["message"]["content"]
        ok = "zebra-lantern-42" in ans
        print("  %7d  prompt=%d prefill=%6.1f t/s answer=%r %s"
              % (target, t["prompt_n"], t["prompt_per_second"], ans[:48],
                 "PASS" if ok else "FAIL"))
        if not ok:
            fails.append(f"needle {target}: {ans[:48]!r}")
        report_state()

    print("\n=== RESULT: %s ===" % ("ALL GATES PASS" if not fails else "FAILED: " + "; ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
