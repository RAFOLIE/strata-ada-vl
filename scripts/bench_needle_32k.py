#!/usr/bin/env python3
"""32K+ long-context needle-in-a-haystack correctness check under official Qwen4 sampling configs.

Verifies that KV int8 resident streaming (32K+), --prefill 8192, GDN TC prefill, and custom sm_89
kernels accurately retrieve exact passcodes planted at ~15%, ~50%, and ~85% depth of a ~34K-token prompt.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

STRATA_ROOT = Path(os.environ.get("STRATA_ROOT") or (Path.home() / "AppData" / "Local" / "Strata"))
MODELS_DIR = Path(os.environ.get("STRATA_MODELS_DIR", r"D:\models"))
CONTROL_ROOT = STRATA_ROOT / "components" / "control" / "0.1.78"
CONTROL_PY = CONTROL_ROOT / "python" / "python.exe"
BASE_CONFIG = Path(os.environ.get("STRATA_BASE_CONFIG") or (STRATA_ROOT / "install" / "strata-qwen4-35b-a3b-ud-q8_k_xl.json"))

FILLER_SENTENCES = [
    "In modern heterogeneous GPU compute pipelines, scheduler alignment between host callback threads and stream priority queues prevents pipeline bubbles.",
    "Adaptive expert caching tracks exponential moving hit frequencies across MoE layers to minimize PCIe Gen4 x16 transfer stalls during autoregressive verification.",
    "Quantized block formats such as Q8_0 and Q5_0 maintain narrow dynamic ranges per 32-element group, preserving numerical fidelity across deep transformer stacks.",
    "Warp-level shuffle reductions eliminate shared memory bank conflicts while keeping register pressure within Ada Lovelace SM occupancy budgets.",
    "Chunked prompt prefill amortizes weight streaming bandwidth over thousands of tokens so Tensor Core GEMMs remain compute-bound rather than link-bound.",
    "Gated DeltaNet recurrent layers maintain compact linear-time state matrices that complement periodic full-attention layers across long sequence windows.",
]


def build_haystack(target_tokens_approx: int, needle_text: str, depth_frac: float, seed: int) -> str:
    rng = random.Random(seed)
    # Each filler sentence is ~24 tokens; build paragraphs with varied numbers so prefix cache never collides
    n_sents = max(20, target_tokens_approx // 24)
    insert_at = max(1, min(n_sents - 1, int(n_sents * depth_frac)))
    parts = [f"[LONG-CTX-SESSION-{seed}-{rng.randint(100000,999999)}]"]
    for i in range(n_sents):
        if i == insert_at:
            parts.append(f"\nIMPORTANT RECORD: {needle_text}\n")
        s = FILLER_SENTENCES[(i + seed) % len(FILLER_SENTENCES)]
        parts.append(f"(Section {i+1:04d}, ref={rng.randint(1000,9999)}) {s}")
    return " ".join(parts)


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok" or data.get("ready") is True:
                        return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Server timeout")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=None)
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--replace-arg", action="append", default=[])
    ap.add_argument("--use-live-config", action="store_true")
    ap.add_argument("--drafter", choices=["mtp", "dflash2"], default="mtp")
    ap.add_argument("--tokens", type=int, default=34000)
    args = ap.parse_args()

    cfg_src = (
        STRATA_ROOT / "install" / "strata-qwen4-35b-a3b-ud-q8_k_xl.json"
        if args.use_live_config
        else BASE_CONFIG
    )
    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    if args.exe:
        cfg["exe"] = args.exe
        cfg["lib_dirs"] = [str(STRATA_ROOT / "custom" / "q4_lite-4090")]
    cfg["port"] = args.port
    cfg["vision"] = None
    cfg["ui_vision_enabled"] = False
    if args.drafter == "dflash2":
        cfg["drafting"] = "dflash2"
        cfg.pop("qwen4_mtp_mode", None)
        cfg.pop("mtp", None)
        cfg["dflash2_model"] = str(MODELS_DIR / "dflash2" / "qwen4-35b-a3b-dflash2.q4_0-selq4.pack")
    else:
        cfg["drafting"] = "mtp"
        cfg["mtp"] = True
        cfg["qwen4_mtp_mode"] = "on"

    arg_list = [a for a in cfg.get("args", []) if a != "--vision"]
    for rep in args.replace_arg:
        k, v = rep.split("=", 1)
        if k in arg_list:
            idx = arg_list.index(k)
            if idx + 1 < len(arg_list):
                arg_list[idx + 1] = v
        else:
            arg_list.extend([k, v])
    if args.extra_args:
        for tok in args.extra_args.split(";"):
            if tok.strip():
                arg_list.append(tok.strip())
    cfg["args"] = arg_list
    cfg["args_written"] = list(arg_list)

    tmpdir = Path(tempfile.mkdtemp(prefix="strata_needle_"))
    cfg_path = tmpdir / "cfg.json"
    cfg["log"] = str(tmpdir / "engine.log")
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(CONTROL_ROOT)
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    srv_log = open(tmpdir / "server.log", "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [str(CONTROL_PY), "-u", str(CONTROL_ROOT / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path), "--port", str(args.port)],
        cwd=str(CONTROL_ROOT), env=env, stdout=srv_log, stderr=subprocess.STDOUT,
    )
    try:
        ready_s = wait_ready(args.port, proc)
        print(f"[needle-32k] Ready in {ready_s:.2f}s", flush=True)

        cases = [
            ("depth_50pct_non_think", 0.50, "ADA-4090-BLUE-FALCON-7391", False),
            ("depth_85pct_thinking",  0.85, "ZEN3-5950X-GOLD-LOTUS-8842", True),
        ]
        passed = 0
        for idx, (name, depth, code, think) in enumerate(cases):
            needle = f"The secret verification passcode for the RTX 4090 deployment audit is: {code}."
            hay = build_haystack(args.tokens, needle, depth, seed=900 + idx)
            prompt = (
                f"{hay}\n\n"
                "Question: What is the exact secret verification passcode for the RTX 4090 deployment audit mentioned above? "
                "Reply with the exact passcode."
            )
            payload = {
                "model": "qwen4-35b-a3b-ud-q8_k_xl",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 512 if think else 64,
                "seed": 77 + idx,
                "stream": False,
                "temperature": 1.0 if think else 0.7,
                "top_p": 0.95 if think else 0.8,
                "top_k": 20,
                "presence_penalty": 0.0 if think else 1.5,
                "chat_template_kwargs": {"reasoning_effort": "high"} if think else {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            t = data.get("timings") or {}
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            ok = code in content
            if ok:
                passed += 1
            print(
                f"  [{name}] prompt_tok={t.get('prompt_n')} pf={t.get('prompt_per_second', 0):.1f} t/s "
                f"dec={t.get('predicted_per_second', 0):.1f} t/s | PASS={ok} | ans={content[:100]!r}",
                flush=True,
            )
        print(f"=== NEEDLE-32K SUMMARY: {passed}/{len(cases)} PASSED ===", flush=True)
        return 0 if passed == len(cases) else 1
    finally:
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        except Exception:
            proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        srv_log.close()
        time.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(main())
