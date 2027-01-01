#!/usr/bin/env python3
r"""Frozen dual-drafter (MTP + DFlash2) RTX 4090 hill-climb harness for Strata + Qwen4-35B-A3B UD-Q8_K_XL.

Vetted against benchmark-checklist:
  - Refuses to run if GPU VRAM > 3.5 GiB or another strata process is active
  - Logs pre/peak/post GPU clocks, temp, power, and VRAM free
  - Measures BOTH official Qwen4 sampling presets (Non-Thinking T=0.7/p=0.8/k=20/pp=1.5 and Thinking T=1.0/p=0.95/k=20/high)
    plus greedy decode (6 prompts x 256 tok) and fresh uncached 4K/16K prefill (unique random nonce per run)
  - Supports --mode mtp | dflash2 | both
  - Prints explicit error count, work done (total decode + prefill tokens), window warmup ms,
    expert cache slots, hit %, draft accept %, and suffix-draft count
  - Appends structured JSON records to <REPO_ROOT>/runs/ledger_dual.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STRATA_ROOT = Path(os.environ.get("STRATA_ROOT") or (Path.home() / "AppData" / "Local" / "Strata"))
REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_ROOT = STRATA_ROOT / "components" / "control" / "0.1.78"
CONTROL_PY = CONTROL_ROOT / "python" / "python.exe"
BASE_CONFIG = Path(os.environ.get("STRATA_BASE_CONFIG") or (STRATA_ROOT / "install" / "strata-qwen4-35b-a3b-ud-q8_k_xl.json"))
LEDGER_PATH = REPO_ROOT / "runs" / "ledger_dual.jsonl"
RUNS_DIR = REPO_ROOT / "runs" / "runs_v2"

SAMPLING_THINKING = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
    "presence_penalty": 0.0, "repetition_penalty": 1.0,
}
SAMPLING_NON_THINKING = {
    "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
    "presence_penalty": 1.5, "repetition_penalty": 1.0,
}

WARMUP_PROMPT = (
    "Explain how Ada Lovelace RTX 4090 72MB L2 cache and GDDR6X bandwidth interact with MoE expert caching in three concise paragraphs."
)

# 4 Official Non-Thinking prompts (512 tok each)
OFF_NT_PROMPTS = [
    ("zh_sys", "请详细解释 Windows 11 下 PCIe Gen4 x16 固定内存（Pinned Memory）传输与 GPU 显存带宽之间的平衡策略，并给出 4 条工程优化建议。"),
    ("zh_code", "请用 C++20 编写一个无锁单生产者单消费者（SPSC）环形缓冲区，使用 std::atomic 的 acquire-release 内存序，并逐条说明原因。"),
    ("en_moe", "Compare Mixture-of-Experts (MoE) top-k routing with dense transformer FFNs across GDDR6X memory bandwidth, L2 cache reuse, and speculative decoding acceptance rate."),
    ("en_algo", "Implement Dijkstra's shortest path and A* search in Python for a weighted 2D grid with obstacles, including type annotations and heuristic admissibility notes."),
]

# 3 Official Thinking prompts (1024 tok each)
OFF_TH_PROMPTS = [
    ("zh_math", "证明存在无穷多个形如 4k+3 的素数，并给出一段简洁的 Python 代码输出前 30 个这样的素数。"),
    ("en_algo", "Given an array of integers and target k, explain the O(n) algorithm to count subarrays whose sum equals k, prove its correctness for negative numbers, and write clean Python code."),
    ("en_cuda", "Explain why overlapping a 16-block PCIe zero-copy fetch kernel with a VRAM-bound grouped GEMV kernel inside a CUDA Graph beats a 384-block fetch kernel on an RTX 4090."),
]

# 6 Greedy prompts (256 tok each) - identical to bench_4090.py for continuity
GREEDY_PROMPTS = [
    "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, with type annotations and unit tests.",
    "Explain in clear technical detail how CUDA warp-level primitives (__shfl_down_sync, __ballot_sync) and shared memory bank conflicts work on NVIDIA GPUs.",
    "Write a C++20 thread-safe ring buffer (SPSC lock-free queue) using std::atomic with acquire-release memory ordering, and explain why each memory order is chosen.",
    "Compare Mixture-of-Experts (MoE) routing with top-k gating against dense transformers across memory bandwidth, compute utilization, and KV cache footprint.",
    "Write a detailed step-by-step guide to diagnosing PCIe Gen4 x16 DMA bottlenecks and pinned memory page-table overhead on Windows 11.",
    "Implement Dijkstra's shortest path algorithm and A* search in Python for a weighted 2D grid with obstacles, including heuristic admissibility notes.",
]

WORDS = (
    "kernel memory tensor warp cache bandwidth latency throughput matrix vector register "
    "thread block grid stream graph buffer pointer offset stride alignment blocksize "
    "expert router token layer attention residual norm scale quantize dequantize fused "
    "prefill decode draft verify accept reject window context sequence embedding table "
    "pipeline stage overlap schedule queue worker core affinity pinned transfer host device "
    "clock power thermal voltage boost limit ceiling profile ledger baseline candidate median "
).split()


def make_fresh_prompt(target_words: int, seed: int) -> str:
    rng = random.Random(seed)
    nonce = f"[RUN-NONCE-{seed}-{rng.randint(100000, 999999)}] "
    body = " ".join(rng.choice(WORDS) for _ in range(target_words))
    return nonce + "Read the following technical token stream carefully and reply with only the single word OK.\n\n" + body + "\n\nReply with only: OK"


def check_gpu_state() -> dict:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,clocks.gr,clocks.mem,power.draw,temperature.gpu,pstate", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
    return {
        "vram_used_mib": int(float(parts[0])),
        "vram_total_mib": int(float(parts[1])),
        "clock_gr_mhz": int(float(parts[2])),
        "clock_mem_mhz": int(float(parts[3])),
        "power_w": float(parts[4]),
        "temp_c": float(parts[5]),
        "pstate": parts[6],
    }


def check_no_strata_running() -> None:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process strata,strata-q4-lite -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
        capture_output=True, text=True,
    )
    pids = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    if pids:
        raise RuntimeError(f"Refusing to run: another strata engine process is active (PIDs: {pids})")


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 240.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok" or data.get("ready") is True:
                        return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server not ready within {timeout}s")


def post_chat(port: int, prompt: str, max_tokens: int, think: bool, mode_samp: str, seed: int) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    if mode_samp == "greedy":
        samp = {"temperature": 0.0, "top_k": 1}
        ctk = {"enable_thinking": think}
    elif mode_samp == "official_think":
        samp = dict(SAMPLING_THINKING)
        ctk = {"reasoning_effort": "high"}
    else:
        samp = dict(SAMPLING_NON_THINKING)
        ctk = {"enable_thinking": False}
    payload = {
        "model": "qwen4-35b-a3b-ud-q8_k_xl",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        **samp,
        "chat_template_kwargs": ctk,
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    elapsed = time.perf_counter() - t0
    data = json.loads(raw)
    data["_client_wall_s"] = elapsed
    return data


def has_degenerate_loop(text: str) -> bool:
    if len(text) < 250:
        return False
    tail = text[-600:]
    for step in (20, 32, 48):
        for i in range(0, max(0, len(tail) - step * 5), step):
            pat = tail[i : i + step]
            non_ws = "".join(ch for ch in pat if not ch.isspace())
            if len(non_ws) >= 12 and len(set(non_ws)) >= 6 and tail.count(pat) >= 6:
                return True
    return False


def parse_log(text: str) -> dict:
    info: dict = {}
    m = re.search(r"expert cache\s+(\d+)\s+slots,\s+([\d.]+)\s+GiB", text)
    if m:
        info["cache_slots"] = int(m.group(1))
        info["cache_gib"] = float(m.group(2))
    m = re.search(r"window warm-up:\s+ms per width\s+([^\r\n]+)", text)
    if m:
        info["window_warmup"] = m.group(1).strip()
        mt = re.search(r"total\s+(\d+)\s+ms", info["window_warmup"])
        if mt:
            info["window_warmup_ms"] = int(mt.group(1))
    m = re.search(r"(\d+)\s+MiB of VRAM free with everything loaded", text)
    if m:
        info["vram_free_loaded_mib"] = int(m.group(1))
    m = re.search(r"dflash2:\s+([^\r\n]+)", text)
    if m:
        info["dflash2_line"] = m.group(1).strip()
    hits = [float(x) for x in re.findall(r"hit rate:\s+([\d.]+)%", text)]
    if hits:
        info["hit_pct_median"] = round(statistics.median(hits), 2)
    pairs = re.findall(r"drafts accepted\s+(\d+)\s+of\s+(\d+)", text)
    if pairs:
        acc = sum(int(a) for a, _ in pairs)
        prop = sum(int(b) for _, b in pairs)
        info["drafts_accepted"] = acc
        info["drafts_proposed"] = prop
        info["draft_accept_pct"] = round(100.0 * acc / prop, 2) if prop else 0.0
    sfx = re.findall(r"suffix drafts:\s+(\d+)\s+windows,\s+(\d+)\s+of\s+(\d+)", text)
    if sfx:
        info["suffix_windows"] = sum(int(w) for w, _, _ in sfx)
        info["suffix_accepted"] = sum(int(a) for _, a, _ in sfx)
    return info


def run_one_mode(args, drafter: str) -> dict:
    check_no_strata_running()
    gpu_pre = check_gpu_state()
    if gpu_pre["vram_used_mib"] > 3500:
        raise RuntimeError(f"GPU VRAM not idle before run: {gpu_pre['vram_used_mib']} MiB used")

    cfg = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    cfg["exe"] = str(Path(args.exe).resolve())
    cfg["port"] = args.port
    cfg["vision"] = None
    cfg["ui_vision_enabled"] = False
    cfg["lib_dirs"] = [str(STRATA_ROOT / "custom" / "q4_lite-4090")]

    if drafter == "dflash2":
        cfg["drafting"] = "dflash2"
        cfg.pop("qwen4_mtp_mode", None)
        cfg.pop("mtp", None)
    else:
        cfg["drafting"] = "mtp"
        cfg["qwen4_mtp_mode"] = "on"
        cfg["mtp"] = True

    base_args = [a for a in cfg["args"] if a != "--vision"]
    # Always use --prefill 8192 unless overridden
    if "--prefill" in base_args:
        idx = base_args.index("--prefill")
        if idx + 1 < len(base_args):
            base_args[idx + 1] = "8192"

    for rep in args.replace_arg:
        flag, val = rep.split("=", 1)
        if flag in base_args:
            idx = base_args.index(flag)
            if idx + 1 < len(base_args):
                base_args[idx + 1] = val
        else:
            base_args.extend([flag, val])

    if args.extra_args.strip():
        for tok in args.extra_args.split(";"):
            tok = tok.strip()
            if tok:
                base_args.extend(tok.split())

    cfg["args"] = base_args
    cfg["args_written"] = list(base_args)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / f"{ts}_{args.name}_{drafter}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "engine.log"
    cfg["log"] = str(log_path)
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    penv = dict(os.environ)
    env_overrides = {}
    for kv in args.env:
        k, v = kv.split("=", 1)
        penv[k] = v
        env_overrides[k] = v

    cmd = [
        str(CONTROL_PY), "-u",
        str(CONTROL_ROOT / "serve" / "server.py"),
        "--engine", "strata",
        "--config", str(cfg_path),
        "--port", str(args.port),
    ]
    srv_log = open(run_dir / "server_stdout.log", "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=str(CONTROL_ROOT), env=penv, stdout=srv_log, stderr=subprocess.STDOUT)

    errors = 0
    total_dec_tokens = 0
    total_pf_tokens = 0
    gpu_peak = dict(gpu_pre)

    try:
        startup_s = wait_ready(args.port, proc, timeout=240.0)
        init_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        if drafter == "dflash2" and "dflash2:" not in init_log:
            raise RuntimeError(f"Expected DFlash2 to load, but no 'dflash2:' line in {log_path}")
        if drafter == "mtp" and "mtp" not in init_log.lower():
            raise RuntimeError(f"Expected MTP to load, but no MTP line in {log_path}")
        print(f"[{args.name}:{drafter}] Ready in {startup_s:.1f}s", flush=True)

        # Warmup
        w = post_chat(args.port, WARMUP_PROMPT, 128, False, "official_non_think", 42)
        wt = w.get("timings") or {}
        print(f"  warmup: {wt.get('predicted_per_second', 0):.1f} t/s", flush=True)

        # 1. Official Non-Thinking (4 x 512)
        off_nt_rows = []
        pos0 = log_path.stat().st_size if log_path.exists() else 0
        for i, (tag, p) in enumerate(OFF_NT_PROMPTS):
            r = post_chat(args.port, p, 512, False, "official_non_think", 201 + i)
            t = r.get("timings") or {}
            msg = r["choices"][0]["message"]
            txt = msg.get("content") or ""
            n_tok = int(r.get("usage", {}).get("completion_tokens") or 0)
            total_dec_tokens += n_tok
            tps = float(t.get("predicted_per_second") or 0.0)
            loop = has_degenerate_loop(txt)
            leak = "<think>" in txt or bool((msg.get("reasoning_content") or msg.get("reasoning") or "").strip())
            if not txt.strip() or n_tok < 30 or loop or leak:
                errors += 1
            off_nt_rows.append({"tag": tag, "tps": round(tps, 2), "n": n_tok, "loop": loop, "leak": leak})
            print(f"  off_nt[{tag}]: {tps:.1f} t/s ({n_tok} tok, loop={loop}, leak={leak})", flush=True)
        pos1 = log_path.stat().st_size if log_path.exists() else 0
        nt_meta = parse_log(log_path.read_text(encoding="utf-8", errors="replace")[pos0:pos1]) if log_path.exists() else {}

        # 2. Official Thinking (3 x 1024)
        off_th_rows = []
        for i, (tag, p) in enumerate(OFF_TH_PROMPTS):
            r = post_chat(args.port, p, 1024, True, "official_think", 101 + i)
            t = r.get("timings") or {}
            msg = r["choices"][0]["message"]
            txt = msg.get("content") or ""
            rsn = msg.get("reasoning_content") or msg.get("reasoning") or ""
            n_tok = int(r.get("usage", {}).get("completion_tokens") or 0)
            total_dec_tokens += n_tok
            tps = float(t.get("predicted_per_second") or 0.0)
            loop = has_degenerate_loop(rsn) or has_degenerate_loop(txt)
            if n_tok < 60 or loop or (len(txt.strip()) < 20 and len(rsn.strip()) < 20):
                errors += 1
            off_th_rows.append({"tag": tag, "tps": round(tps, 2), "n": n_tok, "rsn_ch": len(rsn), "ans_ch": len(txt), "loop": loop})
            print(f"  off_th[{tag}]: {tps:.1f} t/s ({n_tok} tok, think={len(rsn)}ch, ans={len(txt)}ch, loop={loop})", flush=True)
        pos2 = log_path.stat().st_size if log_path.exists() else 0
        th_meta = parse_log(log_path.read_text(encoding="utf-8", errors="replace")[pos1:pos2]) if log_path.exists() else {}

        # 3. Greedy Decode (6 x 256)
        greedy_rows = []
        hasher = hashlib.sha256()
        if not args.skip_greedy:
            for i, p in enumerate(GREEDY_PROMPTS):
                r = post_chat(args.port, p, 256, False, "greedy", 42)
                t = r.get("timings") or {}
                txt = r["choices"][0]["message"].get("content") or ""
                n_tok = int(r.get("usage", {}).get("completion_tokens") or 0)
                total_dec_tokens += n_tok
                tps = float(t.get("predicted_per_second") or 0.0)
                if not txt.strip() or n_tok < 20:
                    errors += 1
                hasher.update(f"G{i}:{txt}\n".encode("utf-8"))
                greedy_rows.append({"idx": i, "tps": round(tps, 2), "n": n_tok})
            print(f"  greedy(6x256): med={statistics.median([x['tps'] for x in greedy_rows]):.2f} mean={statistics.mean([x['tps'] for x in greedy_rows]):.2f} [{min(x['tps'] for x in greedy_rows):.1f}..{max(x['tps'] for x in greedy_rows):.1f}] t/s", flush=True)
        pos3 = log_path.stat().st_size if log_path.exists() else 0
        gr_meta = parse_log(log_path.read_text(encoding="utf-8", errors="replace")[pos2:pos3]) if log_path.exists() else {}

        gm = check_gpu_state()
        if gm["vram_used_mib"] > gpu_peak["vram_used_mib"]:
            gpu_peak = gm

        # 4. Fresh Uncached Prefill (4K x 2, 16K x 2)
        pf4k_rows, pf16k_rows = [], []
        if not args.skip_prefill:
            seed_base = int(time.time()) % 100000
            for i in range(2):
                p = make_fresh_prompt(3000, seed_base + i)
                r = post_chat(args.port, p, 4, False, "greedy", 42)
                t = r.get("timings") or {}
                pn = int(t.get("prompt_n") or 0)
                ptps = float(t.get("prompt_per_second") or 0.0)
                total_pf_tokens += pn
                pf4k_rows.append({"prompt_n": pn, "tps": round(ptps, 1)})
            for i in range(2):
                p = make_fresh_prompt(12000, seed_base + 100 + i)
                r = post_chat(args.port, p, 4, False, "greedy", 42)
                t = r.get("timings") or {}
                pn = int(t.get("prompt_n") or 0)
                ptps = float(t.get("prompt_per_second") or 0.0)
                total_pf_tokens += pn
                pf16k_rows.append({"prompt_n": pn, "tps": round(ptps, 1)})
            print(f"  pf4k: {statistics.median([x['tps'] for x in pf4k_rows]):.1f} t/s | pf16k: {statistics.median([x['tps'] for x in pf16k_rows]):.1f} t/s", flush=True)

        gpu_post = check_gpu_state()
    finally:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        srv_log.close()
        # Wait for child strata.exe CUDA context release before next mode
        for _ in range(30):
            try:
                check_no_strata_running()
                if check_gpu_state()["vram_used_mib"] <= 3500:
                    break
            except Exception:
                pass
            time.sleep(0.5)

    full_meta = parse_log(log_path.read_text(encoding="utf-8", errors="replace")) if log_path.exists() else {}
    nt_s = [x["tps"] for x in off_nt_rows]
    th_s = [x["tps"] for x in off_th_rows]
    gr_s = [x["tps"] for x in greedy_rows]
    rec = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "name": args.name,
        "drafter": drafter,
        "exe": cfg["exe"],
        "env": env_overrides,
        "extra_args": args.extra_args,
        "startup_s": round(startup_s, 2),
        "errors": errors,
        "work_decode_tokens": total_dec_tokens,
        "work_prefill_tokens": total_pf_tokens,
        "off_nt_med": round(statistics.median(nt_s), 2),
        "off_nt_mean": round(statistics.mean(nt_s), 2),
        "off_nt_range": [min(nt_s), max(nt_s)],
        "off_nt_accept": nt_meta.get("draft_accept_pct"),
        "off_th_med": round(statistics.median(th_s), 2),
        "off_th_mean": round(statistics.mean(th_s), 2),
        "off_th_range": [min(th_s), max(th_s)],
        "off_th_accept": th_meta.get("draft_accept_pct"),
        "greedy_med": round(statistics.median(gr_s), 2) if gr_s else None,
        "greedy_mean": round(statistics.mean(gr_s), 2) if gr_s else None,
        "greedy_range": [min(gr_s), max(gr_s)] if gr_s else None,
        "greedy_accept": gr_meta.get("draft_accept_pct"),
        "greedy_sha256": hasher.hexdigest()[:16] if gr_s else None,
        "pf4k_med": round(statistics.median([x["tps"] for x in pf4k_rows]), 1) if pf4k_rows else None,
        "pf16k_med": round(statistics.median([x["tps"] for x in pf16k_rows]), 1) if pf16k_rows else None,
        "cache_slots": full_meta.get("cache_slots"),
        "hit_pct_median": full_meta.get("hit_pct_median"),
        "window_warmup_ms": full_meta.get("window_warmup_ms"),
        "window_warmup": full_meta.get("window_warmup"),
        "vram_free_loaded_mib": full_meta.get("vram_free_loaded_mib"),
        "dflash2_line": full_meta.get("dflash2_line"),
        "gpu_peak": gpu_peak,
        "gpu_post": gpu_post,
        "run_dir": str(run_dir),
    }
    with open(LEDGER_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"=== SUMMARY [{args.name}:{drafter}] ===\n"
        f"  Off-NT: {rec['off_nt_med']} med / {rec['off_nt_mean']} mean {rec['off_nt_range']} (acc {rec['off_nt_accept']}%)\n"
        f"  Off-TH: {rec['off_th_med']} med / {rec['off_th_mean']} mean {rec['off_th_range']} (acc {rec['off_th_accept']}%)\n"
        f"  Greedy: {rec['greedy_med']} med / {rec['greedy_mean']} mean {rec['greedy_range']} (acc {rec['greedy_accept']}%)\n"
        f"  Prefill: 4K={rec['pf4k_med']} t/s | 16K={rec['pf16k_med']} t/s\n"
        f"  Cache: {rec['cache_slots']} slots (hit {rec['hit_pct_median']}%) | Warmup={rec['window_warmup_ms']}ms | VRAM free={rec['vram_free_loaded_mib']} MiB\n"
        f"  Work: dec={total_dec_tokens} tok, pf={total_pf_tokens} tok | Errors={errors}\n",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--exe", default=str(REPO_ROOT / "build-4090" / "strata.exe"))
    ap.add_argument("--mode", choices=["mtp", "dflash2", "both"], default="both")
    ap.add_argument("--port", type=int, default=18083)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--replace-arg", action="append", default=[])
    ap.add_argument("--skip-greedy", action="store_true")
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()

    modes = ["mtp", "dflash2"] if args.mode == "both" else [args.mode]
    for m in modes:
        run_one_mode(args, m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
