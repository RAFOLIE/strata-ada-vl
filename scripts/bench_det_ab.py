#!/usr/bin/env python3
"""Fast deterministic 0-ULP parity & pure-GPU timing A/B lever for Strata RTX 4090."""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys

from pathlib import Path

STRATA_ROOT = Path(os.environ.get("STRATA_ROOT") or (Path.home() / "AppData" / "Local" / "Strata"))
MODELS_DIR = Path(os.environ.get("STRATA_MODELS_DIR", r"D:\models"))
REPO_ROOT = Path(__file__).resolve().parents[1]

DLL_DIR = str(STRATA_ROOT / "custom" / "q4_lite-4090")
DEFAULT_EXE = str(REPO_ROOT / "build-4090" / "strata.exe")

BASE_ARGS = [
    "--pack", str(MODELS_DIR / "packs" / "qwen4-35b-a3b-ud-q8_k_xl"),
    "--native", str(MODELS_DIR / "models" / "qwen4-35b-a3b" / "trunk40-UD-Q8_K_XL.gguf"),
    "--native-dense-gguf", str(MODELS_DIR / "models" / "qwen4-35b-a3b" / "trunk40-UD-Q8_K_XL.gguf"),
    "--ple-gguf", str(MODELS_DIR / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"),
    "--expert-profile", str(MODELS_DIR / "models" / "qwen4-35b-a3b" / "expert-profile-40x256.bin"),
    "--expert-cache", "auto",
    "--prefill", "8192",
    "--kv", "int8",
    "--max-context", "65536",
    "--kv-resident", "32768",
    "--vram-reserve-mib", "512",
    "--deterministic",
    "--tokens-file", str(REPO_ROOT / "real_prompt_ids.txt"),
]

MODE_ARGS = {
    "df2": [
        "--draft", "dflash2",
        "--draft-model", str(MODELS_DIR / "dflash2" / "qwen4-35b-a3b-dflash2.q4_0-selq4.pack"),
        "--draft-fallback", "none",
        "--mtp-draft-vocab", str(MODELS_DIR / "dflash2" / "draft_vocab.bin"),
        "--spec", "6",
        "--draft-conf", "0.35",
        "--draft-tap", "block-input",
    ],
    "mtp": [
        "--mtp", str(MODELS_DIR / "models" / "qwen4-35b-a3b" / "mtp-rt"),
        "--spec", "3",
        "--spec-min-p", "0.5",
    ],
}


def parse_arm(spec: str) -> tuple[str, str, dict[str, str], list[str]]:
    # Format: label[:K=V,K2=V2]  (special key EXE=... overrides binary, EXTRA=... appends CLI args split by space)
    if ":" in spec:
        label, rhs = spec.split(":", 1)
    else:
        label, rhs = spec, ""
    exe = DEFAULT_EXE
    env_add: dict[str, str] = {}
    cli_extra: list[str] = []
    if rhs.strip():
        for part in rhs.split(","):
            part = part.strip()
            if not part:
                continue
            k, v = part.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k == "EXE":
                exe = v
            elif k == "EXTRA":
                cli_extra.extend(v.split())
            else:
                env_add[k] = v
    return label.strip(), exe, env_add, cli_extra


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="df2,mtp")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--grep", default="")
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--slots", default="auto")
    ap.add_argument("arms", nargs="+")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    parsed = [parse_arm(a) for a in args.arms]

    for mode in modes:
        print(f"=== {mode.upper()} (gen={args.gen}, kv={args.kv}) ===", flush=True)
        ref_hash = None
        ref_ids = None
        for label, exe, env_add, cli_extra in parsed:
            cmd = [exe] + list(BASE_ARGS)
            if args.kv != "int8":
                idx = cmd.index("--kv")
                cmd[idx + 1] = args.kv
            if args.slots != "auto":
                idx = cmd.index("--expert-cache")
                cmd[idx + 1] = args.slots
            cmd += ["--max-new", str(args.gen)] + MODE_ARGS[mode] + cli_extra
            env = dict(os.environ)
            env["PATH"] = DLL_DIR + ";" + env.get("PATH", "")
            for k, v in env_add.items():
                if v == "__UNSET__":
                    env.pop(k, None)
                else:
                    env[k] = v
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            out = r.stdout
            err = r.stderr
            out_m = re.search(r"^output\s*:\s*(.*)$", out, re.MULTILINE)
            toks_str = out_m.group(1).strip() if out_m else ""
            cur_ids = toks_str.split()
            h = hashlib.sha256(toks_str.encode("utf-8")).hexdigest()[:12]
            if ref_hash is None:
                ref_hash = h
                ref_ids = cur_ids
                par = f"REF({len(cur_ids)})"
            elif h == ref_hash:
                par = f"MATCH({len(cur_ids)})"
            else:
                first_diff = next((i for i, (a, b) in enumerate(zip(ref_ids, cur_ids)) if a != b), min(len(ref_ids), len(cur_ids)))
                par = f"DIFF@{first_diff}"
            dec_m = re.search(r"decode\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s", out)
            if dec_m:
                dec_s = f"{dec_m.group(2)} ms ({dec_m.group(3)} tok/s)"
            else:
                dec_s = "(no decode line)"
            both = out + "\n" + err
            rd_m = re.search(r"verify\s+(\d+)\s+rounds[^\r\n]*?([\d.]+)\s+ms/round", both)
            if not rd_m:
                rd_m = re.search(r"(\d+)\s+rounds,\s+([\d.]+)\s+ms/round", both)
            rd_s = f" | {rd_m.group(1)}rd {rd_m.group(2)}ms/rd" if rd_m else ""
            slots_m = re.search(r"expert cache\s+(\d+)\s+slots", err)
            slots_s = f"slots={slots_m.group(1)}" if slots_m else ""
            extra_s = ""
            if args.grep:
                gl = [ln.strip() for ln in both.splitlines() if re.search(args.grep, ln)]
                if gl:
                    extra_s = " | " + " ; ".join(gl[:2])
            print(f"  {label:<18} rc={r.returncode} {par:<11} {h} | {slots_s} | {dec_s}{rd_s}{extra_s}", flush=True)
            if r.returncode != 0:
                print("  STDERR TAIL:", "\n".join(err.splitlines()[-10:]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
