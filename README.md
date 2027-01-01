# strata-ada-vl: RTX 4090 (`sm_89`) Custom Engine for Qwen4-35B-A3B

> **Pure C++/CUDA Engine Repository** (v13 / `0.1.78-rtx4090-ada-v13`, Engine dev `v13.5 Final`, built on [Niko1221/Strata](https://github.com/Niko1221/Strata)). Frontend (`app/`), CLI wrappers, and unrelated tooling are stripped. Engineered for **NVIDIA RTX 4090 (Ada Lovelace, `sm_89`, 24 GiB GDDR6X, 128 SMs, 72 MiB L2)** + **AMD Ryzen 9 5950X (16C/32T Zen 3, 64 GiB DDR4)** running **100% lossless Qwen4-35B-A3B `UD-Q8_K_XL` & `UD-Q4_K_XL`** at **`1M` context (`1048576` + YaRN 4x) / `128K` output** with **3-Layer Hot-Swap Substrate (`strata-substrate.exe` + `strata-host.exe` + `strata-runtime.dll`)**, **Native `FP32xBF16` 4-Row/CTA output head**, **`STRNGR01` persistent self-decaying N-gram with chain-policy gating**, **WDDM solo eager CUDA graph reserve**, **1M SGF main conversation + 8-slot Elastic concurrency**, **fused `k=16 + token_alpha` adaptive routing**, **1M fixed-VRAM GPU-Native SGF**, **official 2026-12-07 MTP**, **40.96 GB BF16 Engram PLE**, and **zero-defect / on-policy distilled DFlash2**.

---

## What's New in v13 (`v0.1.78-rtx4090-ada-v13` · Engine `v13.5 Final` · Hot-Swap Substrate + BF16 4-Row/CTA + `STRNGR01` Gating + WDDM Solo Graph Reserve)

`v13` (`v13.5-solo-opt`) builds directly on the `v13.4` L1/L2/L3 Hot-Swap Substrate release with targeted solo-inference kernel, speculative-gating, and WDDM VRAM admission hardening:

1. **Native `FP32xBF16` Output Head 4-Row/CTA `sm_89` Fast Path (`native_bf16.cu`):**
   - Adds an unrolled `__ldg` `float2` activation + `uint32_t` weight-pair fast path for `BLOCK_SIZE == 256 && !AUX && n_in == 2048` with `NT = 1` specialization for `T = 1` decode.
   - Auto-gates 4-row-per-CTA dispatch (`mmvf_rows_mode() == 2`, default) strictly to large vocab matrices (`n_out >= 16384`), reducing the 248,320-row LM head from `248,320 -> 62,080` CTAs (`4x` lower L2 activation traffic, `-5%..-18%` Q8 window latency) while preserving full `257`-CTA occupancy across all 40 `256`-row MoE routers on the 128-SM RTX 4090. Verified `0-ULP` (`max |err| = 6.730e-06`) across `STRATA_MMVF_ROWS=0 / default / 1`.

2. **`STRNGR01` Post-MTP Chain Policy & `lookup_size_mask` Gating (`generate.cpp`):**
   - Routes persistent `STRNGR01` post-MTP chains through `policy.chain()` and `lookup_size_mask`, eliminating unbudgeted runtime lazy CUDA graph captures (`2 -> 0`) and lifting N-gram chain accuracy (`50.6% -> 75.8%` on `Q4_K_XL`, `42.6% -> 71.7%` on `Q8_K_XL`).

3. **WDDM Solo Eager CUDA Graph Reserve (`generate.cpp`):**
   - Adds a pre-admission `+160 / +256 MiB` reserve before `auto_cache_slots()` on Windows WDDM `--serve` solo profiles so post-warmup `ready_free_vram_mib >= ready_floor_vram_mib` holds without sub-1 GiB WDDM paging cliffs (`L1/L2/L3` prototype verification `100%` PASS; `Q8_K_XL` `R=5` `143.11 tok/s` geomean / `w1 +6.7%`, `Q4_K_XL` `R=5` `245.19 tok/s` geomean / `min_vram 1,055 MiB`, `0` lazy graphs, `0` warnings).

4. **L1/L2/L3 Hot-Swap Substrate Architecture (`strata-substrate.exe` / `strata-host.exe` / `strata-runtime.dll`):**
   - **L1 (`BumpPacker` & `AdmissionLedger`):** Lockstep VRAM packing, 26-graph WDDM capture cap, `STRBAK01` `6.00 GiB` baked GPU cache, and pre-ready CUDA graph warmup.
   - **L2 (`strata-substrate.exe`):** Win32 named shared-memory zero-copy RAM daemon (`STRSUB01` bulk DMA, double-buffered 2x4 MiB pinned ring DMA, `PrefetchVirtualMemory` ReadOnly direct DMA) surviving engine restarts.
   - **L3 (`strata-host.exe` + `strata-runtime.dll`):** Persistent single-CUDA-context VRAM shell with `SegPool` RAII, millisecond-scale runtime DLL hot-swap (`~181 ms`), and O(1) reload.

5. **`STRNGR01` Persistent Self-Decaying N-gram (`--ngram-mmap`, `--ngram-update`) & 8-Slot Elastic Concurrency:**
   - Win32 named-mutex safe persistent mmap drafting, dual-source `SuffixDrafter` lookup, rejection decay, `BGEN` passive online learning, and `1M` SGF main conversation + up to `8` concurrent Elastic subagent slots (`--batch-max-context`, `--batch-kv-resident`).

### Binary Checksums (`v13_5_solo_opt`)
- `strata.exe` (`44,915,200 B`): `d1e7e32d2b71123cb7ea84caa06fb985beb3f647364fc960f3299f8f6440d898`
- `strata-host.exe` (`97,792 B`): `2d6e76a321dfc5b98a24ed18442f095498e1072fc149c16205d470b194a8f199`
- `strata-runtime.dll` (`44,923,904 B`): `b7f0221191a8720101a7028367fb4e6d3745438899b6fa6511c95d453c626209`
- `strata-substrate.exe` (`109,568 B`): `1e222a1382813b81d0739aa2629c8338bd87e9063dc08d6c25b1fd1bf8e17953`
- `draft_vocab.bin` (`425,196 B`): `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`

---

## Earlier: v11 (`v0.1.78-rtx4090-ada-v11` · Engine `v13.4`) & v12 (`v0.1.78-rtx4090-ada-v12` · Engine `v12.2 Final` on `engine-v12`)

- **v12 (`v0.1.78-rtx4090-ada-v12` on branch `engine-v12`):** Final standalone single-binary release of the `v12.x` line (`46c63f10d`), adding 1M SGF main + 8 concurrent Elastic subagent slots, upstream `0.2.38–0.2.41` backports, and instant startup.
- **v11 (`v0.1.78-rtx4090-ada-v11`):** Initial `v13.4` release introducing the L1/L2/L3 Hot-Swap Substrate, `STRNGR01` N-gram, and native BF16 output head.

---

## Previous: v10 (`v0.1.78-rtx4090-ada-v10` · Engine `v12` `d39a0a690` · 1M SGF Agent + 3-Layer AVX2 SGFq, Fused `k=16` Router & 5-Domain Formal Verification)

`v10` (`d39a0a690`, 39 pure `engine/` files over `v9 8900537b7`, `+4,381 / -252` lines) preserves **100% 0-ULP default compatibility** on `--kv-mode elastic --expert-topk 8 --moe-norm-mode stock` (`248,320` FP32 logits **`0` bit diffs**) and `--sgfq off` (**`0` bit diffs** vs omitted) while maturing GPU-Native 1M SGF (`--kv-mode sgf`) from experimental WIP to a formally verified 1M coding/long-context engine alongside `sm_89` fused `k=16` MTP speedups:

1. **Fused `k=16` MTP Router, Doorbell Empty-Slot Compaction & Lookup Window Masking:**
   - Wires fused `route_and_plan_256x16_ex` into `MtpDrafter` (`route_and_plan_16_test`: `3,024/3,024` 0-ULP checks), skips `id < 0` empty tail slots in `doorbell_publish_{res,value}_kernel` (`doorbell_compact_test`: `4/4`), and restricts CUDA Graph lookup window capture to `{1, 2, 3, 4, 5, 8, 12}` (`lookup_size_mask_test`: `6/6`) eliminating unused `T=16` capture overhead.
   - 5-round ABBA on adaptive `k=16` (`token_alpha`, `tau=0.08`): **`+1.30%` `dec4k` (`274.56 -> 278.14 tok/s`)** and **`+0.60%` `dec32k` (`253.47 -> 254.98 tok/s`)**, with `128/128` exact MTP parity.

2. **1M SGF `agent` Preset (`40K` Lossless Anchor), Sparse Snapshots & Multi-Turn Anchor Overlap Dedup (`Suite C 6/6`):**
   - Adds `--sgf-preset agent` (`53,504` fixed INT8 slots = `579.81 MiB` VRAM, `0.0 MiB` Host KV PCIe: `40,960` lossless `[anchor]` protecting large system prompts / tool schemas / core repo files + `8,192` lossless `[window]` + `2,048` `[gist]` + `2,048` `[recalled]`) plus sparse SGF conversation snapshots & rollback telemetry baseline reset (**`120/120`** logged turns with **`0`** negative deltas).
   - Caps rehydration anchor scan at `kSgfRehydrateSinkCap = 512` (cutting single-query rehydration prefill latency by `64%–71%`), deduplicates active `[recalled]` overlaps and cross-turn superseded anchor definitions inside `[512, n_anchor)` using NaN-safe finite `-80.0f` bias (`sgf_mask_anchor_ranges_kernel`), adds PascalCase type-annotation graph edges (`-> Type` / `: Type`) and `512`-token decode-drift window guard — achieving **`6/6` (100%)** on multi-turn cross-file Python/C++20 refactoring (`Suite C`, **`140.5–164.8 tok/s`**).

3. **3-Layer `{2,5,8}` 6-Index AVX2/FMA SGFq (`--sgfq on`) & Smooth Sublinear `128K–1M` Bias:**
   - Adds host-side normalized-BBox 6-index AVX2/FMA semantic retrieval with Cauchy-Schwarz branch-and-bound and a resident 5-thread fanout pool (`sgfq_index_test`: `8/8`, `1M` total host RAM **`78.00 MiB <= 256 MiB`**, parallel aggregation median **`1.882 ms <= 2.0 ms`**, AVX2 vs scalar max diff **`2.98e-7`**), causal multi-span rehydration packing, and query format-word anti-hijack (`sgf_orbital_test`: `10/10`).
   - Replaces the former `225K` hard bias cliff with smooth per-slot sublinear gist damping (`mass > 40`, `beta = 0.05`, preserving `Suite C` bit-exact for `mean_m <= 28`) and smooth sublinear recall bias (`knee = 64`, `alpha = 0.35`, `max = 0.80`) — eliminating safety refusals on `agent + sgfq` (**`0` refusals** across all 22 `128K–1M` tasks) and lifting `wide + sgfq` `1M` recall to **`4/4` (100%)**.

4. **5-Domain Bounded Formal Verification & Live RTX 4090 `sm_89` PTX Differential Audit (`0` Kernel Defects):**
   - Independently audited all 5 SGF correctness domains (`75.39M` 5-region ring-buffer mappings `0 OOB/aliasing`, SMEM tile/bitonic barrier epochs, `frame_pos` monotonicity, 64-way Split-K softmax, dual-KV-head `SgfAnchorMaskRanges` bounds with `0.0e0` GPU error, and `2,169`-point sublinear bias grid with max GPU diff `2.861e-6` / `5.960e-8`, `0` NaN/Inf).

### Verified v10 (`v12 d39a0a690`) Single-Binary Gate Results (RTX 4090 `sm_89`, `UD-Q8_K_XL` + BF16 PLE, `1M` Context)

| Configuration (Same Archived Binary `d39a0a690`, Isolated Spill Dir) | `128K` (7q) | `256K` (7q) | `512K` (4q) | `1M` (4q) | Suite B (22q) | Safety Refusals | Suite C Refactor (6q) | ZH Paraphrase (4q) | Median Decode (`128K–1M`) | Median Query Prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v9 / T07 `wide + sgfq` (baseline) | `3/7` | `4/7` | `3/4` | `2/4` | `12/22` | — | — | `4/4` | — | `860 ms` |
| **v10 `wide + sgfq` (`d39a0a690`)** | **`6/7`** | **`6/7`** | **`2/4`** | **`4/4` (100%)** | **`18/22`** | `1` | — | **`4/4`** (`rollback_clean`) | **`169.3 tok/s`** | **`741.0 ms`** |
| **v10 `agent + sgfq` (`d39a0a690`)** | **`7/7` (100%)** | **`7/7` (100%)** | **`3/4`** (`zh_config` PASS) | **`2/4`** | **`19/22`** | **`0`** | **`6/6` (100%, `140.5–164.8 t/s`)** | **`4/4`** (`rollback_clean`) | **`139.8 tok/s`** | **`1,219.5 ms`** |

- **Hard Safety & Fidelity Gates (`d39a0a690`, `STRATA_BUILD_TESTS=OFF`):** `6/6` unit tests PASS · `cuobjdump` **`38/38` SGF kernels `0 B STACK / 0 B LOCAL`** · `compute-sanitizer --tool memcheck` **`0 errors`** · `Elastic k=8` & `--sgfq off` **`0 bit_diffs` (`0-ULP`)** · `120/120` non-negative SGF telemetry · Peak VRAM `<= 22.8 GiB` (`>= 627 MiB` free on 24 GiB RTX 4090) · Binary size **`42.36 MiB` (`44,419,584 B`)**.

> **Recommended Mode Selection (v10 / Engine `v12 d39a0a690`):**
> - **Default Exact 1M (`--kv-mode elastic`, `k=8` 0-ULP or `k=16 + token_alpha + tau=0.08`):** Best for short/medium conversations (`<= 32K`) and strict verbatim full-document inspection.
> - **Long-Context Coding & Documents `50K–1M` (`--kv-mode sgf --sgf-preset agent --sgf-orbital on --sgfq on --vram-reserve-mib 640` [+ optional `k=16` adaptive `0.08`]):** Fixed `580 MiB` KV VRAM (`0 MiB` Host KV PCIe), `40K` lossless prefix anchor + `8K` lossless window, **`6/6` multi-turn cross-file refactor**, **`14/14` at `128K–256K`**, **`4/4` Chinese semantic paraphrase**, and **`~140–165 tok/s`** decode up to `1M`.

---

## Earlier Highlights (v9: `v0.1.78-rtx4090-ada-v9` · Engine `v11` `8900537b7` · Adaptive Top-K 16 `token_alpha` & Initial 1M SGF)

`v9` (`8900537b7`, 33 pure `engine/` files over `v8 a13774f26`, `+9,423 / -320` lines) preserves **100% 0-ULP default compatibility** on `--kv-mode elastic --expert-topk 8 --moe-norm-mode stock` (`7/7` `248,320` FP32 logits `0` bit diffs / `KL=0`, `5,861` boot expert slots, **0 slot loss**) while introducing two runtime-selectable architectural leaps designed to synergize on a 24 GiB RTX 4090:

1. **Wave 1 — Runtime MoE `Top-K 8->16` + Zero-Overhead *Watch Your Norms* Eq. 4 (`token_alpha`) + Entropy-Gated Adaptive `k in [8, 16]` + MTP Sync + Calibrated `k=16` Profile:**
   - Algebraically simplifies Watch Your Norms Eq. 4 (`token_alpha`) by reducing only `lane < 8` in `route_topk_logits_ex<256, 16>` (**0 extra `expf`, 0 shared-expert scaling**); entropy-gated tail ranks (`w_raw / denom8 < tau`) emit `ids = -1, weight = 0` and skip all PCIe/CPU/VRAM work.
   - Synchronizes `MtpDrafter` to `k=16 + token_alpha` (`STRATA_MTP_SYNC_TOPK=1`, `0-ULP / 128-128` verified vs `--draft none`) and ships calibrated `data/expert-profile-40x256-k16.bin` (`+4.87 pp` held-out `rank 9..16` hit rate, `4/4` positive live ABBA `+2.34%`, `70k_think +5.01%`).
   - **24-Task Verifiable Reasoning/Coding Suite (Python/C++20/Rust/SQLite execution + Math/FSM/JSON verifiers, BF16 PLE):**
     - Adaptive Pareto knee **`--expert-topk 16 --moe-norm-mode token_alpha --moe-adaptive-topk 0.08`** (`active_k = 12.17`) beats `v8 (k=8)` on every end-to-end axis: **`11/24 -> 13/24 (+8.34 pp)` accuracy**, **`-18.85%` mean thinking tokens (`-32.4%` both-pass)**, **`84.04% -> 85.16%` MTP acceptance**, **`270.51s -> 250.24s (-7.49%)` total wall time**, and **`24.59s -> 19.25s (-21.72%)` seconds per solved hard task**!

2. **Wave 2 — [Experimental / Unfinished WIP] Clean-Room 1M Fixed-VRAM GPU-Native SGF (`--kv-mode sgf`) + Coding-Aware Orbital Memory & KV Rehydration:**
   - Replaces 10-layer QSA 1M `idx_pooled` VMM, 1M YaRN RoPE tables, and Host INT8 KV PCIe streaming with a compact GPU-resident pre-RoPE Semantic Gravity Field (`wide 8,448` slots = `93.44 MiB` INT8; `compact 5,888` slots = `65.72 MiB` INT8; **`0.0 MiB` Host KV PCIe**).
   - **36 native `sm_89` SGF CUDA kernels (`0 B LOCAL / 0 B STACK`)**: FP16 Tensor Core `mma.sync.aligned.m16n8k16` SGF Prefill (`pf_512 = 1.414 ms`), 128-CTA `__dp4a` 4-bridge SMEM Absorb (`0.365–0.452 ms`), graph-capturable `NT=1..4` zero-inner-atomic Decode (`dec_T1 = 0.033 ms`, `dec_T4 = 0.067 ms`), balanced `[recalled]` `log_bias` (`STRATA_SGF_RECALL_BIAS_SCALE`), and automatic `640 MiB` Windows WDDM VRAM reserve eliminating WDDM paging.
   - **Pure host C++20 Coding-Aware Orbital Memory (`sgf_orbital.hpp/.cpp`)**: structural coding anchors, query-scoped update-overwrite chains, 1–2 hop symbol/variable expansion, and per-span GDN-clean KV Rehydration (`10.26–15.30 MiB` RAM at `1M` tokens, `0.022 ms` mean recall, `9/9` whitebox tests PASS).

> [!WARNING]
> **SGF (`--kv-mode sgf`) is currently an unfinished experimental preview (Work in Progress).**
> Standalone engine-side SGF is **not ready for production tool-calling agents or IDE workflows** without companion SGF-aware tooling and dynamic prompt/schema anchor protection:
> - **Lossy compression of large system prompts & tool schemas:** SGF currently keeps only a fixed `anchor_cap = 1,024` prefix tokens and a recent `4,096`-token window lossless, compressing middle tokens into gist buckets. Agent harnesses with large system prompts or tool schemas (`>4K–65K+` tokens) will have tool definitions compressed, causing the model to lose track of declared tool names or emit undeclared/malformed `<tool_call>` blocks.
> - **Multi-turn KV prefix cache disabled:** Regular prefix-cache checkpointing is currently disabled under `--kv-mode sgf`, so interleaved or multi-agent turns trigger full prompt re-prefill (`reused=0`).
> - **Production recommendation:** Keep `--kv-mode elastic` (`k=8` default `0-ULP`, or adaptive `Top-K 16` with `token_alpha` + `tau=0.08`) for all daily coding, IDE, and multi-agent workloads. Treat `--kv-mode sgf` strictly as an opt-in research/benchmark preview until companion SGF tooling and dynamic anchor protection are complete.

### Verified v9 (`v11 8900537b7`) `16K -> 1.01M` & Hard Reasoning Gains (vs `v8 / Elastic`)

| Metric (RTX 4090 `sm_89`, Lossless `UD-Q8_K_XL` + BF16 PLE, `1M` Logical Context) | Elastic `k=8` | **SGF `wide` `k=8` (WIP)** | Elastic `k=16 (tau=0.08)` | **SGF `wide` × `k=16 (tau=0.08)` (WIP)** |
|---|---:|---:|---:|---:|
| **Resident Q8 Expert Slots (`16K -> 1.01M`)** | `5,818 -> 5,293` | **`5,834` constant (`+541`)** | `5,818 -> 5,293` | **`5,821` constant (`+528`)** |
| **Host KV PCIe Traffic / Free RAM @ `1.01M`** | `2,255.8 MiB` / `4.61 GiB` | **`0.0 MiB` / `20.73 GiB` (`+15.9 GiB`)** | `1,304.0 MiB` / `4.25 GiB` | **`0.0 MiB` / `20.58 GiB` (`+15.9 GiB`)** |
| **Cold `1.01M` Prefill Speed** | `4,508.6 t/s` | **`7,603.5 t/s` (`+68.6%`, `9.5x` paper)** | `2,839.6 t/s` | **`6,993.1 t/s` (`+146.3% / 2.46x`)** |
| **`244K` / `512K` / `1.01M` Decode Speed** | `203.2 / 153.2 / 148.7` | `185.2` / **`174.4`** / **`196.5 (+32.2%)`** | `81.1 / 102.8 / 85.3` | **`147.6 (+82%)` / `139.7 (+36%)` / `153.8 (+80%)`** |
| **24-Task Hard Reasoning/Coding Suite** | `11/24` (`270.5s`, `24.6 s/slv`) | — | **`13/24` (`250.2s`, `19.3 s/slv`, `-18.9%` think)** | `11–13/24` (`180.9 t/s`, `254.5s`) |
| **`128K–1M` RULER (22 tasks) & `70K–180K` Refactor (6 tasks)** | **`21/22` (95.5%) / `6/6` (100%)** | `11/22` strict (`17/22` evidence; `4/4` multi-key) / **`5/6` (`rbs=0.5`, `3/3` C++20)** | `—` / `5/6` | `—` / `3–4/6` |
| **Hard Safety & Fidelity Gates (`8900537b7`)** | **7/7 `0-ULP / KL=0`** (`5,861` slots) | **`cuobjdump` 60 cubin / `0` LOCAL/STACK** | **`memcheck` `0 errors` (4 modes)** | **`sgf_field` + `sgf_orbital 9/9` PASS** |
| **Binary Size (`sm_89-real`)** | 47.29 MiB (`49,589,248 B`) | **48.11 MiB (`50,449,408 B`)** | — | **~5x smaller than stock** |

> **Recommended Mode Selection:**
> - **Default Exact 1M (`--kv-mode elastic`, 0-ULP) — Production Recommended:** Lossless exact KV + full multi-turn prefix cache reuse; best for strict exact needle retrieval (`95.5%` RULER `128K–1M`, `6/6` coding refactor) and reliable tool-calling agents.
> - **Smart Reasoning & Coding (`--kv-mode elastic --expert-topk 16 --moe-norm-mode token_alpha --moe-adaptive-topk 0.08 --expert-profile data/expert-profile-40x256-k16.bin`) — Production Recommended for AI Coding / Agents:** Lossless exact KV with higher accuracy (`+8.34 pp`), `-18.9%` thinking tokens, and `-21.7%` seconds per solved hard task.
> - **Experimental / Unfinished Preview — GPU-Native SGF (`--kv-mode sgf --sgf-preset wide --sgf-orbital on` [+ optional Top-K 16 adapt `0.08` & `STRATA_SGF_RECALL_BIAS_SCALE=0.5`]) — Benchmark Preview Only (Not Recommended for Tool-Calling Agents):** Constant `5,821–5,834` Q8 expert slots to `1.01M`, `0 MiB` Host KV PCIe, `+15.9 GiB` free RAM, `7.0K–7.6K tok/s` 1M prefill, and `154–197 tok/s` 1M decode — **currently incomplete** (fixed `1,024`-token anchor compresses large tool schemas, prefix cache disabled, requires companion SGF tooling before general agent use).

---

## Earlier Highlights (v8: `v0.1.78-rtx4090-ada-v8` · Engine `v10` `a13774f26` · BF16 Engram, Coding Profile & Distilled DFlash2 Edition)

`v8` (`a13774f26`, 8 pure `engine/` files changed over `v7 2dfd875`, `+545 / -97` lines) adds **lossless 40.96 GB BF16 Engram/PLE AVX2 + Clock RowCache**, **baked `sm_89` MTP VRAM/PCIe defaults (`+55.5` boot expert slots, `+100` slots @ `1.01M`)**, a **real routing-calibrated coding `expert-profile-40x256-coding.bin`** replacing the upstream uniform dummy placeholder, and **6 zero-defect DFlash2 engine fixes paired with an RTX 4090 on-policy distilled DFlash2 pack** — passing **`7/7` `248,320` FP32 logits `0-ULP / KL=0`**, **`0 errors` in full-engine elastic lifecycle `compute-sanitizer --tool memcheck` (`561.7 s`)**, **`cuobjdump --strict` (`59` `sm_89` cubins, `0` PTX/LOCAL/STACK)**, and **`90/90` DFlash2 requests with `ring missing == 0`**.

### Verified v8 (`v10 a13774f26`) vs v7 (`v9 2dfd875`) Bidirectional ABBA & 1M Ladder Gains

| AI-Coding 1M Workload Metric (Official MTP + BF16 PLE + Coding Profile, Zero Manual Env Vars) | v7 / Engine v9 (`2dfd875`) | **v8 / Engine v10 (`a13774f26`)** | Improvement |
|---|---:|---:|---:|
| **Boot / `1.01M` Resident Q8 Expert Slots** | `5,805.5` / `5,236` | **`5,861` / `5,336`** | **`+55.5` / `+100` slots** |
| **DirectServe · `15k_greedy` Decode / `cpu_ms`** | `163.15 t/s` / `4.59 ms` | **`183.10 t/s` / `2.27 ms`** | **`+12.23%` / `-50.65%`** |
| **DirectServe · `15k_think` / `15k_zh_think` Decode** | `183.05` / `194.60 t/s` | **`211.95` / `222.70 t/s`** | **`+15.79%` / `+14.44%`** |
| **DirectServe · `70k_nt` / `244k_nt` Decode** | `174.90` / `171.20 t/s` | **`190.75` / `180.90 t/s`** | **`+9.06%` / `+5.67%` (prefill `-0.8%`)** |
| **HTTP `multi_agent_70k` · `agent_decode` / `r2_e2e` / `overall_e2e`** | `169.44` / `83.87` / `32.16 t/s` | **`177.70` / `100.16` / `34.68 t/s`** | **`+4.88%` / `+19.44%` / `+7.82%`** |
| **HTTP `subagent_hetero_mix` · `agent_decode` / `r2_e2e` / `coder_r2_e2e`** | `193.69` / `103.98` / `74.10 t/s` | **`200.13` / `112.22` / `103.61 t/s`** | **`+3.32%` / `+7.92%` / `+39.82%`** |
| **Single-Process `15K -> 1.01M -> <15K` Ladder & Refill** | `5,236` slots / `97.2 ms` | **`123.4 t/s @ 1.01M` (`5,336` slots), `99.2 ms` Turn-1 refill** | **`0` restarts, `<100 ms` PASS** |
| **Optional Distilled DFlash2 (`native`, `5,968` slots = `+147` vs v7)** | Stock DF2: `169.8` `ma70k_r2` / `132.1` unseen | **`183.8` (`+8.27%`) / `151.4` (`+14.6%`, `283.5–286.1` 16K code)** | **`0-ULP` parity, `90/90` `ring missing=0`** |
| **Full-Vocab Logits (`7` Tiers × `248,320` FP32) & Safety** | Baseline | **`7/7` `0-ULP / KL=0`; `memcheck 0 errors` (`561.7 s`)** | **100% 0-ULP Lossless Q8** |
| **Binary Size (`sm_89-real`)** | 47.27 MiB (`49,566,208 B`) | **47.29 MiB (`49,589,248 B`)** | **~5x smaller than stock** |

### Key Changes Included in v8 (Engine `v10`, 8 Engine Files + Calibrated Coding Profile)
1. **Lossless `40.96 GB` BF16 Engram/PLE Engine Path (`ngram.cpp`, `ple_reader.cpp`):**
   - Adds bit-exact AVX2 `bf16_dequant_row` (`3.33–3.48x`), zero-churn reusable `gather_batch` scratch (`67K` prefill CPU `-47.8%`), inline `Job::Use`, and a 1-bit Clock `RowCache` (`-6.4%` SSD misses at `1M`). Under `--ple-io direct --ple-row-cache 1048576`, `67K` prefill runs `-1.49%` faster (`7,849 tok/s`) with `0 MiB` extra VRAM and `60/64` factual parity (`0` regressions).
2. **Baked `sm_89` MTP/PCIe Defaults & Calibrated Coding Profile (`mtp.cpp`, `nv_defaults.cpp`, `data/expert-profile-40x256-coding.bin`):**
   - Promotes `STRATA_MTP_Q4_EXPERTS=1` (`+30` slots), opt-in 0-ULP `STRATA_MTP_TRIM_Q8=1` (`+10` slots, with shared-drafter ownership fix), and `STRATA_PCIE_MIN1=1` as `sm_89` defaults.
   - Replaces the upstream 100% uniform dummy `expert-profile-40x256.bin` placeholder with `data/expert-profile-40x256-coding.bin` (lifting held-out cold-start expert hit rate from `56.82% -> 94.70%`, `+41.05% @ 1M`).
3. **Zero-Defect DFlash2 Hardening (`dflash2.hpp`, `dflash2.cpp`, `dflash2.cu`, `generate.cpp`):**
   - Fixes 6 DFlash2 correctness & concurrency defects: `vhead_bitplane` guard, default `STRATA_DF2_SPIN_WAIT=1` volatile/stream-ordering race, forked `tag_` race, lazy `exec_full_` mid-decode OOM graceful fallback, deferred/merged window holes, and `--draft-tap block-input` mismatch warning (`90/90` requests verified `ring missing == 0`).
   - Standalone Release asset `qwen4-35b-a3b-dflash2-v10-distill.q4_0-selq4.pack` (`222.6 MB`) provides an optional on-policy distilled DFlash2 drafter (`QAT-Q4 + 50/50 WiSE-FT` against lossless `UD-Q8_K_XL + BF16 PLE`) for high-speed `5,968`-slot coding workflows (`STRATA_DF2_HEAD=native --draft dflash2 --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35`).

---

## Earlier Highlights (v7: `v0.1.78-rtx4090-ada-v7` · Engine `v9` `2dfd875` · Multi-Agent & Tiered `sm_89` 0-ULP Edition)

`v7` (`2dfd875`) builds on `v6`'s Hybrid Elastic 1M foundation to deliver **universal AI coding multi-agent acceleration (both shared-prefix and heterogeneous-prefix subagents)** plus **per-tier `sm_89` 0-ULP CUDA optimizations across `16K..1M`** — with **0 expert-slot loss (`5,762–5,783` boot slots)**, **`7/7` `248,320` FP32 logits `0-ULP / KL=0`**, **`6/6` (`1,536/1,536` tok) official Thinking/Non-Thinking/Greedy sampling exact match**, **`16/16` `174K` unaligned parity**, and **`0 errors` in full-engine elastic lifecycle `compute-sanitizer --tool memcheck` (`547.3s`)**.

### Verified v7 (`v9 2dfd875`) vs v6 (`v8 fbebc72`) Bidirectional ABBA & 1M Ladder Gains

| AI-Coding 1M Workload Metric (Official MTP, Zero Manual Env Vars) | v6 / Engine v8 (`fbebc72`) | **v7 / Engine v9 (`2dfd875`)** | Improvement |
|---|---:|---:|---:|
| **Multi-Agent Shared-Prefix (`4×70K` + `<2.2K` side) · Trim / Grow / Refill** | `4` / `4` / `292.0 ms` | **`0` / `1` / `0.0 ms`** | **-100% / -75% / -100%** |
| **Multi-Agent Shared-Prefix · Side TTFT / R2 Inc Prefill / R2 TTFT** | `782.9` / `455.9` / `566.1 ms` | **`636.3` / `411.2` / `530.2 ms`** | **-18.73% / -9.79% (-38.7% under RAM pressure) / -6.34%** |
| **Heterogeneous Subagents (`115K` Main + `0`-share `35K` Reviewer + `50K` Coder + `<2K`)** | `4` trims, `837.0 ms` side | **`2` trims (`-50%`), `728.9 ms` side (`-12.92%`)** | **0-share Reviewer: `-15.38%` prefill, `+8.13%` E2E; overall R2 E2E `+5.54%`** |
| **Short & Mid Decode (`15k_greedy` / `70k_nt` Prod ABBA)** | `171.0` / `181.3 t/s` | **`177.6` / `192.6 t/s`** | **+3.86% / +6.26% (`ms/win -4.76%`)** |
| **Official Sampling Golden Parity (`6×256` @ `seed=42`, `15K/70K`)** | `156.1–180.2 t/s` | **`172.1–191.9 t/s` (`6/6` exact token match)** | **+1.0% to +10.4% on all 6/6 modes** |
| **174K Tool Loop (`inc_decode` / `think_decode` / `inc_e2e`)** | `176.1` / `166.3 t/s` | **`185.9` / `192.1 t/s`** | **+5.58% / +15.54% / +23.88%** |
| **244K Long-Context Prod ABBA (`244k_nt`)** | `159.3 t/s` | **`177.0 t/s`** (`ms/win -11.64%`, `gpu_wait -12.78%`) | **+11.11%** |
| **418K Deep Context (`deep` ABBA / `418k_nt` `gpu_wait`)** | `147.0 t/s` | **`163.2 t/s`** (`ms/win -10.53%`, `gpu_wait -17.07%`) | **+11.02%** |
| **1.01M (`1,011,806` tok) Single-Process Elastic Ladder Decode** | `101.8 t/s` | **`159.2 t/s`** (`kv_hit 95.03%`, `5,236` slots) | **+56.4%!!** |
| **1.01M -> 12K Turn-1 Shrink Refill & Graph Recaptures** | `94.9 ms` (`5,758` slots) | **`97.2 ms` (`5,762/5,762` slots, `0` KV miss, `0` drops)** | **`<100 ms` PASS** |
| **Full-Vocab Logits (`7` Tiers × `248,320` FP32) & `174K` Parity** | Baseline | **`7/7` `0-ULP / KL=0` & `16/16` `p0%4` BIT-EXACT** | **100% 0-ULP Lossless Q8** |
| **Memory & Kernel Safety (`cuobjdump` + `compute-sanitizer`)** | 59 cubins, 0 LOCAL | **59 cubins (`3,667` funcs), `0` PTX/LOCAL/STACK; `0` memcheck errors (`547.3s`)** | **0 expert-slot loss (`+5.51 MiB` `vhead`)** |
| **Binary Size (`sm_89-real`)** | 46.50 MiB (`48,762,368 B`) | **47.27 MiB (`49,566,208 B`)** | **~5x smaller than stock** |

### Key Changes Included in v7 (Engine `v9`, 24 Engine Files)
1. **Parked-Aware `HybridKvPolicy` Trim Debounce (`kv_grow_rules.hpp`, `generate.cpp`, `hybrid_kv_policy_test.cpp`):**
   - Debounces short (`<16K`) side-request trims (`STRATA_HYBRID_TRIM_DEBOUNCE=2`) whenever a `>=32K` conversation is parked in RAM or SSD (`cur_tier <= 4`, `<=256K`), eliminating multi-agent `128K <-> 16K` ping-pong (`4 -> 0`) while keeping `512K / 1M` on an immediate Turn-1 `<100 ms` bypass (`97.2 ms` full refill).
2. **CoW Physical RAM Accounting, Non-Destructive SSD Restore & `SPDLT1` Shared-Prefix Delta Spill (`conversation_*.hpp/.cpp`, `generate.cpp`):**
   - Fixes 4 compounding multi-agent cache bugs: deduplicates shared CoW segments in `ConversationCache::physical_bytes()`; drains async spill + runs private-first `evict_for_ram` (guarding CoW prefix donors) on SSD restore admission; prevents transient `SessionError::memory` from permanently unlinking valid SSD snapshots; adds internal `SPDLT1/SPBAS1` ref-counted shared-prefix delta spill with zero-copy RAM-donor CoW restore (`-72%` peak restore RAM).
3. **Selective Shared-Prefix Restore & `<=128K` Full-Coverage Prefill Resolve (`prefill.cpp`, `kv_stream.hpp/.cu`, `conversation_snapshot.cpp`, `generate.cpp`):**
   - Adds `kv_stream_invalidate_from` + bit-verified selective prefix-preserving host restore (`STRATA_SELECTIVE_RESTORE=1`), collapses `<=128K` prefill resolve micro-batches to `res_batch = T` (`STRATA_PF_FULL_RESOLVE=1`), overlaps `host_by_dma` on `m.kv_copy`, trims redundant `relayout()` syncs, and lowers minimum prefill loan chunk to `128` (`STRATA_LOAN_CHUNK_MIN=128`).
4. **`sm_89` 128K–1M Decode Top-K Occupancy & Intra-Graph Overlap (`qsa_select.cu`, `verify.cpp`, `kv_stream.cu`):**
   - Auto-enables 0-ULP CUDA-graph-safe `qsa_block_topk_split` on `sm_89` for `max_blocks >= 32768` (`128K+`, scaling from `1..4` CTAs to `132..516` CTAs across 128 SMs, cutting `scores+topk` `-34.6%..-74.4%` and boosting `1.01M` decode `+56.4%`) and moves `pjoin_` after `qsa_kv_resolve` (`STRATA_PJOIN_AFTER_RESOLVE=1`) to overlap `wq + RoPE` with PCIe KV fetch inside the graph.
5. **Zero-Extra-Weight-VRAM In-Place `vhead_bitplane` 4-Variant Graph Bank (`vhead_bitplane.hpp/.cu`, `native_head.hpp/.cpp`, `verify.hpp/.cpp`, `generate.cpp`, `vhead_bitplane_test.cpp`):**
   - Repacks the `540,344,320 B` Q8_0 LM head in-place (`[hi_tiled | lo_tiled | d_tiled]`, `0 B` extra weight VRAM, `+5.51 MiB` scratch, `0` expert-slot loss) after `MtpDrafter::load` with bit-exact `unpack_to_host`. Uses a 4-variant graph bank: pure greedy runs in-graph `vhead_bitplane_argmax` (`-0.24 ms/win`, `1.70x–1.81x` head speedup), while sampled/penalized requests run 1-pass coalesced in-graph 0-ULP `vhead_bitplane_full_logits` (`0.59 ms`, zero regression, `6/6` golden sampling exact match).
6. **0-ULP 128-SM 1-Wave / Zero-Atomic `hc_fused` & Async `PleJobRunner` (`fused_gr.cu`, `verify.hpp`, `verify.cpp`):**
   - Folds 4-row `inj` into `dim3(16, 8) = 128 CTAs` exact 1-wave `gr_down` (`T=1`, `STRATA_HC_1WAVE=1`) and fuses `gr_mid` into zero-atomic single-CTA `UP_COLS=32` INT8 TC `gr_up` (`STRATA_HC_UP32=1`, `+18.9%` `T=1` / `+4.7%..+9.2%` `T=2..4` in-graph, 0 spills, 0-ULP). Offloads L0 host `PleTable::gather_batch` to a persistent RAII-guarded `PleJobRunner` (`STRATA_PLE_ASYNC=1`) and replaces WDDM `cudaLaunchHostFunc` in `raise_flag_b_ordered` with a 1-thread device write kernel (`STRATA_VERIFY_DM_KERN=1`).

---

## Earlier Highlights (v6: `v0.1.78-rtx4090-ada-v6` · Engine `v8` `fbebc72` · Hybrid Elastic 1M Edition)

`v6` (`fbebc72`) introduces a **single-process, zero-restart, zero-CUDA-Graph-recapture Hybrid Elastic 1M Context architecture (Plan A + Plan B)** under locked **`1M` logical context (`--max-context 1048576 --rope-scaling yarn --rope-scale 4`), `128K` output (`max_tokens=131072`), INT8 KV, 100% lossless `UD-Q8_K_XL`, and official 2026-12-07 `MTP` (`--spec 3 --spec-min-p 0.5`)**.

Instead of statically reserving `~1.94 GiB` of 1M metadata/KV VRAM at startup while locking the GPU hot KV window to `32K`, `v6` dynamically maps 2 MiB-aligned CUDA VMM chunks across `16K..1M` metadata (`idx_pooled` + shared `YaRN RoPE cos/sin`) and resizes the resident GPU INT8 KV hot window (`16K <-> 32K <-> 64K <-> 128K`) in place via a device control slot (`kKvCtlActiveSlots`) with bidirectional zero-fragmentation VRAM lending against `ExpertCache`.

### Verified v6 (`v8 fbebc72`) vs v5 (`v7 3a14ffa`) Bidirectional ABBA & Elastic Ladder Gains

| AI-Coding 1M Workload Metric (Official MTP, Zero Manual Env Vars) | v5 / Engine v7 (`3a14ffa`) | **v6 / Engine v8 (`fbebc72`)** | Improvement |
|---|---:|---:|---:|
| **Short 15K Resident Expert Cache Slots (`expert_slots`)** | 5,247.5 | **5,764.5** | **+517 slots (+9.85%)** |
| **Short 15K Steady-State Decode (`15k_t2.decode_tps`)** | 172.90 t/s | **194.15 t/s** | **+12.29% (2/2 arms)** |
| **Short 15K Cold / Steady Prefill (`15k` / `15k_t2`)** | 1,948.5 / 219.0 ms | **1,808.5 / 201.5 ms** | **-7.19% / -7.99%** |
| **Mid 124K Steady KV Misses / PCIe KV Read (`124k_t2`)** | 57,766 / 232.7 MiB | **38,899.5 / 156.7 MiB** | **-32.66% (+112 exp slots)** |
| **Mid 124K Steady Decode / Prefill (`124k_t2`)** | 152.25 t/s / 216.5 ms | **157.55 t/s** (235.3 ladder) / **202.5 ms** | **+3.48% / -6.47%** |
| **174K Tool Loop Incremental Prefill (`+68` / `+180` / `+480` tok)** | 277.8 / 369.0 / 548.0 ms | **273.3 / 352.3 / 502.5 ms** | **-1.62% / -4.54% / -8.30%** |
| **174K Tool Loop E2E Throughput (`inc_e2e` / `nt_e2e` / `think_dec`)** | 60.53 / 63.12 / 175.84 | **63.43 / 67.49 / 179.70** | **+4.78% / +6.92% / +2.20%** |
| **174K 16-Turn Parity Cumulative PCIe KV Read / Hit Rate** | 8,654.9 MiB / 91.06% | **1,241.9 MiB / 98.72%** | **-85.65% (6.97x less PCIe)** |
| **418K Deep Context Decode / KV Traffic (`kv_mib_per_tok`)** | 150.20 t/s / 4.42 MiB/tok | **158.39 t/s / 2.66 MiB/tok** | **+5.45% / -39.80%** |
| **Multi-Session Thrash (174K Main vs 10x 3K Side) · Spills / Side TTFT** | 0 / 0 · 990.8 ms | **0 / 0 · 965.2 ms** (`main_switch` 1,048 ms, 4.04x vs v4) | **0 SSD spills, -2.59% side** |
| **Single-Process `15K -> 1.01M -> <15K` Ladder & Refill** | Static `32K` window | **`1,011,970` tok (`164.2 t/s`), `0` restarts, `0` graph recaptures** | **`96.8–97.6 ms` full refill to 5,768 slots** |
| **Full-Vocab Logits Parity (`7` Tiers × `248,320` FP32 = `1,738,240`)** | Baseline | **`7/7` tiers: `0` bit diffs, `max_ulp=0`, `KL=0.0`** | **100% 0-ULP Lossless Q8** |
| **Memory & Kernel Safety (`memcheck` + `cuobjdump`)** | 59 cubins, 0 LOCAL | **0 errors (4/4 GPU unit + full-engine lifecycle), 0 reg/stack delta** | **3 tiny control kernels (`26/24/8r, 0S/0L`)** |
| **Binary Size (`sm_89-real`)** | 46.44 MiB (`48,699,392 B`) | **46.50 MiB (`48,762,368 B`)** | **5x smaller than stock** |

> **Hot-window cap decision (`128K` vs `256K` ABBA at `244K`):** Raising `STRATA_HYBRID_MAX_VRAM_CELLS` to `262144` (`256K`) sacrificed `-405.5` resident MoE expert slots (`-7.66%`), regressed `244K` prefill (`+5.30%`) and decode (`-4.87%`), and slowed `508K` mid-shrink refill `5.7x` (`15.45 -> 88.20 ms`). Production default stays **`128K` (`131072`)** while keeping the env var overrideable.
> **64 GiB Host RAM note for full `1.01M` (`>900K`) turns:** Under default `--ram-keep-gib 8` with ~16 GiB background desktop usage, `conversation_growth_admit` cleanly caps Host KV growth before OOM (default reaches `560K` / full `1M` VRAM VMM tier). Setting `STRATA_RAM_KEEP_GIB=14` unlocks full **`1,011,970`-token (`1.01M`)** turns (`164.2 tok/s`, `5.35 GiB` free RAM).

### Key Changes Included in v6 (Engine `v8` = Hybrid Elastic 1M, 12 Engine Files)
1. **Plan A — 2 MiB VMM Elastic Metadata & `HybridKvPolicy` (`kv_grow_rules.hpp`, `layer.hpp`, `layer.cpp`, `hybrid_kv_policy_test.cpp`):**
   - Replaces static `1M` allocations of 10-layer `idx_pooled` (`20 MiB/16K`) and shared `YaRN RoPE cos/sin` (`4 MiB/16K`) with `16K`-stepped CUDA VMM mappings, starting at `184 MiB` total VMM (`16K` meta + `16K` hot KV) and returning **+517 resident MoE expert slots** (`~1.68 GiB`) at short context.
2. **Plan B — 1-Graph Zero-Recapture Dynamic Hot KV Window (`kv_stream.hpp`, `kv_stream.cu`, `prefill.cpp`, `kv_stream_parity.cpp`):**
   - Promotes `KvStreamMap::slots` to a persistent device control slot (`kKvCtlActiveSlots`) preserved across `kv_stream_reset`, with lightweight `grow_slots_kernel` (`26r/0S/0L`), `shrink_slots_kernel` (`24r/0S/0L`), and `set_active_slots_kernel` (`8r/0S/0L`) so `16K <-> 32K <-> 64K <-> 128K` hot-window transitions reuse the single captured CUDA Graph with **0 recaptures** and M3 incremental prefill computes live `B_res` from `active_slots`.
3. **Bidirectional Zero-Fragmentation VMM Lending & Snapshot VA Fences (`generate.cpp`, `conversation_snapshot.cpp`, `conversation_state.cpp`, `conversation_validation_test.cpp`):**
   - Coordinates `ExpertCache` chunk lending/returning with mid-range shrink-before-grow (`128K -> 64K -> 32K` at `512K`/`1M`, refilling `+80` experts in `14.9 ms`) and full `<15K` reset refill (`5,243 -> 5,768` slots in `96.8–97.6 ms`), while keeping `STRATA_KV_HOST_GROW` lazy `0.357 GiB` startup intact and clamping M2 park/restore transfers to mapped VMM bounds (`1,001/1,001` validation tests PASS).

---

## Earlier Highlights (v5: `v0.1.78-rtx4090-ada-v5`, Engine `v7` `3a14ffa`)

`v5` (`3a14ffa`) targets **real AI coding agent workloads** (DSH / Claude Code / OpenCode style deep multi-turn tool loops & side-request interleaving) under locked **`1M` context (`--max-context 1048576 --rope-scaling yarn --rope-scale 4`), `128K` output (`max_tokens=131072`), INT8 KV (`--kv-resident 32768`), 100% lossless `UD-Q8_K_XL`, and official 2026-12-07 `MTP` (`--spec 3 --spec-min-p 0.5`)**.

### Verified v5 (`v7 3a14ffa`) vs v4 (`v6.1 eca7934`) Bidirectional ABBA Gains

| AI-Coding 1M Workload Metric (Official MTP, Zero Manual Env Vars) | v4 (`eca7934`) | **v5 / Engine v7 (`3a14ffa`)** | Improvement |
|---|---:|---:|---:|
| **Multi-Session Thrash (174K Main vs 10x 3K Side Reqs) · Main Switch TTFT** | 4,233.4 ms | **890.5 ms** | **-78.97% (4.75x faster)** |
| **Multi-Session Thrash · SSD Spills / SSD Read-Backs** | 10 / 2 (`11.7 s` total) | **0 / 0 (`0.0 ms`)** | **-100% eliminated** |
| **Multi-Session Thrash · Total Park Time / Side-Req TTFT** | 765.8 / 1,096.0 ms | **581.7 / 993.2 ms** | **-24.0% / -9.4%** |
| **418K Deep Context · Incremental Tool Prefill (`~70` new tok) / TTFT** | 447.5 / 985.0 ms | **214.5 / 746.4 ms** | **-52.1% (2.09x) / -24.2%** |
| **174K Tool Loop · Incremental Prefill (`+68` / `+180` / `+480` new tok)** | 341.0 / 522.8 / 657.0 ms | **267.5 / 389.0 / 582.5 ms** | **-21.6% / -25.6% / -11.3%** |
| **174K Tool Loop · Incremental TTFT (`+68` / `+180` / `+480`)** | 585.9 / 765.9 / 914.9 ms | **511.3 / 630.3 / 831.3 ms** | **-12.7% / -17.7% / -9.1%** |
| **174K Branch-Rewind Re-Park & Incremental Prefill (`par_1..3_d40`)** | 1,098.7 ms | **533.7 ms** | **-51.4% (2.06x faster)** |
| **174K Tool Loop Decode / 418K Peak Free RAM** | 180.9 t/s / 7.16–7.47 GiB | **180.5 t/s / 7.44–7.56 GiB** | **Flat decode, 0 OOM** |
| **Lossless Parity (`256`-tok 1M CLI + `16/16` 174K Unaligned `p0%4` Serve)** | `6d7e42bc...` | **100% Bit-Exact SHA Match (16/16)** | **0 diffs, 100% Lossless Q8** |
| **`sm_89` Kernels (`cuobjdump` vs v4)** | 59 cubins, 0 LOCAL, 534 stack | **59 cubins, 0 PTX, 0 LOCAL, 0 stack delta** | **`kv_append_kernel` 32r/0S/0L** |
| **Binary Size (`sm_89-real`)** | 46.42 MiB | **46.44 MiB (`48,699,392 B`)** | **5x smaller than stock** |

### Key Changes Included in v5 (Engine `v7` = M2 + M3)
1. **Incremental Prefill On-Demand `kv_stream_resolve` & Resident-First `fz_staged` (`prefill.cpp`, `kernels.cu`, `kernels.hpp`, `kv_host_dma_parity.cpp`):**
   - For streamed INT8/FP16 incremental chunks (`T <= 2048`), replaces the upfront `1,056 MiB` 1M staging loan + full-history `[0, p0)` KV DMA with a compact `<=2.2 MiB` staging window (handling unaligned `p0 % 4 != 0` boundary pages cleanly) + `15`-query micro-batched `kv_stream_resolve` (`0` VRAM overflow at `--kv-resident 32768`) + `sel_batch = min(64, T)` (cutting borrowed expert slots by ~400/turn).
   - Partitions `fz_staged` experts resident-first so VRAM-resident MoE compute overlaps immediately with the first 16 streamed PCIe H2D transfers (`100%` bit-exact; verified by GPU `kv_host_dma_parity` and `16/16` unaligned `p0%4` serve parity).
2. **Value-Protected 1M `ConversationCache`, CoW Prefix Sharing & `WindowsSegmentPoolOs` (`conversation_*.hpp/.cpp`, `generate.cpp`):**
   - Protects long coding sessions (`>=16K`) against eviction by short `<8K` side requests (summaries/titles), enforces an `8192`-token SSD spill floor (`SpillCost::kMinSpillTokens`), raises auto cache budget to `60% / 12 GiB` with `evict_for_growth` safety, adds CoW shared read-only prefix segments for borrows/rewinds (`-51.4%` branch rewind time), and implements real Win32 `VirtualAlloc` warm `WindowsSegmentPoolOs` (`8/8` CPU whitebox suites, `19,544+` checks PASS).
3. **Installer Polish (`scripts/install_4090.ps1`):** Writes Strata Desktop JSON config as clean UTF-8 without BOM on PowerShell 5.1.

---

## Earlier Highlights (v4: `v0.1.78-rtx4090-ada-v4`, Engine `v6.1` `eca7934`)

`v4` consolidates our validated `v4`–`v6.1` engineering stack (`12` commits over `v3`, `0` target-model quantization or pruning, **`0` differing values across `63,569,920` full-vocab FP32 logits vs `v3`**):

### Verified v4 vs v3 Gains (Windows 11 WDDM, RTX 4090 24 GiB + 64 GiB RAM, Zero Manual Env Vars)

| Metric | strata-ada-vl v3 | **strata-ada-vl v4 (`eca7934`)** | Improvement |
|---|---:|---:|---:|
| **10.6K Cross-Conversation Switch TTFT (DFlash2)** | 1,668 ms | **174–182 ms** | **~9.1x–9.6x faster** |
| **10.6K Cross-Conversation Switch TTFT (MTP)** | 1,706 ms | **171–175 ms** | **~9.8x–10.0x faster** |
| **70K Cached Conversation Switch TTFT (DFlash2 / MTP)** | 8,046 / 8,229 ms | **192 / 198 ms** (`69,882` reused) | **~41.5x–41.9x faster** |
| **Lowest Free System RAM (1M Context Session)** | 7.1–8.1 GiB | **17.5–17.8 GiB** | **+~10 GiB RAM freed** |
| **Automatic `ConversationCache` Budget (64 GiB RAM)** | Disabled / starved | **Auto 3.5–4.3 GiB (4 slots)** | **Unlocked out of the box** |
| **Cold Startup Time (DFlash2 / MTP)** | 22.30 / 23.81 s | **20.29 / 21.84 s** | **-2.0s faster** |
| **70K Host Snapshot Parking** | 609 ms | **112 ms** | **5.4x faster** |
| **Suffix Drafter Reset Overhead** | 11.9 ms | **0.0003 ms** (generation-stamped) | **Eliminated** |
| **`sm_89` Kernels (`copy_kernel` / `copy_groups_kernel` Stack)** | 88 B (536 non-zero funcs) | **0 B (534 non-zero funcs, 0 LOCAL)** | **-88 B stack spill** |
| **Full-Vocab Logits Parity vs v3 (`256 x 248,320` FP32)** | Baseline | **0 / 63,569,920 diffs (KL = 0, DF2 & MTP)** | **100% Lossless Q8_0** |
| **256-tok Deterministic CLI (`@5300` slots, DF2 & MTP)** | `e6ace0b4b70a` | **`e6ace0b4b70a` (256/256 exact)** | **Bitwise match** |
| **Binary Size (`sm_89-real`)** | 46.40 MiB | **46.42 MiB (`48,673,280 B`)** | **5x smaller than stock 232.4 MiB** |

### Key Changes Included in v4
1. **On-Demand Growable Streamed INT8 Host KV (`kv_stream.cu`, `kv_q8.cu`, `session.cpp`, `generate.cpp`):**
   - Replaces eager upfront host KV allocation for 1M-context Windows sessions with on-demand paged growth and verified host-alias parking, freeing **~10 GiB RAM** and automatically unlocking multi-gigabyte `ConversationCache` for **9x–42x faster** cross-conversation switching (`144/144` exact labels in v6 switch tests + `24/24` smoke in v6.1).
   - Also eliminates `88 B -> 0 B` CUDA stack frames in `copy_kernel` and `copy_groups_kernel`.
2. **Faster Cold Startup via On-GPU BF16->Q8_0 Arena Conversion (`native_dense.cpp`, `nv_defaults.cpp`):**
   - Streams `250` BF16 dense projections through aligned direct reads into existing CUDA Q8_0 conversion (`0`-byte Q8 parity), cutting cold startup by **~2.0s** on both DFlash2 and MTP.
3. **Generation-Stamped Suffix Table Reset (`suffix_drafter.hpp`, `suffix_drafter.cpp`):**
   - Replaces full table zeroing on reset (`11.9 ms`) with O(1) generation invalidation (`0.0003 ms`).
4. **Hardened Stability, Corruption Recovery & Crash Safety (`v5` + `v6.1`):**
   - **Win32 `DirectFile::close()` `CancelIoEx` Drain (`direct_file.cpp`):** Safely drains cancelled async reads before handle teardown.
   - **Low-Memory Reclaim Before Growth Refusal (`conversation_memory.hpp`, `generate.cpp`):** Reclaims completed spill images and fences/drains idle pools via zero-allocation `swap` before re-sampling actual OS free RAM, keeping the `2,560 MiB` safety reserve intact.
   - **Pre-Flight Persistent Cache Verification & Graceful Fallback (`conversation_spill.hpp`, `conversation_cache.hpp`, `conversation_snapshot.hpp`, `conversation_state.cpp`, `generate.cpp`):** Validates index bounds, checksums, prefix match, and per-layer physical `host_cells` before writing live session state; corrupted/truncated/mismatched `.session` pairs are discarded with a warning and fall back smoothly to re-prefill without crashing or exiting (live-verified on RTX 4090 with truncated 32B and mismatched index/image injections). Startup index OOM safely disables the SSD tier without deleting user files.
   - **Exception-Safe Host Snapshot Worker Pool (`conversation_host_copy.hpp`, `conversation_snapshot.cpp`):** Constructs ownership before launching workers; on partial thread-launch failure (`std::system_error`), RAII joins started threads and transparently falls back to synchronous copy with zero `std::terminate` (fault-injected across workers `k=1..7`).

---

## Verified Decode & Prefill Benchmarks (2-Round Counter-Balanced A/B vs Stock `0.1.77`)

> Single-turn decode and cold prefill performance in `v4` stays on par with `v3` (`59/59` `sm_89` cubins verified, `0` logits divergence across `63.5M` values); `v4` adds the `-2.0s` startup, `9x–42x` cached conversation switch TTFT, `+~10 GiB` RAM savings, and stability hardening above.

**Test rig:** RTX 4090 (24 GiB, PCIe Gen4 x16, Windows 11 WDDM, CUDA 13.4) + AMD Ryzen 9 5950X (64 GiB DDR4) + Gen4 NVMe (`--ple-io direct`, 0 extra RAM).
**Model & setup:** `Qwen4-35B-A3B UD-Q8_K_XL` (`31.88 GiB` Q8_0 routed experts, `--max-context 1048576`, `--kv-resident 32768`, `--kv int8`, `--prefill 8192`, **zero manual env vars**).
**Protocol:** Strict 2-round counter-balanced alternating order (`R1: stock -> v2 -> v3`, `R2: v3 -> v2 -> stock`) across both drafters (12 full `--serve` suites, 0 errors). Official Qwen4 sampling presets from `qwen4_dialect.py`:
- **Official Non-Thinking:** `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`
- **Official Thinking (`high`):** `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`

### 1. DFlash2 (`qwen4-35b-a3b-dflash2.q4_0-selq4.pack`, 2-Round Means)

| Metric | Stock `0.1.77` | strata-ada-vl v2 | **strata-ada-vl v3** | v3 vs Stock | v3 vs v2 |
|---|---:|---:|---:|---:|---:|
| Resident Expert Cache Auto Slots | 4,273 (90.2% hit) | 5,455 (96.9% hit) | **5,455 auto / 5,421-5,424 live (97.0% hit)** | **+1,148..1,182 (+27%)** | Same auto budget |
| Official Thinking Mean (Peak) | 187.70 t/s (208.4) | 244.03 t/s (281.6) | **246.35 t/s** (peak **282.3**) | **+31.2%** | **+1.0%** |
| Official Non-Thinking Mean (Peak) | 154.38 t/s (162.7) | 228.99 t/s (257.2) | **221.95 t/s** (peak **259.4**) | **+43.8%** | Sampling variance (-3.1%, see 0-ULP det below) |
| Greedy 6x256 Mean (Peak) | 156.91 t/s (176.4) | 227.33 t/s (266.0) | **227.06 t/s** (peak **266.9**) | **+44.7%** | **-0.1%** |
| 256-tok Deterministic 0-ULP (`@5300` slots) | — | 1033.55 ms (247.70 t/s) | **1028.05 ms (249.02 t/s)** (`e6ace0b4b70a`) | — | **-5.50 ms (+0.53%, 2/2 win)** |
| 4K Fresh Uncached Prefill (`--serve`) | 3,376.6 t/s | 3,926.7 t/s | **4,279.9 t/s** | **+26.8%** | **+9.0% (2/2 win)** |
| 16K Fresh Uncached Prefill (`--serve`) | 5,515.4 t/s | 6,536.9 t/s | **6,746.7 t/s** | **+22.3%** | **+3.2% (2/2 win)** |
| 4K / 16K Cold Zero-Repeat CLI Prefill | — | 4,158 / 7,153 t/s | **4,934 / 8,229..8,338 t/s** | — | **+18.6% / +15.0..16.6%** |

### 2. Official 2026-12-07 MTP (`e45bb9529f2e`, 2-Round Means)

| Metric | Stock `0.1.77` | strata-ada-vl v2 | **strata-ada-vl v3** | v3 vs Stock | v3 vs v2 |
|---|---:|---:|---:|---:|---:|
| Resident Expert Cache Auto Slots | 4,170-4,204 (89.6% hit) | 5,277-5,308 (96.3% hit) | **5,277-5,308 (96.4% hit)** | **+1,104 (+26.3%)** | Same auto budget |
| Official Thinking Mean (Peak) | 166.65 t/s (173.1) | 213.63 t/s (227.0) | **221.83 t/s** (peak **234.7**) | **+33.1%** | **+3.8% (2/2 win)** |
| Official Non-Thinking Mean (Peak) | 154.25 t/s (177.0) | 201.43 t/s (214.2) | **203.46 t/s** (peak **217.5**) | **+31.9%** | **+1.0% (2/2 win)** |
| Greedy 6x256 Mean (Peak) | 152.20 t/s (182.5) | 206.98 t/s (236.7) | **207.21 t/s** (peak **238.6**) | **+36.1%** | **+0.1%** |
| 256-tok Deterministic 0-ULP (`@5300` slots) | — | 1191.15 ms (214.92 t/s) | **1187.40 ms (215.60 t/s)** (`e6ace0b4b70a`) | — | **-3.75 ms (+0.32%, 2/2 win)** |
| 4K Fresh Uncached Prefill (`--serve`) | 3,414.7 t/s | 3,881.2 t/s | **4,234.6 t/s** | **+24.0%** | **+9.1% (2/2 win)** |
| 16K Fresh Uncached Prefill (`--serve`) | 5,556.0 t/s | 6,381.8 t/s | **6,672.5 t/s** | **+20.1%** | **+4.6% (2/2 win)** |

### 3. 58K Long-Context Needle Verification (`58,168` Prompt Tokens, Across 32K Resident KV Boundary)

| Drafter | Prompt Depth 50% (Non-Thinking) | Prompt Depth 85% (Thinking) | Result |
|---|---|---|---|
| **DFlash2** | prefill **4,720.0 t/s**, decode **118.6 t/s** (`ADA-4090-BLUE-FALCON-7391`) | prefill **4,669.5 t/s**, decode **161.0 t/s** (`ZEN3-5950X-GOLD-LOTUS-8842`) | **2/2 PASS** |
| **MTP** | prefill **4,627.7 t/s**, decode **141.6 t/s** (`ADA-4090-BLUE-FALCON-7391`) | prefill **4,567.6 t/s**, decode **159.6 t/s** (`ZEN3-5950X-GOLD-LOTUS-8842`) | **2/2 PASS** |

- **Binary Size (v4):** `46.42 MiB` (`48,673,280 B`, single-arch `sm_89-real`) vs `232.4 MiB` stock multi-arch (5x smaller).
- **Live Desktop Config Smoke (`drafting: "dflash2"`, zero manual env vars):** v4 (`eca7934`) deployed and verified (`17.29s` cold load + 64-tok CLI smoke, `4.71 tok/round` accepted); v3 baseline steady-state `201.0 t/s` Official Non-Thinking, **`285.1 t/s`** Official Thinking.

---

## Earlier Highlights (v3: All 0-ULP Bit-Exact, Zero Extra VRAM / RAM)

1. **Windows 12-Shard Lock-Free NVMe PLE Prefill Reader (`ple_reader.hpp`, `ple_reader.cpp`):**
   - Standalone NVMe lever (`bench_nvme_ple.cpp`) proved our Gen4 SSD physical ceiling is `725-730K IOPS` (`89.8 ms` / 65K reads), while stock single-mutex `DirectFile` + single IOCP worker stalled at `~260K IOPS` (`260-540 ms`, 25-27% of prefill).
   - Added a persistent `WinShardPool` (default `K=12` independent unbuffered `HANDLE` + `IOCP` + aligned 2-page slab shards, zero mutexes during I/O, parallel LBA bucketing + page dedup) and replaced 64-bit `DIV` in `RowCache` with a power-of-2 bitmask.
2. **Direct-IO `STRATA_PLE_COMPACT=1` GPU `IQ4_NL` Dequantization (`ngram.hpp`, `ngram.cpp`, `prefill.cpp`):**
   - Extended `PleTable::gather_raw_iq4nl` to support `PleIo::Direct` (previously returned `false` on Direct-IO despite `m.ple_raw_dev` already being allocated on `sm_89`), eliminating single-threaded CPU `IQ4_NL` decode of 65K-131K rows and shrinking H2D transfer 7.1x (`11.8 MB` vs `84 MB` per 8K chunk) with bit-exact GPU `ple_iq4nl_dequant`. Also unlocked dedup + 8-thread CPU decode in `gather_batch` for non-IQ4_NL tables on CUDA.
3. **Zero-VRAM `xn16` Stride Padding & Zen 3 Prefill Cache Tiling (`nv_defaults.cpp`, `kq_avx2.cpp`):**
   - Enabled `STRATA_HCD_EXACT=1` on `sm_89`: adds `+64` elements (`+128 B`) padding to borrowed `m.xn16` (`10304` vs `10240`, 0 B persistent VRAM), eliminating 20 KiB GDDR6X/L2 channel camping (`-27 ms` on 16K prefill, 0-ULP).
   - Added row-outer `nt > 8` tiling in `kq256_gu_rows` / `kq256_rows` (`kq_avx2.cpp`) to keep 5.4 KiB gate+up rows hot in Zen 3 L1D across all 16-32 prefill tokens instead of re-streaming from DDR4 every 8 tokens (`+4.1%..+8.1%` in 16T lever, 0-ULP).
4. **0-ULP `STRATA_FUSE_HITS=1` MoE Combine on CUDA (`elementwise.cu`, `native_moe.cu`, `verify.cpp`, `nv_defaults.cpp`):**
   - Eliminates 40 `moe_hit_add` launches/round and ~61 MB/round of wasted `parts_out` zero-fill/RMW traffic on GPU-hit rows via 128T `__syncthreads_or` `copy_rows_from_mapped_nozero` (`REG:18, STACK:0`) and warp-reduced `__reduce_or_sync` `combine_k10_vec4_hits` (`REG:40, STACK:0`).
5. **WDDM Graph Launch & Drafter Sync Optimizations (`host_graph_launch.hpp`, `mtp.cpp`, `dflash2.cu`, `dflash2.cpp`, `generate.cpp`):**
   - Persistent `PersistentGraphLauncher` worker (opt-in `STRATA_VERIFY_ASYNC_LAUNCH=1`), default `STRATA_MTP_PIPE_MINP=1` (pipelined burst launch + mapped spin, also supporting opt-in `STRATA_SPEC_COST=1`), default `STRATA_DF2_SPIN_WAIT=1` (mapped sentinel spin skipping WDDM `cudaStreamSynchronize` interrupt wakeup), default `STRATA_QFUSE_HC=1` on MTP (`-3.85 ms`, 2/2 win), and `sm_89` CLI `draft_conf=0.35` default.

---

## Core Engine Architecture (v1 + v2 + v3)

All target-model weights, dense projections, KV caches, and custom CUDA/AVX2 math kernels are **0-ULP lossless** (verified via 256-token deterministic greedy parity `e6ace0b4b70a` and `cuobjdump` 0-byte stack-spill audits).

### 1. VRAM Reclamation (+1,104 to +1,182 Resident Expert Slots vs Stock)
- **Dead BF16 Dense Weight Skip (`native_dense.cpp`):** Drops 2.62 GiB of duplicate BF16 tensors once quantized to Q8_0 (+845 slots).
- **Contiguous 256B-Aligned `NativeDense` CUDA Arena (`dense_arena.hpp`, `native_dense.cpp`):** Packs 496 dense projections into one arena to eliminate 2 MiB granule fragmentation (+581 MiB / +180 slots).
- **Tightened CUDA ABI Call Stack (`generate.cpp`):** `STRATA_CUDA_STACK_BYTES=256` default (+144 MiB / +45 slots).
- **Native DFlash2 131K Band & MTP Q4/Q5 (`dflash2.cpp`, `mtp.cpp`):** Zero-VRAM lossless target Q8_0 head with dynamic 131K band for DFlash2, and `STRATA_MTP_Q4=all` + `STRATA_MTP_Q4_EXPERTS=q5` + 106,299-token EN+ZH+CJK+Code `draft_vocab.bin` for MTP.

### 2. Windows WDDM / PCIe & Host-GPU Synchronization
- **Posted PCIe Doorbell Store + `float4` Coalesced Copy (`verify_kernels.cu`, `verify.cpp`)**
- **8-Block `L2::evict_first` `fetch_blobs` Overlap (`verify_kernels.cu`, `verify.cpp`):** Saturates 25.94 GB/s PCIe Gen4 x16 while keeping 93.75% of SMs free and preserving the 72 MiB L2 cache.
- **Cross-Stream `STRATA_VERIFY_QDEDUP=1` (`verify.cpp`, `native_mmvq.cu`)** + **0-ULP `STRATA_FUSE_HITS=1`** + **WDDM spin-waits (`STRATA_MTP_PIPE_MINP=1`, `STRATA_DF2_SPIN_WAIT=1`)**.

### 3. Custom Ada Lovelace (`sm_89`) CUDA Kernels & Zen 3 AVX2 Kernels
- **80-Launch Shared-Expert Tail Fusion (`shared_expert.cu`, `native_mmvq.cu`, `verify.cpp`)**
- **5-8 Column & Single-Pass `sm_89` Expert Kernels (`iq_kernels.cu`, `native_mmvq.cu`)**
- **In-Place `STRATA_HC_SOA128=1` & `STRATA_GDN_PIPE_T8=1` (`fused_gr.cu`, `q4_qsa_tc_bw.cu`)**
- **Prefill & Hardware E4M3 FP8 KV (`moe_fused_iq.cu`, `qsa_prompt_attn.cu`, `kv_fp8.hpp`, `dflash2.cu`)**
- **Zen 3 AVX2 `q8_0_dot_2r_nt` + `nt=1` `x4` + Row-Outer `nt>8` Prefill Tiling (`kq_dots_avx2.cpp`, `kq_avx2.cpp`, `native_expert.cpp`)**

---

## Baked Defaults & Kill Switches

All RTX 4090 optimizations activate automatically on `sm_89` 24 GiB GPUs with **zero manual environment variables**. Every optimization has an explicit runtime kill switch:

| Env Var | Effect |
|---|---|
| `STRATA_SM89_PERF=0` | Revert all baked `sm_89` v1/v2/v3 defaults |
| `STRATA_HYBRID_TRIM_DEBOUNCE=N` | Parked-aware hybrid trim debounce turns for `<=256K` tiers (default `2`; `0` = immediate trim; `512K/1M` always bypass on Turn 1) |
| `STRATA_SPILL_COW_DELTA=0` | Disable v7/v9 CoW physical RAM accounting & `SPDLT1` shared-prefix delta SSD spill/restore (default `1`) |
| `STRATA_SELECTIVE_RESTORE=0` | Disable v7/v9 bit-verified shared-prefix selective host/VRAM restore (default `1`) |
| `STRATA_PF_FULL_RESOLVE=0` / `STRATA_LOAN_CHUNK_MIN=256` | Disable v7/v9 `<=128K` `res_batch=T` full-coverage resolve / minimal `128`-tok prefill loan (default `1` / `128`) |
| `STRATA_TOPK_SPLIT=0` / `STRATA_PJOIN_AFTER_RESOLVE=0` | Disable v7/v9 `sm_89` multi-CTA decode Top-K split (`>=32768` blocks) / post-resolve `pjoin_` overlap (default auto / `1`) |
| `STRATA_VHEAD_INPLACE=0` | Disable v7/v9 zero-extra-weight-VRAM in-place bit-plane LM head & 4-variant graph bank (default `1` on `sm_89`) |
| `STRATA_HC_1WAVE=0` / `STRATA_HC_UP32=0` | Disable v7/v9 128-SM 1-wave `gr_down` / zero-atomic fused `gr_up` (default `1` / `1`) |
| `STRATA_PLE_ASYNC=0` / `STRATA_VERIFY_DM_KERN=0` | Disable v7/v9 persistent async `PleJobRunner` / device-kernel `dm_sync` (default `1` / `1`) |
| `STRATA_KV_SINK_BLOCKS=N` / `STRATA_KV_RECENCY_BLOCKS=N` | Opt-in 2-phase CLOCK sink/recency protection in blocks (default `0` / `0`) |
| `STRATA_HYBRID_ELASTIC=0` | Disable v6/v8 Hybrid Elastic 1M VMM & dynamic hot KV window (revert to static v5/v7 behavior; default `1` on `sm_89`) |
| `STRATA_HYBRID_MAX_VRAM_CELLS=N` | Override v6/v8 elastic GPU hot KV window cap in tokens (`32768`..`262144`, default `131072` = `128K`) |
| `STRATA_RAM_KEEP_GIB=N` | Reserve host RAM for OS + pinned Host KV growth (`14` unlocks full `1.01M` single-process turns on 64 GiB systems) |
| `STRATA_PF_KV_RESOLVE=0` | Disable v5/v7 compact on-demand `kv_stream_resolve` incremental prefill (default on for `T <= 2048`) |
| `STRATA_PF_FZ_RESFIRST=0` | Disable v5/v7 resident-first `fz_staged` prefill overlap |
| `STRATA_SHORT_READ=N` | Diagnostic override for small-prompt verify-window vs batched-prefill crossover (default `64`) |
| `STRATA_PLE_SHARDS=0` | Disable Windows 12-shard lock-free NVMe PLE batch reader (default 12) |
| `STRATA_PLE_COMPACT=0` | Disable Direct/Mmap GPU `IQ4_NL` PLE dequantization |
| `STRATA_HCD_EXACT=0` | Disable borrowed `m.xn16` +64 stride padding |
| `STRATA_FUSE_HITS=0` | Disable 0-ULP zero-skip MoE hit combine |
| `STRATA_MTP_PIPE_MINP=0` / `STRATA_DF2_SPIN_WAIT=0` | Disable WDDM drafter burst launch / mapped spin-wait |
| `STRATA_QFUSE_HC=0` | Disable MTP hyper-connection Q8_1 fusion |
| `STRATA_VERIFY_ASYNC_LAUNCH=1` | Opt-in persistent async verify `cudaGraphLaunch` worker |
| `STRATA_SPEC_COST=1` | Opt-in renewal-reward adaptive MTP window depth (works with pipelined burst) |
| `STRATA_ADAPT_FETCH=0` | Disable partial-VRAM adaptive fetch (for strict deterministic replay) |
| `STRATA_NATIVE_DENSE_ARENA=0` / `STRATA_CUDA_STACK_BYTES=0` | Revert VRAM arena / stack tightening |
| `STRATA_SH_TAIL_FUSE=0` / `STRATA_VERIFY_QDEDUP=0` / `STRATA_DOORBELL_STORE=0` | Revert v2 verify/PCIe fusions |
| `STRATA_Q8_2R_NT=0` | Revert Zen 3 AVX2 `q8_0_dot_2r_nt` CPU kernel |

---

## Quick Start (Windows + Strata Desktop)

### Option 1: Prebuilt Release (Fastest)
1. Download `strata-ada-vl-RTX4090-sm89-CUDA13.4-v9.zip` from [Releases](https://github.com/RAFOLIE/strata-ada-vl/releases) and extract it.
2. Run the non-destructive installer in PowerShell:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install_4090.ps1
   ```
   Installs into `%LOCALAPPDATA%\Strata\custom\q4_lite-4090\` (leaving official signed Strata components untouched and backing up your config automatically).
3. In Strata Desktop, click **Unload** (if loaded) and reload Qwen4-35B-A3B. Works seamlessly with both **MTP** (recommended) and **DFlash2** drafting.
   > **Note on KV mode:** Keep `--kv-mode elastic` (default `k=8`, or adaptive `Top-K 16` with `token_alpha` + `tau=0.08`) for daily and agentic coding use. Do **not** enable `--kv-mode sgf` for tool-calling agent harnesses yet — SGF is an unfinished experimental preview that still requires companion SGF tooling and dynamic tool-schema anchor protection.

### Option 2: Build from Source (MSVC 2022 + Ninja + CUDA 13.x)
```bat
scripts\build_4090.bat all
powershell -ExecutionPolicy Bypass -File scripts\install_4090.ps1
```

### One-Click Rollback
```powershell
powershell -ExecutionPolicy Bypass -File scripts\rollback_4090.ps1
```

---

## Repository Structure
- `engine/` - Standalone C++/CUDA engine source (`q4_lite` geometry)
- `data/` - `draft_vocab.bin` (106,299-token EN + CJK + Code MTP draft vocabulary), `expert-profile-40x256-coding.bin` (coding `k=8` routing profile), `expert-profile-40x256-k16.bin` (adaptive `k=16` routing profile)
- `scripts/` - `build_4090.bat`, `install_4090.ps1`, `rollback_4090.ps1`, `bench_dual_4090.py`, `bench_det_ab.py`, `bench_needle_32k.py`, `bench_official_sampling.py`
- `docs/` - Roofline analysis ([THEORY.md](docs/THEORY.md)) and decision trails: [v1](docs/decision.tsv), [v2](docs/decisions_v2.tsv), [v3](docs/decisions_v3.tsv), [v4](docs/decisions_v4.tsv), [v5](docs/decisions_v5.tsv), [v6](docs/decisions_v6.tsv), [v6.1](docs/decisions_v6_1.tsv), [v7](docs/decisions_v7.tsv), [v8](docs/decisions_v8.tsv), [v9](docs/decisions_v9.tsv), [v10](docs/decisions_v10.tsv), [v11](docs/decisions_v11.tsv)

## License
Based on [Niko1221/Strata](https://github.com/Niko1221/Strata). See [LICENSE](LICENSE) and [notices/](notices/) for license and third-party attribution details.
