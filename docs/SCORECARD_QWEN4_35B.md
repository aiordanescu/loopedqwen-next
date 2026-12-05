# `Looped-Qwen4-35B-A3B` (`v1.0`) — 8-Suite (`681`-Problem) Evaluation Scorecard

- **Base Model:** `Qwen/Qwen4-35B-A3B-FP8` (`model_type: qwen4_moe`, `40` layers, `hc_count = 4`, `hidden_size = 2048`, `256` routed experts + `1` shared expert, `10.2B` 3-gram PLE at `L2`)
- **Released Adapter:** [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`ckpt_best`, Step 40, Open-Channel Phase A — **`0` active LoRA weights**, pure `HCWorkspaceEntry` + `4` QSA `HCCrossPassMixers` at `L15, 19, 23, 27` over `Core = L12..27`)
- **Evaluation Protocol:** Symmetric `stop`-only grading across all arms on Hopper `H100` (`vLLM 0.19.1rc1` + `vllm_looped_qwen38`, `engram_config={"cpu_offload": True}`, `kv_cache_dtype="fp8"`, `indexer_kv_dtype="fp8"`, `max_tokens = 28,672` on coding/math reasoning suites).

---

## 1. Complete 8-Suite (`681`-Problem) Base Recurrence Comparison (`ω = 0`)

| Suite (`n`) | Stock `T=1` | `d=1` Control | Looped `T=2` | **Looped `T=3`** | $\Delta$ (`T=3 - T=1`) | Paired `T=3` vs `T=1` | `T=3` Mean Tokens (vs `T=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`livecodebench_v6`** (`60`) | `48.33%` (`29/60`) | `40.00%` (`24/60`) | `48.33%` (`29/60`) | **`66.67%` (`40/60`)** | **`+18.33 pp`** | **`+14 / -3` (`+11`)** | `12,670` (`-5.3%` vs `13,378`) |
| **`lcb_dsv41_all33`** (`33`) | `18.18%` (`6/33`) | `30.30%` (`10/33`) | `24.24%` (`8/33`) | **`30.30%` (`10/33`)** | **`+12.12 pp`** | **`+6 / -2` (`+4`)** | `21,370` (`-3.4%` vs `22,111`) |
| **`aime_2024`** (`30`) | `86.67%` (`26/30`) | `86.67%` (`26/30`) | `90.00%` (`27/30`) | **`93.33%` (`28/30`)** | **`+6.67 pp`** | **`+2 / -0` (`+2`)** | `8,663` (`6.7%` cap vs `10.0%`) |
| **`aime_2025`** (`30`) | `86.67%` (`26/30`) | `93.33%` (`28/30`) | `86.67%` (`26/30`) | **`90.00%` (`27/30`)** | **`+3.33 pp`** | **`+1 / -0` (`+1`)** | `8,326` (`-13.9%` vs `9,672`) |
| **`bfcl_tool_calling`** (`120`) | `90.00%` (`108/120`) | `90.00%` (`108/120`) | `90.83%` (`109/120`) | **`93.33%` (`112/120`)** | **`+3.33 pp`** | **`+4 / -0` (`+4`)** | `163` (`0.0%` cap) |
| **`agentic_state_planner`** (`80`) | `97.50%` (`78/80`) | `100.00%` (`80/80`) | `95.00%` (`76/80`) | **`98.75%` (`79/80`)** | **`+1.25 pp`** | **`+2 / -1` (`+1`)** | `2,832` (`0.0%` cap) |
| **`humaneval_plus_direct`** (`164`) | `77.44%` (`127/164`) | `78.05%` (`128/164`) | `78.05%` (`128/164`) | **`78.05%` (`128/164`)** | **`+0.61 pp`** | **`+2 / -1` (`+1`)** | `210` (`0.0%` cap) |
| **`humanevalfix_think`** (`164`) | `98.17%` (`161/164`) | `95.73%` (`157/164`) | **`98.78%` (`162/164`)** | **`98.17%` (`161/164`)** | `0.00 pp` | `+3 / -3` (`0`) | `652` (`0.0%` cap) |
| **8-Suite Macro Average** | **`75.37%`** | `76.76%` | `76.49%` | **`81.08%`** | **`+5.71 pp`** | **`7` Wins, `1` Tie, `0` Regressions** | — |
| **Micro Total (`681` Problems)** | `561 / 681` (`82.38%`) | `561 / 681` (`82.38%`) | `565 / 681` (`82.97%`) | **`585 / 681` (`85.90%`)** | **`+3.52 pp`** | **`+24` Net Problems Solved** | — |

> **Why `d=1` Control equals Stock `T=1` up to sampling noise:** Because `ckpt_best` (Step 40) is from Phase A (`lora_frozen = True`, `mean_lora_b_rms == 0.0`), `d=1` is mathematically identical to `Stock T=1` (`108/120` `+0/-0` bitwise on `temp=0` `bfcl_tool_calling`, and identical `561/681` micro total across the 8 suites!). Every point of the `+5.71 pp` macro gain (`+24` net solved problems, and `+18.33 pp` / `+26.67 pp` on `LiveCodeBench v6` vs `T=1` / `d=1`) comes purely from iterating `Core = L12..27` across `T=3` passes!

---

## 2. Complete 6-Arm (`48/48`) Comparison Including `+ LoopCD-Hidden` (`loop_cd_ref = "first"`, `per_stream` RMS)

| Suite (`n`) | Stock `T=1` | `d=1` Control | `T=2` (`ω=0`) | `T=2 + CD` (`ω=0.20`) | **`T=3` (`ω=0`)** | **`T=3 + CD` (`ω=0.15`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`livecodebench_v6`** (`60`) | `48.33%` (`29/60`) | `40.00%` (`24/60`) | `48.33%` (`29/60`) | `55.00%` (`33/60`) | **`66.67%` (`40/60`)** | `65.00%` (`39/60`, `-14.5%` tok) |
| **`lcb_dsv41_all33`** (`33`) | `18.18%` (`6/33`) | `30.30%` (`10/33`) | `24.24%` (`8/33`) | `30.30%` (`10/33`) | `30.30%` (`10/33`) | **`33.33%` (`11/33`, `+15.15 pp`)** |
| **`aime_2024`** (`30`) | `86.67%` (`26/30`) | `86.67%` (`26/30`) | `90.00%` (`27/30`) | `86.67%` (`26/30`) | **`93.33%` (`28/30`)** | `90.00%` (`27/30`) |
| **`aime_2025`** (`30`) | `86.67%` (`26/30`) | `93.33%` (`28/30`) | `86.67%` (`26/30`) | `90.00%` (`27/30`) | **`90.00%` (`27/30`, `-13.9%` tok)** | `90.00%` (`27/30`) |
| **`bfcl_tool_calling`** (`120`) | `90.00%` (`108/120`) | `90.00%` (`108/120`) | `90.83%` (`109/120`) | `90.83%` (`109/120`) | **`93.33%` (`112/120`)** | `92.50%` (`111/120`) |
| **`agentic_state_planner`** (`80`) | `97.50%` (`78/80`) | `100.00%` (`80/80`) | `95.00%` (`76/80`) | **`100.00%` (`80/80`)** | `98.75%` (`79/80`) | **`100.00%` (`80/80`)** |
| **`humaneval_plus_direct`** (`164`) | `77.44%` (`127/164`) | `78.05%` (`128/164`) | `78.05%` (`128/164`) | `77.44%` (`127/164`) | **`78.05%` (`128/164`)** | **`78.05%` (`128/164`)** |
| **`humanevalfix_think`** (`164`) | `98.17%` (`161/164`) | `95.73%` (`157/164`) | **`98.78%` (`162/164`)** | `97.56%` (`160/164`) | `98.17%` (`161/164`) | `98.17%` (`161/164`) |
| **8-Suite Macro Average** | **`75.37%`** | `76.76%` | `76.49%` | `78.48%` (`+3.11 pp`) | **`81.08%` (`+5.71 pp`)** | **`80.88%` (`+5.51 pp`)** |
| **Micro Total (`681` Problems)** | `561 / 681` | `561 / 681` | `565 / 681` | `572 / 681` | **`585 / 681` (`+24`)** | **`584 / 681` (`+23`)** |
| **Suite Wins / Ties / Regressions vs `T=1`** | — | `4 / 2 / 2` | `5 / 2 / 1` | `4 / 3 / 1` | **`7 / 1 / 0`** | **`7 / 1 / 0`** |

- **Key Takeaways:**
  1. **Both `T=3` (`81.08%`, `585/681`) and `T=3 + LoopCD` (`80.88%`, `584/681`) post `7` wins, `1` exact tie, and `0` regressions** across all 8 benchmarks.
  2. **`LoopCD-Hidden` boosts `T=2` by `+1.99 pp` macro (`76.49% → 78.48%`)** — lifting `LiveCodeBench v6` `+6.67 pp` (`48.33% → 55.00%`), `LCB Hard 33` `+6.06 pp` (`24.24% → 30.30%`), `Agentic` `95.00% → 100.00%`, and `AIME 2025` `86.67% → 90.00%` — and pushes **`T=3 + LoopCD`** to **`33.33%` (`11/33`, `+15.15 pp`)** on `LCB Hard 33` and **`100.00%` (`80/80`)** on `Agentic State Planner` while cutting `LiveCodeBench v6` token usage **`-14.5%`** vs Stock `T=1`.

---

## 3. Measured `1× H100` `vLLM` Aggregate Throughput (`tok/s`)

| Suite | Stock `T=1` (`tok/s`) | Looped `T=2` (`tok/s`) | Looped `T=3` (`tok/s`) |
|---|---:|---:|---:|
| `agentic_state_planner` | `2,569` | `1,492` (`1,742` w/ CD) | `1,159` (`1,172` w/ CD) |
| `livecodebench_v6` | `2,495` | `1,676` | `1,121` |
| `lcb_dsv41_all33` | `2,351` | `1,555` | `1,071` |
| `bfcl_tool_calling` | `2,265` | `1,461` | `992` (`1,097` w/ CD) |
| `humaneval_plus_direct` | `2,016` | `1,140` | `1,278` (`1,363` w/ CD) |
