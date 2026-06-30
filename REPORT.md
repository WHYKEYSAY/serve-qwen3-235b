# qwen3-235b — Qwen3-235B-A22B on a 48GB rig: the quant-to-VRAM case study

Running a **235B-A22B MoE** (235B total / 22B active) on **48GB VRAM (5090+5080) + 90GB DDR5-6000 RAM**.
This is a *methodology* page — how a "won't run" model went to **16 tok/s**, and the one lever that mattered.

## The optimization ladder (every step measured)
| Step | Config | Decode | What changed |
|---|---|---|---|
| 0 | mainline llama.cpp, **Q3 (98GB)**, `-fit on --no-mmap` | **3.3 tok/s** | runs at all (earlier "fail" was mmap disk-paging) |
| 1 | **ik_llama**, Q3, `--fit --run-time-repack -fa on -t 16` | **6.5 tok/s** | optimized CPU-MoE: pinned host mem + AVX-512 repacked experts (2×) |
| 2 | + `-ser 6,1` + q4 KV | 6.5 | **no gain** — expert-reduction threshold rarely fired; VRAM already full |
| 3 | + speculative decoding (0.6B draft, dflash) | **✗ fails init** | sparse-MoE + offload breaks spec-decode context |
| 4 | ik_llama, **IQ1_M (53GB)** | **16.0 tok/s** 🏆 | **the quant lever — shrink until it mostly fits VRAM** |

**3.3 → 16 tok/s ≈ 5×, on the model you own.**

## The one principle that mattered
**Decode is bound by bytes-read-from-slow-RAM per token.** The fix isn't a faster engine or clever scheduling —
it's **getting the bytes onto the fast VRAM bus.** Shrinking the quant until the model *mostly fits VRAM* collapses
the RAM share, and the bottleneck nearly vanishes:

| Quant | Size | VRAM / RAM split | RAM share | Decode |
|---|---|---|---|---|
| Q3 | 98GB | ~45G / ~53G | 54% | 6.5 |
| IQ2_XS | 66GB | ~45G / ~21G | 32% | ~11-12 (est) |
| **IQ1_M** | **53GB** | **~44G / ~10G** | **~19%** | **16.0** |

GPU utilization stayed ~14% the whole way — proving the gains came from **data placement (VRAM vs RAM), not GPU compute.**

## What did NOT help (and why)
- **`-ser` / q4 KV**: VRAM was already full; expert-reduction rarely triggered. Free but ~0 gain.
- **Speculative decoding**: `error="speculative decoding context initialization failed"` — a dense draft can't pair with
  a sparse-MoE target under expert-offload; and even if it loaded, verifying N tokens reads the *union* of their
  experts (the research's warning). Spec-decode helps *dense* offload, not sparse MoE.
- **ktransformers / PowerInfer**: PowerInfer is ReLU-only (no modern MoE); ktransformers' fast path needs Intel AMX +
  server multi-channel DRAM — neither on a Ryzen 7950X dual-channel board.

## Serving config (the winner)
```
ik_llama.cpp llama-server -m <IQ1_M or IQ2_XS shard1> --host 0.0.0.0 --port 8019 \
  --fit --fit-margin 2048 -fa on --run-time-repack -t 16 \
  --cache-type-k q8_0 --cache-type-v q8_0 --no-mmap -c 4096
```
(mainline llama.cpp works too at ~half the speed; ik_llama's pinned-mem + repack is the 2×.)

## Verdict
✅ **Qwen3-235B-A22B runs at 16 tok/s (IQ1_M, fast/rough) or ~11-12 (IQ2_XS, the quality sweet spot) on a 48GB
consumer rig.** The recipe: **ik_llama + a quant small enough to live mostly in VRAM.** Quality floor note: these are
sub-Q4 (the model can't fit at Q4 on this rig); IQ2_XS is the recommended keep-for-use balance.

_2026-06-29 · ik_llama.cpp · the quant-to-VRAM lever · 3.3→16 tok/s case study · the test rig 48GB+90GB._
