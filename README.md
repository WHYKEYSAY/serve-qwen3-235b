# serve-qwen3-235b — how to serve **Qwen3-235B-A22B (the quant-to-VRAM case study)** efficiently (any GPU)

*A GPU-agnostic operations manual for one model. The reference tok/s is from one rig; the **recipe applies to any GPU**
— figure out your VRAM, then follow it.*

- **Architecture:** MoE 235B total / 22B active (offload)
- **Fits in VRAM?** NO at Q4 (130GB) — but YES at low-bit: IQ1_M 53GB / IQ2_XS 66GB live mostly in 48GB VRAM

## Recipe
**ik_llama + a quant small enough to live mostly in VRAM.** `--fit --run-time-repack -fa on -t 16` + q8 KV. The lever: shrink the quant until the RAM share collapses — that's where the speed comes from (data placement, not GPU). ik_llama's pinned host memory + AVX-512 repacked experts is ~2× mainline.

**Serving flags (llama.cpp):**
```
--fit --fit-margin 2048 -fa on --run-time-repack -t 16 --cache-type-k q8_0 --cache-type-v q8_0 --no-mmap -c 4096  # ik_llama
```

## Reference throughput
**3.3 → 16 tok/s (~5x)** ladder on 48GB VRAM + 90GB RAM: mainline-Q3 3.3 → ik_llama-Q3 6.5 → IQ1_M 16.0. IQ2_XS ~11-12 is the quality sweet spot. GPU stays ~14% — gains are from VRAM placement, not compute.

## Failures → fixes
- `-ser`/q4-KV: no gain (VRAM full). Spec-decode: fails init on sparse-MoE offload. ktransformers/PowerInfer: need server AMX / ReLU models.
- Earlier 'won't load' was mmap disk-paging — `--no-mmap` + correct (sub-dir, multi-shard) path fixes it.
- Sub-Q4 only (Q4 doesn't fit); IQ2_XS recommended for use, IQ1_M for max speed.

## Verdict
A 235B runs usably (16 tok/s) on a 48GB consumer rig via ik_llama + low-bit-to-fit-VRAM. The campaign's headline case study on the quant lever.

---
## The one decision: does it FIT in your VRAM?
Estimate size ≈ params × bytes/weight (Q4≈0.5, Q8≈1, FP16≈2 B/param) + KV + ~2–3 GB overhead.
- **Fits** → full GPU residency, **no offload**, single card if it fits on one → *bandwidth-bound, fast.*
- **Doesn't fit** → offload experts to RAM (use `-fit on`), keep the active path on GPU → *RAM-bandwidth-bound, slower.*

## Measure honestly
Use the server's **`/completion` decode timings** (`predicted_per_second`), greedy, cache off, multiple workloads —
NOT short OpenAI wall-time (it understates decode). See `bench_decode.py`.

## Files
- `REPORT.md` — the detailed benchmark (throughput · config · tuning-research+sources · analysis · failures), if present.
- `bench_decode.py` — honest decode-tok/s measurement (`/completion` timings).
- `launcher-entry.json` — a ready-to-paste config (name + serving flags) for whatever model server you run.

*Part of a per-model serving-playbook set.*
