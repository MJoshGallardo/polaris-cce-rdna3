# POLARIS — Apple Cut-Cross-Entropy on AMD RDNA3

**Porting Apple's Cut-Cross-Entropy (CCE) Triton kernels to AMD RDNA3 (gfx1100 / RX 7900 XTX), and using it to fine-tune a 32B-parameter model end-to-end on a single 24 GB consumer GPU.**

> CCE shipped tuned for NVIDIA (H100/A100, 164–228 KB shared memory per workgroup). RDNA3 has only **64 KB** — the stock kernels OOM on shared memory. This repo documents the kernel-level adaptation that makes CCE run on AMD, plus the QLoRA training pipeline built around it.

**Author:** Joshua Gallardo · jgallardo32@icloud.com
**Status:** working, reproducible · original work (git `a2a9300`)

---

## Result

| Metric | Value |
|---|---|
| Model | Qwen3-32B (4-bit QLoRA, rank-16 adapter) |
| GPU | **1× AMD RX 7900 XTX, 24 GB** (RDNA3 / gfx1100, ROCm 6.1) |
| Train time | **129.8 min** end-to-end |
| Peak VRAM | **21.78 / 24 GB** (2.2 GB headroom) |
| Memory leak | **zero** across 25 optimizer steps |
| Train loss | 3.50 → **2.85** (−18.7%) |
| Eval loss | **2.59** (below train — generalizing, not memorizing) |
| Crashes at runtime | **zero** (recovered from 3 during development) |

The online consensus was that 32B QLoRA needed a 32 GB+ card or multi-GPU. This does it on one consumer 24 GB AMD card.

---

## What I built (all original)

**1. RDNA3 Triton block-size patch — and a numerical gotcha I had to debug.** Re-tuned CCE's autotuned configs to RDNA3's 64 KB shared-memory budget. `BLOCK_V=128` didn't just OOM — dropping it surfaced a **bf16 LSE underflow**: `exp(x)` flushes to 0 for `x < ~−16.6`, giving `loss = −inf` on step 1. Settled on `BLOCK_B = BLOCK_V = 64, BLOCK_D = 32` (≈16 KB shmem), which fixed *both* the shared-memory pressure and the underflow. → [`patches/rdna3_cce_autotune.py`](patches/rdna3_cce_autotune.py)

**2. `sys.modules` pre-injection.** CCE bakes its autotuned kernel at import time, before any user hook can run. I pre-registered a patched `cut_cross_entropy.tl_autotune` in `sys.modules` *before* the package `__init__` executes, so the RDNA3-safe kernel is the one that gets baked.

**3. bitsandbytes `Params4bit` dequant fix.** `hasattr(weight, 'dequantize')` is `True` for *both* `Params4bit` and a plain `torch.Tensor` — the plain path silently upcast bf16→fp32 and allocated **~3 GB per forward pass**. Gated the dequant on the exact class, converting to bf16 `nn.Linear` once at setup. → [`patches/cce_lm_head_patch.py`](patches/cce_lm_head_patch.py)

**4. Hand-written training loop (replacing TRL `SFTTrainer`).** TRL's ~700 MB of wrapping overhead pushed peak past 24 GB → `amdgpu_cs_ioctl: Not enough memory` kernel hangs (3 hard system crashes). Replaced it with a direct `DataLoader` + paged 8-bit AdamW + per-step VRAM accounting.

**5. Runtime VRAM auto-abort.** Per-step `max_memory_allocated()` / `mem_get_info()` gates that convert a would-be silent kernel hang into a clean numeric exit (`peak > 22.5 GB` or `free < 1.0 GB` → stop).

**6. Crash-safe TTY launcher.** Zombie-aware pre-flight (filters `<defunct>`), GPU-free check, persistent on-disk logging that survives a reboot.

---

## Stack

AMD RX 7900 XTX (RDNA3, gfx1100, 24 GB) · ROCm 6.1 · PyTorch 2.6.0+ROCm · Triton 3.2.0+ROCm · transformers 4.57 · peft 0.19 · bitsandbytes (ROCm) · cut-cross-entropy 25.1.1.

## Repo layout

```
patches/      the RDNA3 block-size patch + sys.modules injection (the core contribution)
benchmarks/   training logs, the loss curve, the VRAM trace
README.md     this file
```

## Reproduce

1. Install `cut-cross-entropy==25.1.1` in a ROCm PyTorch env on a gfx1100 card.
2. Apply the patch in `patches/` (pre-injects the RDNA3-safe autotune configs).
3. Run the QLoRA training loop; watch the VRAM auto-abort gates hold peak under 24 GB.

---

## Skills this demonstrates

Triton autotune / shared-memory budgeting on RDNA3 · AMD ROCm GPU programming · kernel-level OOM diagnosis (`amdgpu_cs_ioctl`) · QLoRA / PEFT / bitsandbytes 4-bit · VRAM profiling · building a training pipeline from scratch.

---

## License & attribution

- **My contribution** (the RDNA3 patches, training loop, launcher, benchmarks in this repo) is released under the **MIT License** — see [`LICENSE`](LICENSE).
- **Cut-Cross-Entropy** is © 2024 Apple Inc., used under the **Apple Sample Code License**, which grants the right to *"use, reproduce, modify and redistribute the Apple Software, with or without modifications."* Upstream: [apple/ml-cross-entropy](https://github.com/apple/ml-cross-entropy). Full notice in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). This project is **not affiliated with or endorsed by Apple Inc.**
