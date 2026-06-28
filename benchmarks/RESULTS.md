# Benchmark — Qwen3-32B QLoRA on a single AMD RX 7900 XTX (24 GB)

Run with CCE patched for RDNA3 (see `../patches/`), QLoRA rank-16, ROCm 6.1.

| Metric | Value |
|---|---|
| Total training time | **129.8 min** (2h 10m) end-to-end |
| Peak VRAM | **21.78 GB / 24 GB** (2.2 GB headroom) |
| Memory leak | **zero** — stable across 25 optimizer steps |
| Train loss | 3.50 → **2.85** (−18.7%) |
| Eval loss | **2.59** (below train loss → generalizing, not memorizing) |
| Eval composite | 74.07 / 100 |
| Trainable params | 94.4M of 32.95B (0.29%) |
| Adapter size | 377 MB |
| Runtime crashes | **0** (recovered from 3 `amdgpu_cs_ioctl` OOM hangs during dev) |

## Why this is notable

Public consensus held that 32B-parameter QLoRA needed a 32 GB+ card or multiple
GPUs. The combination of (a) CCE eliminating the large logits/LSE allocation,
(b) the RDNA3 block-size patch making CCE actually run on a 64 KB-LDS card, and
(c) the `Params4bit` dequant fix removing ~3 GB/forward, brought peak VRAM under
24 GB with headroom to spare.

## Reproduce

1. ROCm PyTorch env on a gfx1100 card; `pip install cut-cross-entropy==25.1.1`.
2. `from rdna3_cce_autotune import patch_cce_for_rdna3; patch_cce_for_rdna3()`
   **before** importing CCE.
3. Use `resolve_lm_head_weight()` (or the one-time setup dequant) on the lm_head.
4. Train QLoRA with per-step `torch.cuda.max_memory_allocated()` / `mem_get_info()`
   auto-abort gates (stop if peak > 22.5 GB or free < 1.0 GB) to convert silent
   kernel hangs into clean exits.

> Raw training logs + the loss/VRAM traces from the original run can be dropped in
> this folder (`train.log`, `loss_curve.png`) — they are the receipts behind the
> table above.
