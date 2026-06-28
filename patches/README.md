# patches/

The core contribution — the RDNA3 adaptation of CCE, as clean, self-contained,
dependency-light modules (no training-pipeline or personal coupling):

- **`rdna3_cce_autotune.py`** — the `sys.modules` pre-injection + the RDNA3-safe
  block-size configs (`BLOCK_B = BLOCK_V = 64, BLOCK_D = 32`), with the bf16-LSE
  underflow note. This is what makes Apple's CCE run on a 64 KB-LDS RDNA3 card.
- **`cce_lm_head_patch.py`** — the bitsandbytes `Params4bit` dequant fix
  (`hasattr` false-positive → ~3 GB/forward OOM) and the one-time setup dequant.

Both are MIT (my work). They adapt Apple's Cut-Cross-Entropy (Apple Sample Code
License) — see `../THIRD_PARTY_NOTICES.md`.
