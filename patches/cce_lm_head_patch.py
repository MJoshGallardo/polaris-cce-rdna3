"""
The bitsandbytes `Params4bit` dequantization trap (a silent ~3 GB/forward OOM).

To route a model's loss through CCE you skip materializing the full logits and
hand CCE the raw lm_head weight directly. With a 4-bit (QLoRA) lm_head, that
weight is a bitsandbytes `Params4bit` and must be `.dequantize()`d.

THE TRAP: a regular `torch.Tensor` *also* exposes a `.dequantize()` method
(inherited from base ops) that silently upcasts bf16 -> fp32 and materializes a
logits-shaped (~3 GB) tensor — the exact allocation CCE exists to avoid. So
`if hasattr(weight, "dequantize")` is a FALSE-POSITIVE trap that reintroduces the
OOM on any run where the lm_head is already dense.

THE FIX: gate the dequant on the EXACT class, never on `hasattr`.
"""
from __future__ import annotations


def resolve_lm_head_weight(lm_head_weight):
    """Return a usable lm_head weight without the 3 GB upcast trap.

    WRONG:  if hasattr(w, "dequantize"): w = w.dequantize()   # fires on plain
            Tensors too -> bf16->fp32 upcast -> ~3 GB logits-shaped alloc -> OOM
    RIGHT:  only real 4-bit params get dequantized.
    """
    if lm_head_weight.__class__.__name__ == "Params4bit":
        return lm_head_weight.dequantize()
    return lm_head_weight


# Companion one-time setup (do this ONCE at model build, not per-forward):
# if the 4-bit lm_head will be read every step, dequantize it once into a plain
# bf16 nn.Linear at setup so no per-forward dequant happens at all:
#
#     if model.lm_head.weight.__class__.__name__ == "Params4bit":
#         import torch, torch.nn as nn
#         import bitsandbytes.functional as bnbF
#         w = bnbF.dequantize_4bit(
#             model.lm_head.weight.data, model.lm_head.weight.quant_state
#         ).to(torch.bfloat16)
#         dense = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.bfloat16)
#         dense.weight = nn.Parameter(w, requires_grad=False)
#         model.lm_head = dense
#
# This removed ~3 GB of churn per forward and was part of holding peak VRAM at
# 21.78 / 24 GB for a 32B QLoRA run on a single 7900 XTX.
