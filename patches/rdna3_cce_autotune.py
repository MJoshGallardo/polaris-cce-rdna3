"""
RDNA3 (gfx1100) block-size patch for Apple's Cut-Cross-Entropy (CCE).

CCE bakes its autotuned Triton kernel at *import time* using block-size configs
tuned for NVIDIA (164-228 KB shared memory per workgroup). AMD RDNA3 has only
**64 KB** LDS per workgroup, so the stock configs OOM on shared memory before a
single step runs.

The interception trick: CCE does
    `from cut_cross_entropy.tl_autotune import cce_forward_autotune`
at package-init time and bakes the kernel right there. To get ahead of that, we
pre-load `tl_autotune.py` as a standalone module and register it in
`sys.modules['cut_cross_entropy.tl_autotune']` BEFORE the package `__init__`
runs. The package's own import then resolves to our patched copy.

Shared-memory budget (bf16): shmem ≈ (BLOCK_B + BLOCK_V) * BLOCK_D * num_stages * 2
    64/64/32 @ stages=2  →  (128)*32*2*2 = 16 KB   (well under the 64 KB RDNA3 limit)

Usage:
    from rdna3_cce_autotune import patch_cce_for_rdna3
    patch_cce_for_rdna3()                      # call ONCE, before importing CCE
    from cut_cross_entropy import linear_cross_entropy

Author: Joshua Gallardo. Released under the MIT License.
Adapts Apple's Cut-Cross-Entropy (Apple Sample Code License). Not affiliated with
or endorsed by Apple Inc.
"""
from __future__ import annotations

import importlib.util
import sys
import types


def _cce_pkg_dir() -> str:
    """Locate the installed cut_cross_entropy package (no hardcoded paths)."""
    spec = importlib.util.find_spec("cut_cross_entropy")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("cut_cross_entropy is not installed in this environment")
    return spec.submodule_search_locations[0]


def patch_cce_for_rdna3(block_b: int = 64, block_v: int = 64, block_d: int = 32) -> None:
    """Force CCE's autotune to bake RDNA3-fitting block sizes. Idempotent."""
    if "cut_cross_entropy.tl_autotune" in sys.modules:
        return
    pkg_dir = _cce_pkg_dir()

    # 1) Stub the parent package so the dotted submodule name resolves while we
    #    load tl_autotune standalone (before the real __init__ runs).
    injected_stub = "cut_cross_entropy" not in sys.modules
    if injected_stub:
        pkg = types.ModuleType("cut_cross_entropy")
        pkg.__path__ = [pkg_dir]
        sys.modules["cut_cross_entropy"] = pkg

    # 2) Load tl_autotune.py as a standalone module and register it.
    spec = importlib.util.spec_from_file_location(
        "cut_cross_entropy.tl_autotune", f"{pkg_dir}/tl_autotune.py"
    )
    tl = importlib.util.module_from_spec(spec)
    sys.modules["cut_cross_entropy.tl_autotune"] = tl
    spec.loader.exec_module(tl)

    # 3) Replace the best-config callables with RDNA3-safe block sizes.
    #    NOTE (hard-won): BLOCK_V=128 was tried first and OOM'd; dropping it
    #    further surfaced a bf16 LSE underflow on RDNA3 — exp(x) flushes to 0 for
    #    x < ~-16.6, giving loss = -inf on step 1. BLOCK_B = BLOCK_V = 64 fixed
    #    both the shared-memory pressure and the numerical underflow across runs.
    from triton.runtime.autotuner import Config

    tl._cce_forward_best_config = lambda: Config(
        dict(BLOCK_B=block_b, BLOCK_V=block_v, BLOCK_D=block_d),
        num_warps=4, num_stages=2,
    )
    tl._cce_backward_best_config = lambda: Config(
        dict(BLOCK_B=block_b, BLOCK_V=block_v, BLOCK_D=block_d),
        num_warps=4, num_stages=3,
    )

    # 4) Drop the stub so the real package __init__ runs on the next import.
    if injected_stub:
        del sys.modules["cut_cross_entropy"]
    print("[cce-rdna3] tl_autotune pre-loaded with RDNA3 block sizes", flush=True)
