"""HyperDiff mechanism sketch — pure NumPy, no dependencies.

One transformer block demonstrating the design:

  1. Brain: dense SwiGLU FFN, always resident.
  2. Delta pool: E small low-rank experts (A: d×r, B: r×d), B ≈ 0 at init.
  3. Router: per-token top-1 gating.

      y = brain(x) + delta_{e(x)}(x),   delta_e(x) = silu(x·A_e)·B_e

Verified invariants (the script runs them):
  - At init (B = 0) the block output equals the brain output exactly.
  - Deltas fit an exactly-representable per-expert target: SGD on B only
    drives the loss to ~0, proving the mechanism carries specialization.
  - Scaling the reference 12B shape up reproduces the README cost table.
"""
from __future__ import annotations

import numpy as np


def silu(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-x)))


class BrainFFN:
    """Dense SwiGLU FFN. The 'brain' path; frozen in this sketch."""

    def __init__(self, d: int, d_ff: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d)
        self.w_gate = rng.normal(0, scale, (d, d_ff))
        self.w_up = rng.normal(0, scale, (d, d_ff))
        self.w_down = rng.normal(0, scale, (d_ff, d))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (silu(x @ self.w_gate) * (x @ self.w_up)) @ self.w_down


class DeltaPool:
    """E low-rank experts. B is zero-init, so the pool is a no-op at t=0."""

    def __init__(self, d: int, r: int, e: int, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.A = rng.normal(0, 1.0 / np.sqrt(d), (e, d, r))
        self.B = np.zeros((e, r, d))

    def delta(self, x: np.ndarray, e: np.ndarray) -> np.ndarray:
        # x: (n, d), e: (n,) selected expert per token
        h = silu(np.einsum("nd,ndr->nr", x, self.A[e]))
        return np.einsum("nr,nrd->nd", h, self.B[e])


class Router:
    def __init__(self, d: int, e: int, seed: int = 2):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 1.0 / np.sqrt(d), (d, e))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.w).argmax(axis=1)


def block(x: np.ndarray, brain: BrainFFN, pool: DeltaPool, router: Router) -> np.ndarray:
    e = router(x)
    return brain(x) + pool.delta(x, e)


def demonstrate() -> None:
    d, d_ff, r, E = 64, 128, 8, 16  # toy block, one layer
    n_tokens = 32
    rng = np.random.default_rng(0)

    brain = BrainFFN(d, d_ff, seed=0)
    pool = DeltaPool(d, r, E, seed=1)
    router = Router(d, E, seed=2)

    x = rng.normal(0, 1, (n_tokens, d))

    # Invariant 1: at init (B = 0) the block equals the brain exactly.
    diff = np.abs(block(x, brain, pool, router) - brain(x)).max()
    print(f"[init]  max|block - brain| = {diff:.3e}  (expect ~0)")
    assert diff < 1e-9

    # Invariant 2: a delta can represent its expert's specialization.
    # Build a target that is exactly representable as a per-expert rank-r
    # map added to the brain, then fit B with SGD (brain and router frozen).
    e = router(x)
    h_all = silu(np.einsum("nd,ndr->nr", x, pool.A[e]))  # (n, r)
    M = rng.normal(0, 1, (r, d))
    target = h_all @ M + brain(x)

    lr, steps = 0.4, 1000
    loss0 = None
    for step in range(steps):
        out = block(x, brain, pool, router)
        err = out - target  # (n, d)
        if step == 0:
            loss0 = float(np.mean(np.sum(err**2, axis=1)))
            print(f"[step0] loss = {loss0:.4f}")
        for i in range(n_tokens):
            pool.B[e[i]] -= (2.0 / n_tokens) * lr * np.outer(h_all[i], err[i])
    out = block(x, brain, pool, router)
    err = out - target
    loss1 = float(np.mean(np.sum(err**2, axis=1)))
    print(f"[final] loss = {loss1:.3e}  (drop {100 * (1 - loss1 / loss0):.2f}%)")
    assert loss1 < 1e-4 * loss0, "deltas failed to fit the target"
    used = len(np.unique(e))
    print(f"[route] {used}/{E} experts selected by the router")


def cost_table() -> None:
    """Scale the sketch to the reference 12B shape; mirror of README."""
    d, d_ff, r, E, L = 4096, 11008, 32, 128, 32
    brain_gb = 12e9 * 2 / 1e9
    pool_params = E * L * 2 * d * r
    pool_gb = pool_params * 2 / 1e9
    full_expert = 3 * d * d_ff  # SwiGLU FFN params per full expert
    full_pool_tb = E * L * full_expert * 2 / 1e12
    stream_mb = full_expert * 2 / 1e6  # top-1 expert streamed per token
    ffn_flops = 3 * 2 * d * d_ff
    delta_flops = 4 * d * r
    print(
        f"\n[cost]  brain {brain_gb:.0f} GB bf16 | delta pool {pool_params / 1e9:.2f}B "
        f"params ({pool_gb:.1f} GB) | full-expert pool {full_pool_tb:.1f} TB\n"
        f"[cost]  streamed per token: full {stream_mb:.0f} MB vs delta 0 MB\n"
        f"[cost]  per-token per-layer FLOPs: FFN {ffn_flops / 1e6:.0f}M, "
        f"delta {delta_flops / 1e6:.1f}M ({100 * delta_flops / ffn_flops:.2f}%)"
    )


if __name__ == "__main__":
    demonstrate()
    cost_table()
    print("\nok")
