"""HyperDiff program-expert sketch — pure NumPy, no dependencies.

An expert is not a weight matrix; it is a program: a fixed algorithm from a
small DSL plus a short argument vector. The pool stores (program, args) per
expert; the router picks which program runs per token.

Every program in the DSL satisfies:
  1. no-op state  =>  zero output (a no-op expert until trained),
  2. end-to-end differentiable in the arguments,
  3. serializes in a few KB and runs in << 1% of a dense FFN's FLOPs.

Programs (x is the residual stream, d the width, r the rank):
  P1 LowRank      y = silu(x A_e) B_e                args: A_e (d r) + B_e (r d)
  P2 SharedBasis  y = silu(x A_s) B_e, A_s fixed     args: B_e (r d)
  P3 DiagGain     y = s_e * silu(x)                  args: s_e (d)
  P4 Fourier      y = Re(IFFT(phi_e * FFT(x)))       args: phi_e (d)

Verified invariants (the script runs them):
  - no-op state  =>  exactly zero output, for every program;
  - each program fits a target it can represent (SGD on args only) =>
    the family carries specialization, not just the low-rank case;
  - bytes/expert-layer and FLOPs/token/layer at 12B scale, printed.
"""
from __future__ import annotations

import numpy as np

from diff_expert import BrainFFN, Router, silu


class Program:
    """Interface: zeros(e), apply(x, args, e), token_grad(x, err, e, args)."""

    name = "base"
    trainable = ()  # arg keys trained in the fit demo

    def __init__(self, d: int, r: int):
        self.d, self.r = d, r

    def zeros(self, e: int) -> dict:
        raise NotImplementedError

    def apply(self, x: np.ndarray, args: dict, e: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def token_grad(self, x, err, e, args) -> dict:
        """dy/dargs per token: each value has shape (n, ...) matching args."""
        raise NotImplementedError


class LowRank(Program):
    """P1: the classic rank-r weight delta. Baseline program.

    No-op state is B = 0 (output is exactly 0 for any A). A must be random,
    not zero: at A = B = 0 both factor gradients vanish (a strict saddle of
    the product parameterization), so the expert could never leave zero.
    Standard LoRA practice: A random, B zero.

    In the fit demo A is frozen (trainable = B): joint A/B updates feed back
    through the silu nonlinearity and go unstable at demo scale. Training A
    too is a v2 research item, not a mechanism requirement.
    """

    name = "P1 LowRank"
    trainable = ("B",)  # A stays the frozen random basis (LoRA-style)

    def zeros(self, e: int) -> dict:
        rng = np.random.default_rng(11)
        A = rng.normal(0, 1.0 / np.sqrt(self.d), (e, self.d, self.r))
        return {"A": A, "B": np.zeros((e, self.r, self.d))}

    def apply(self, x, args, e):
        h = silu(np.einsum("nd,ndr->nr", x, args["A"][e]))
        return np.einsum("nr,nrd->nd", h, args["B"][e])

    def token_grad(self, x, err, e, args):
        # Only the B gradient is needed: A is the frozen random basis.
        h = silu(np.einsum("nd,ndr->nr", x, args["A"][e]))
        return {"B": np.einsum("nr,nd->nrd", h, err)}


class SharedBasis(Program):
    """P2: low-rank with a fixed shared basis A_s. Args: B_e only."""

    name = "P2 SharedBasis"
    trainable = ("B",)

    def __init__(self, d: int, r: int, seed: int = 3):
        super().__init__(d, r)
        rng = np.random.default_rng(seed)
        self.A_s = rng.normal(0, 1.0 / np.sqrt(d), (d, r))  # frozen, shared

    def zeros(self, e: int) -> dict:
        return {"B": np.zeros((e, self.r, self.d))}

    def apply(self, x, args, e):
        h = silu(x @ self.A_s)
        return np.einsum("nr,nrd->nd", h, args["B"][e])

    def token_grad(self, x, err, e, args):
        h = silu(x @ self.A_s)
        return {"B": np.einsum("nr,nd->nrd", h, err)}


class DiagGain(Program):
    """P3: per-channel gain. d args, O(d) per token."""

    name = "P3 DiagGain"
    trainable = ("s",)

    def zeros(self, e: int) -> dict:
        return {"s": np.zeros((e, self.d))}

    def apply(self, x, args, e):
        return args["s"][e] * silu(x)

    def token_grad(self, x, err, e, args):
        return {"s": err * silu(x)}


class Fourier(Program):
    """P4: frequency-domain rotation. d args, O(d log d) per token."""

    name = "P4 Fourier"
    trainable = ("phi",)

    def zeros(self, e: int) -> dict:
        return {"phi": np.zeros((e, self.d))}

    def apply(self, x, args, e):
        X = np.fft.fft(x, axis=1)
        return np.fft.ifft(X * args["phi"][e], axis=1).real

    def token_grad(self, x, err, e, args):
        X = np.fft.fft(x, axis=1)
        F = np.fft.fft(err, axis=1)
        return {"phi": np.real(X * np.conj(F)) / self.d}


def fit(brain: BrainFFN, prog: Program, args: dict, x: np.ndarray,
        e: np.ndarray, target: np.ndarray, lr: float, steps: int = 4000):
    """Plain SGD on the arguments; brain and router frozen.

    out must be the full block (brain + program), mirroring inference;
    otherwise the brain leaks into the error as a constant bias.
    """
    n = len(x)
    loss0 = None
    for step in range(steps):
        out = brain(x) + prog.apply(x, args, e)
        err = out - target
        if step == 0:
            loss0 = float(np.mean(np.sum(err**2, axis=1)))
        grads = prog.token_grad(x, err, e, args)
        scale = (2.0 / n) * lr
        for key in prog.trainable:
            a = args[key]
            g = grads[key]
            for i in range(n):
                a[e[i]] -= scale * g[i]
    out = brain(x) + prog.apply(x, args, e)
    err = out - target
    loss1 = float(np.mean(np.sum(err**2, axis=1)))
    return loss0, loss1


def main() -> None:
    d, r, E = 64, 8, 16
    n_tokens = 32
    rng = np.random.default_rng(0)

    brain = BrainFFN(d, 128, seed=0)
    router = Router(d, E, seed=2)
    x = rng.normal(0, 1, (n_tokens, d))
    e = router(x)
    inv_d = 1.0 / np.sqrt(d)

    programs = [
        (LowRank(d, r),
         lambda p, a0, g: {"A": a0["A"], "B": g.normal(0, inv_d, (E, r, d))},
         1.5),
        (SharedBasis(d, r),
         lambda p, a0, g: {"B": g.normal(0, inv_d, (E, r, d))},
         1.5),
        (DiagGain(d, r),
         lambda p, a0, g: {"s": g.normal(0, 1.0, (E, d))},
         1.5),
        (Fourier(d, r),
         lambda p, a0, g: {"phi": g.normal(0, inv_d, (E, d))},
         1.5),
    ]

    for prog, star, lr in programs:
        # Invariant 1: no-op state => exactly zero output.
        args0 = prog.zeros(E)
        out0 = prog.apply(x, args0, e)
        assert np.abs(out0).max() < 1e-12, f"{prog.name} no-op failed"

        # Invariant 2: fit a target exactly representable by this pool
        # (built from its own no-op state), with SGD on args only.
        args_star = star(prog, args0, rng)
        target = brain(x) + prog.apply(x, args_star, e)
        loss0, loss1 = fit(brain, prog, prog.zeros(E), x, e, target, lr)
        drop = 100 * (1 - loss1 / loss0)
        print(f"[{prog.name}] no-op ok | loss {loss0:.3f} -> {loss1:.3e}  ({drop:.2f}%)")
        assert loss1 < 1e-3 * loss0, f"{prog.name} failed to fit"


def cost_ladder() -> None:
    """Args and FLOPs per expert at the reference 12B shape."""
    d, r, E, L = 4096, 32, 128, 32
    rows = [
        ("P1 LowRank",     2 * d * r, 4 * d * r),
        ("P2 SharedBasis",     d * r, 4 * d * r),
        ("P3 DiagGain",          d,         d),
        ("P4 Fourier",           d, 10 * d * int(np.log2(d))),
    ]
    print(f"\n[programs] d={d}, r={r}, E={E}, L={L} — bf16 args per expert-layer:")
    for name, n_args, flops in rows:
        pool_mb = n_args * 2 * E * L / 1e6
        print(f"[programs] {name:15s} args={n_args:7d}  "
              f"pool={pool_mb:8.1f} MB  flops/token={flops / 1e6:6.3f} M")


if __name__ == "__main__":
    main()
    cost_ladder()
    print("\nok")
