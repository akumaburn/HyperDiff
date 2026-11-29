"""Smoke test: A2 single + A4 routed single layer, memory + correctness.

Part 1: A2 (p1, E=1, no routing) on one real brain layer.
        Expect the delta in isolation to be exactly 0.0 at init
        (B_d = 0); mlp(x) vs a precomputed base ref is within base
        bf16 non-determinism (a few ULP, cuBLAS reduction noise).
Part 2: A4 (p1, E=8, routed) on one layer.
        Expect per-expert delta exactly 0.0 at init, aux finite,
        peak well under 16 GiB.
Part 3: per-token gather correctness with non-zero params.
        Compare the routed path against a grouped scalar-matmul
        reference.
Part 4: p2 (shared A, per-expert B) routed gather, same check.
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "experiments/scripts")
import common

dev = "cuda"
torch.manual_seed(0)
d, d_ff = 2048, 6144
T = 256

brain = common.load_brain(dev)
base_mlp = brain.model.layers[0].mlp
x = (torch.randn(T, d, device=dev) * 0.5).bfloat16()
ref = base_mlp(x)


def peak():
    return torch.cuda.max_memory_allocated() / 2 ** 30


# --- Part 1: A2 single expert, no routing -----------------------------
torch.cuda.reset_peak_memory_stats()
mlp2 = common.DeltaMLP(base_mlp, d, d_ff, 16, "p1", E=1, routed=False).to(dev)
y2 = mlp2(x)
print("A2  delta exact 0:",
      mlp2._delta(x, 0).abs().max().item() == 0.0)
print("A2  maxdiff (base noise floor):", (y2 - ref).abs().max().item())
print("A2  peak GiB:", round(peak(), 2))
del mlp2
torch.cuda.empty_cache()

# --- Part 2: A4 routed, zero-init --------------------------------------
torch.cuda.reset_peak_memory_stats()
mlp4 = common.DeltaMLP(base_mlp, d, d_ff, 16, "p1", E=8, routed=True).to(dev)
y4 = mlp4(x)
topi, topv, aux, probs = mlp4._stats
print("A4  maxdiff:", (y4 - ref).abs().max().item())
print("A4  aux:", float(aux), "finite:", bool(torch.isfinite(aux)))
print("A4  out dtype:", y4.dtype, "shape:", tuple(y4.shape))
print("A4  peak GiB:", round(peak(), 2))

# --- Part 3: p1 gather correctness vs grouped reference -----------------
def scatter(m, scale=0.02):
    for kn, p in m.named_parameters():
        if not kn.startswith("base."):
            p.data.normal_(0.0, scale)

scatter(mlp4)
xf = x.float()
idx, wv = mlp4.route(x)
tot = torch.zeros(T, d, device=dev, dtype=torch.float32)
for k in range(2):
    e = idx[:, k]
    for ev in range(8):
        m = (e == ev)
        if not m.any():
            continue
        xm = xf[m]
        g = (xm @ mlp4.A_g[ev]) @ mlp4.B_g[ev]
        u = (xm @ mlp4.A_u[ev]) @ mlp4.B_u[ev]
        hv = F.silu(g) * u
        tot[m] = tot[m] + ((hv @ mlp4.A_d[ev]) @ mlp4.B_d[ev]) * wv[m, k, None]
ref4 = ref.float() + tot
print("p1  gather vs grouped ref maxdiff:",
      round((mlp4(x).float() - ref4).abs().max().item(), 6))

# --- Part 4: p2 (shared A) routed gather ---------------------------------
scatter(mlp4)  # fresh values
mlp5 = common.DeltaMLP(base_mlp, d, d_ff, 16, "p2", E=8, routed=True).to(dev)
scatter(mlp5)
idx5, wv5 = mlp5.route(x)
tot5 = torch.zeros(T, d, device=dev, dtype=torch.float32)
for k in range(2):
    e = idx5[:, k]
    for ev in range(8):
        m = (e == ev)
        if not m.any():
            continue
        xm = xf[m]
        g = (xm @ mlp5.A_g) @ mlp5.B_g[ev]
        u = (xm @ mlp5.A_u) @ mlp5.B_u[ev]
        hv = F.silu(g) * u
        tot5[m] = tot5[m] + ((hv @ mlp5.A_d) @ mlp5.B_d[ev]) * wv5[m, k, None]
ref5 = ref.float() + tot5
print("p2  gather vs grouped ref maxdiff:",
      round((mlp5(x).float() - ref5).abs().max().item(), 6))

print("OK")
