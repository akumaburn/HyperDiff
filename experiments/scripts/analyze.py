"""Q2 subspace analysis over per-domain A2 deltas.

For each target matrix (layer, matrix type) and each domain we have a
flattened delta vector v_i (length d_in*d_out). With 6 domains:
  - top-k energy of the 7-vector Gram spectrum vs 100 random draws
    (Gaussian, per-vector norm matched to the real per-domain norms);
  - robustness: same after projecting out the mean direction;
  - pairwise principal angles between domain subspaces (1-D each).
Pooled across target matrices; also reported per matrix.

Usage:
  .venv/bin/python experiments/scripts/analyze.py \
      --r 16 --E 8 --seeds 1,2,3 \
      --out experiments/results/subspace_r16.json \
      --fig experiments/figures/subspace_r16.png
"""
import argparse
import json
from pathlib import Path

import numpy as np

DOMAINS = ["web", "code", "math", "science", "dialogue", "lowres"]
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results"


def load_delta_vecs(dom, seed, r, E=1):
    """All (layer, matrix) flattened delta vectors for one domain."""
    p = RES / "deltas" / f"A2_{dom}_s{seed}_r{r}E{E}.npz"
    z = np.load(p)
    vecs = {}
    for k in z.files:
        layer, name = k.split(".", 1)
        if name.startswith("A_") or name.startswith("B_"):
            v = z[k].astype(np.float32)
            key = (int(layer[1:]), name)
            if key not in vecs:
                vecs[key] = []
            vecs[key].append(v.flatten())
    return vecs


def topk_energies(V, kmax, rng, n_draws=100):
    """V: (n, d). Returns (real_topk, random_topk_mean) for k=1..kmax."""
    norms = np.linalg.norm(V, axis=1)
    G = V @ V.T
    lam = np.linalg.eigvalsh(G)[::-1]
    tot = lam.sum()
    real = np.cumsum(lam) / tot
    rand = []
    for _ in range(n_draws):
        W = rng.normal(size=V.shape)
        W *= (norms[:, None] / np.linalg.norm(W, axis=1, keepdims=True))
        GW = W @ W.T
        lw = np.linalg.eigvalsh(GW)[::-1]
        rand.append(np.cumsum(lw) / lw.sum())
    rand = np.mean(np.asarray(rand), axis=0)
    km = min(kmax, len(lam))
    return real[:km], rand[:km]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--E", type=int, default=8,
                    help="E embedded in the delta npz filename "
                         "(run_arm.py saves with its --E, default 8)")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    rng = np.random.default_rng(0)

    per_matrix = []
    for seed in seeds:
        vdoms = {dom: load_delta_vecs(dom, seed, args.r, args.E)
                 for dom in DOMAINS}
        keys = sorted(next(iter(vdoms.values())).keys())
        for key in keys:
            # each key holds exactly one flattened matrix (72 keys =
            # 12 layers x 6 matrices); index [0] to drop the list wrap
            V = np.stack([vdoms[dom][key][0] for dom in DOMAINS])
            Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
            real, rand = topk_energies(Vn, args.r // 2, rng)
            # robustness: remove mean direction
            mu = Vn.mean(axis=0)
            mu /= np.linalg.norm(mu) + 1e-12
            Vp = Vn - (Vn @ mu)[:, None] * mu[None, :]
            Vp /= np.linalg.norm(Vp, axis=1, keepdims=True) + 1e-12
            realp, randp = topk_energies(Vp, args.r // 2, rng)
            # pairwise angles
            G = Vn @ Vn.T
            ang = np.arccos(np.clip(np.abs(G), 0, 1))
            iu = np.triu_indices_from(ang, k=1)
            per_matrix.append({
                "seed": seed, "layer": key[0], "matrix": key[1],
                "real_topk": real.tolist(),
                "rand_topk_mean": rand.tolist(),
                "real_topk_no_mean_dir": realp.tolist(),
                "rand_topk_no_mean_dir": randp.tolist(),
                "pairwise_angles_deg": ang[iu].tolist(),
                "min_angle_deg": float(ang[iu].min()),
                "max_angle_deg": float(ang[iu].max()),
            })

    out = {"r": args.r, "seeds": seeds,
           "n_matrices": len(per_matrix), "per_matrix": per_matrix}
    # pooled (k cannot exceed the number of domains)
    km = min(args.r // 2, len(DOMAINS))
    pooled_real = np.mean([m["real_topk"][:km] for m in per_matrix], 0)
    pooled_rand = np.mean([m["rand_topk_mean"][:km] for m in per_matrix], 0)
    pr = np.mean([m["real_topk_no_mean_dir"][:km] for m in per_matrix], 0)
    rr = np.mean([m["rand_topk_no_mean_dir"][:km] for m in per_matrix], 0)
    out["pooled"] = {
        "real_topk": pooled_real.tolist(),
        "rand_topk": pooled_rand.tolist(),
        "ratio": (pooled_real / (pooled_rand + 1e-12)).tolist(),
        "real_no_mean_dir": pr.tolist(),
        "rand_no_mean_dir": rr.tolist(),
        "angle_deg_mean": float(np.mean([np.mean(m["pairwise_angles_deg"])
                                          for m in per_matrix])),
        "angle_deg_min": float(min(m["min_angle_deg"] for m in per_matrix)),
        "angle_deg_max": float(max(m["max_angle_deg"] for m in per_matrix)),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)
    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ks = range(1, km + 1)
        ax[0].plot(ks, pooled_real, label="domain deltas")
        ax[0].plot(ks, pooled_rand, label="random (mean of 100)")
        ax[0].plot(ks, pr, "--", label="deltas, mean dir removed")
        ax[0].plot(ks, rr, "--", label="random, mean dir removed")
        ax[0].set_xlabel("k")
        ax[0].set_ylabel("cumulative energy fraction")
        ax[0].set_title(f"Q2: shared-basis energy, r={args.r}")
        ax[0].legend()
        angs = [m["pairwise_angles_deg"] for m in per_matrix]
        ax[1].hist([a for m in angs for a in m], bins=30)
        ax[1].set_xlabel("pairwise domain-subspace angle (deg)")
        ax[1].set_title("principal angles")
        fig.tight_layout()
        fig.savefig(args.fig, dpi=120)
        print("wrote", args.fig)


if __name__ == "__main__":
    main()
