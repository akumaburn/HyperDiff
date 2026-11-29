"""Q1 rank curve: fraction of full-FT gain recovered by the rank-r
residual, per domain, r in {4, 8, 16, 32, 64}, error bars over seeds.

Reads experiments/results/*.json (A0, A1, A2) and writes
experiments/figures/rank_curve.png and rank_curve.csv.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results"
FIG = ROOT / "experiments" / "figures"
FIG.mkdir(exist_ok=True)
DOMAINS = ["web", "code", "math", "science", "dialogue", "lowres"]


def load(prefix):
    out = {}
    for f in RES.glob(f"{prefix}_*.json"):
        if "tune" in f.name or "canary" in f.name or "_toy" in f.name:
            continue
        j = json.load(open(f))
        # kind is "brain" (delta arms), "fullft" (A1), or "toy" (A6 gpt2).
        if j.get("kind") == "toy":
            continue
        out[f.name] = j
    return out


def ppl_of(j, dom):
    p = j["ppl"].get(dom)
    return p if p is not None else j["ppl"].get("mixture")


a0 = {j["seed"]: j for j in load("A0").values()}
a0ppl = {d: [ppl_of(j, d) for j in a0.values()] for d in DOMAINS}

a1 = defaultdict(list)  # dom -> [ppl per seed]
for j in load("A1").values():
    d = j["domains"][0]
    a1[d].append(ppl_of(j, d))

a2 = defaultdict(lambda: defaultdict(list))  # dom -> r -> [ppl]
for j in load("A2").values():
    d = j["domains"][0]
    a2[d][j["r"]].append(ppl_of(j, d))

rows = []
fig, ax = plt.subplots(figsize=(8, 5))
for d in DOMAINS:
    brain = a0ppl[d][0]  # A0 is a single eval-only run
    ft = a1[d]           # 3 seeds, file-glob (seed) order
    ranks = sorted(a2[d])
    xs, ys, ys2 = [], [], []
    for r in ranks:
        vals = a2[d][r]
        if not ft or len(vals) != len(ft):
            continue  # A1 ceiling missing for this domain
        fracs = [(math.log(brain) - math.log(v)) /
                 (math.log(brain) - math.log(f))
                 for v, f in zip(vals, ft)]
        xs.append(r)
        ys.append(sum(fracs) / len(fracs))
        ys2.append((max(fracs) - min(fracs)) / 2 or 1e-3)
        for i, (v, fr) in enumerate(zip(vals, fracs)):
            rows.append({"domain": d, "r": r, "seed": i + 1,
                         "frac": fr})
    if xs:
        ax.errorbar(xs, ys, yerr=ys2, marker="o", ms=4,
                    label=d, capsize=3)
ax.set_xscale("log", base=2)
ax.set_xticks([4, 8, 16, 32, 64])
ax.set_xticklabels([4, 8, 16, 32, 64])
ax.set_ylim(0, max(1.2, 1.05))
ax.set_xlabel("rank r")
ax.set_ylabel("fraction of full-FT gain recovered")
ax.set_title("Q1: rank-r residual vs full fine-tuning (3 seeds)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "rank_curve.png", dpi=140)
with open(FIG / "rank_curve.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["domain", "r", "seed", "frac"])
    w.writeheader()
    w.writerows(rows)
print("wrote", FIG / "rank_curve.png", "and rank_curve.csv",
      f"({len(rows)} rows)")
