"""Assemble Q1-Q4 tables from experiments/results/*.json (qwen runs).

Q1: per domain, fraction of full-FT gain recovered by the rank-r
    residual: (log PPL_A0 - log PPL_A2r) / (log PPL_A0 - log PPL_A1),
    mean and std over seeds, for each r.
Q3: A5 (P2) vs A4 (P1) mixture PPL at matched params.
Q4: A4/A5 (routed) vs A3 (shared) mixture PPL.
Q5: A6 toy vs best program arm (toy), from the toy JSONs.

Writes experiments/results/summary_q1.csv and prints markdown tables.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results"
DOMAINS = ["web", "code", "math", "science", "dialogue", "lowres"]


def load(arm):
    out = []
    for f in RES.glob(f"{arm}_*.json"):
        if "tune" in f.name or "canary" in f.name or "_toy" in f.name:
            continue
        j = json.load(open(f))
        # kind is "brain" (delta arms), "fullft" (A1), or "toy" (A6 gpt2).
        # Toy rows are also excluded by the name filter above; drop them
        # here too so a stray file cannot pollute the qwen tables.
        if j.get("kind") == "toy":
            continue
        out.append(j)
    return out


def main():
    a0 = load("A0")
    a0ppl = {d: [j["ppl"].get(d) for j in a0] for d in DOMAINS}
    a1 = defaultdict(list)
    for j in load("A1"):
        a1[j["domains"][0]].append(j["ppl"][j["domains"][0]])
    a2 = defaultdict(lambda: defaultdict(list))
    for j in load("A2"):
        d = j["domains"][0]
        a2[d][j["r"]].append(j["ppl"][d])
    mix = {a: [j["ppl"]["mixture"] for j in load(a)]
           for a in ("A3", "A4", "A5")}

    rows = []
    print("### Q1: rank curve (fraction of full-FT gain recovered)\n")
    print("| domain | A0 | A1 (3s) | " +
          " | ".join(f"r={r}" for r in sorted({r for v in a2.values()
                                               for r in v})) + " |")
    print("|---|---|---|" + "---|" * 8)
    ranks = sorted({r for v in a2.values() for r in v})
    for d in DOMAINS:
        b = a0ppl[d][0]
        ft = a1[d]
        line = [d, f"{b:.2f}"]
        line.append(f"{min(ft):.2f}" if ft else "—")
        for r in ranks:
            vals = a2[d].get(r, [])
            if not ft or not vals:
                line.append("—")
                continue
            fr = [(math.log(b) - math.log(v)) /
                  (math.log(b) - math.log(f))
                  for v, f in zip(vals, ft)]
            rows.append({"domain": d, "r": r, "frac_mean":
                          sum(fr) / len(fr), "frac_std":
                          (max(fr) - min(fr)) / 2,
                          "ppl": vals[0]})
            line.append(f"{sum(fr)/len(fr):.2f}±{(max(fr)-min(fr))/2:.2f}")
        print("| " + " | ".join(line) + " |")

    print("\n### Q3/Q4: mixture PPL (lower is better)\n")
    print("| arm | description | seeds |")
    print("|---|---|---|")
    for a, desc in (("A3", "shared rank-16 residual"),
                    ("A4", "routed P1 pool E=8"),
                    ("A5", "routed P2 pool E=8")):
        v = mix[a]
        if v:
            print(f"| {a} | {desc} | {', '.join(f'{x:.2f}' for x in v)} |")
        else:
            print(f"| {a} | {desc} | (not run) |")

    out = RES / "summary_q1.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["domain", "r",
                                           "frac_mean", "frac_std",
                                           "ppl"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
