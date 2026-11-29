"""Train and evaluate one arm of the HyperDiff experiment.

Usage:
  .venv/bin/python experiments/scripts/run_arm.py \
      --arm A2 --domains web --seed 1 --r 16 \
      [--train-blocks 1024] [--lr X] [--tag lr5e-4]

Writes experiments/results/{arm}_{domains}_{seed}[_{tag}].json and, for
residual arms, the final delta state under experiments/results/deltas/.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

import common

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments" / "data"
RES = ROOT / "experiments" / "results"
LOGS = ROOT / "experiments" / "logs"

DOMAINS = ["web", "code", "math", "science", "dialogue", "lowres"]
DEFAULT_LR = {"A0": 0.0, "A1": 1e-5, "A2": 5e-4, "A3": 5e-4,
              "A4": 5e-4, "A5": 5e-4, "A7": 5e-4, "A6": 3e-5}
ROUTER_LR = 1e-3


def load_blocks(name, kind):
    z = np.load(DATA / name / f"{kind}.npz")
    return z["ids"]


def mixture_blocks(seed, per_domain=None):
    rng = np.random.default_rng(seed)
    parts = []
    for d in DOMAINS:
        b = load_blocks(d, "train")
        if per_domain and len(b) > per_domain:
            sel = rng.choice(len(b), per_domain, replace=False)
            b = b[sel]
        parts.append(b)
    allb = np.concatenate(parts)
    perm = rng.permutation(len(allb))
    return allb[perm]


def build(arm, r, E, toy=False):
    """Returns (model, deltas, n_train, kind, gpt2tok-or-None)."""
    if toy:
        from transformers import AutoTokenizer
        model = common.load_toy()
        gpt2tok = AutoTokenizer.from_pretrained("gpt2")
        d, d_ff, L = 768, 3072, 12
        if arm == "A6":
            for i in range(L):
                m = common.MoEMLP(d, d_ff, E, "cuda")
                base = model.transformer.h[i].mlp
                # Upcycle (BRIEF Q5 "upcycled FFN experts"): every expert
                # starts as a copy of the base FFN, so the MoE layer is
                # an exact no-op at init (a convex combo of identical
                # experts is the base output) and training specializes
                # the experts. Random init instead starts the run from a
                # destroyed model (see RESULTS.md D15). The base GPT-2
                # Conv1D weights are (in, out); _FullMLP Linears are
                # (out, in), so transpose.
                with torch.no_grad():
                    for e in m.experts:
                        e.c_fc.weight.copy_(base.c_fc.weight.t())
                        e.c_fc.bias.copy_(base.c_fc.bias)
                        e.c_proj.weight.copy_(base.c_proj.weight.t())
                        e.c_proj.bias.copy_(base.c_proj.bias)
                model.transformer.h[i].mlp = m
            n = sum(p.numel() for h in model.transformer.h
                    for p in h.mlp.parameters())
            return model, [h.mlp for h in model.transformer.h], \
                n, "toy", gpt2tok
        if arm in ("A2", "A3", "A4", "A5", "A7"):
            deltas, n = common.install_deltas(
                model, arm, r, E, model_kind="gpt2")
            return model, deltas, n, "toy", gpt2tok
        return model, [], 0, "toy", gpt2tok  # A0
    model = common.load_brain()
    if arm == "A1":
        for p in model.parameters():
            p.requires_grad_(True)
        n = sum(p.numel() for p in model.parameters())
        return model, [], n, "fullft", None
    if arm in ("A2", "A3", "A4", "A5", "A7"):
        deltas, n = common.install_deltas(model, arm, r, E)
        return model, deltas, n, "brain", None
    return model, [], 0, "brain", None  # A0


@torch.no_grad()
def eval_domain_ppl(model, blocks, cap_bytes=900 * 2 ** 20):
    """Token-weighted PPL. The eval batch is capped so the fp32
    cross-entropy buffer (T x vocab x 4 B) stays under cap_bytes:
    at T=4096 that buffer is 2.32 GiB for Qwen3 (vocab 151669) and
    OOMs 16 GB; ~0.86 GiB for gpt2 (vocab 50257).
    """
    vocab = model.config.vocab_size
    batch = max(1, min(8, cap_bytes // (512 * vocab * 4)))
    tot_nll, tot_n = 0.0, 0
    for b in range(0, len(blocks), batch):
        xb = torch.from_numpy(blocks[b:b + batch]).cuda()
        out = model(xb, labels=xb.long())
        tot_nll += out.loss.item() * (xb.shape[0] * 512)
        tot_n += xb.shape[0] * 512
    return math.exp(tot_nll / tot_n)


def routing_stats(deltas, n_layers):
    probs, tops = [], []
    for m in deltas:
        st = getattr(m, "_stats", None)
        if st is not None:
            probs.append(st[3])
            tops.append(st[0])
    if not probs:
        return None
    E = probs[0].shape[-1]
    dev = probs[0].device
    ent = 0.0
    load = torch.zeros(E, device=dev)
    top1 = torch.zeros(E, device=dev)
    for pr, ti in zip(probs, tops):
        ent += float(-(pr * pr.clamp_min(1e-9).log()).sum(-1).mean())
        f = torch.zeros(E, device=dev)
        f.scatter_add_(0, ti.flatten(),
                       torch.ones(ti.numel(), device=dev))
        load += f / (f.sum() + 1e-9)
        t1 = ti[:, 0]
        c = torch.bincount(t1, minlength=E)
        top1 += c.float() / t1.numel()
    n = len(probs)
    return {"entropy": ent / n,
            "load": (load / n).tolist(),
            "top1_frac": (top1 / n).tolist()}


def save_deltas(deltas, path):
    state = {}
    for i, m in enumerate(deltas):
        for k, v in m.state_dict().items():
            if k.startswith("base."):
                continue
            state[f"L{i}.{k}"] = v.detach().cpu().half().numpy()
    np.savez_compressed(path, **state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["A0", "A1", "A2", "A3", "A4", "A5", "A6",
                             "A7"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--domains", default=",".join(DOMAINS))
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--E", type=int, default=8)
    ap.add_argument("--train-blocks", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--acc", type=int, default=1)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--tune", action="store_true",
                    help="LR search mode: train on web tune blocks 0-100, "
                         "eval on 100-150")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    doms = args.domains.split(",")
    single = args.arm in ("A1", "A2")
    dom = doms[0] if single else "mix"
    if args.tune:
        doms, single, dom = ["web"], True, "web"

    # data
    if args.tune:
        blocks = load_blocks("web", "tune")[:100]
    elif single:
        blocks = load_blocks(dom, "train")[:args.train_blocks]
    else:
        blocks = mixture_blocks(args.seed,
                                per_domain=args.train_blocks)

    # model
    model, deltas, n_train, kind, gpt2tok = build(
        args.arm, args.r, args.E, toy=args.toy)

    if args.toy:
        # re-tokenize with the GPT-2 BPE for the toy model
        from transformers import AutoTokenizer
        qtok = AutoTokenizer.from_pretrained(common.BRAIN)
        dec = []
        for b in blocks:
            t = qtok.decode(b.tolist(), skip_special_tokens=True)
            enc = gpt2tok(t, add_special_tokens=False)["input_ids"]
            dec.append(np.asarray(enc, dtype=np.int32))
        blocks = np.stack([np.pad(d[:512], (0, max(0, 512 - len(d))))
                           for d in dec], dtype=np.int32)
        valcache = {}
    elif args.tune:
        valcache = {"web": load_blocks("web", "tune")[100:150]}
    else:
        valcache = {d: load_blocks(d, "val") for d in
                    (doms if single else DOMAINS)}

    # zero-init check: per-layer mlp(x) == base_mlp(x) on 2 blocks,
    # at layer-0 hidden state (embedding output)
    zic = None
    if deltas and hasattr(deltas[0], "base"):
        emb = (model.transformer.wte if kind == "toy"
               else model.model.embed_tokens)
        with torch.no_grad():
            h = emb(torch.from_numpy(blocks[0:2]).cuda())
            for m in deltas:
                zic = max(zic or 0.0,
                          float((m(h) - m.base(h)).abs().max()))
        print(f"zero-init max|delta| = {zic}", flush=True)

    # optimizer
    lr = args.lr if args.lr is not None else DEFAULT_LR[args.arm]
    # micro=2 (T=1024) for all arms: attention score retention at
    # T=4096 (~1.3 GB/layer gpt2, ~0.5 GB Qwen3) OOMs 16 GB (D9).
    # A1 (full FT) peaks above 16 GB at micro=2 with TTS holding
    # 3.2 GB; micro=1/acc=2 halves the activation peak while keeping
    # the effective batch (2 blocks = 1024 tokens) identical (D11).
    if kind == "fullft" and args.micro is None:
        micro, acc = 1, 2
    else:
        micro = args.micro if args.micro is not None else 2
        acc = args.acc
    if kind == "fullft":
        model.gradient_checkpointing_enable()
        opt = common.CPUAdamW(model.parameters(), lr=lr, wd=0.1)
    elif n_train > 0:
        if args.toy and args.arm == "A6":
            groups = [{"params": [p for h in model.transformer.h
                                   for p in h.mlp.parameters()],
                        "lr": lr}]
        else:
            router_ids = {id(m.W) for m in deltas if hasattr(m, "W")}
            rest = [p for m in deltas for kn, p in m.named_parameters()
                     if not kn.startswith("base.")
                     and id(p) not in router_ids]
            rps = [m.W for m in deltas if hasattr(m, "W")]
            groups = []
            if rest:
                groups.append({"params": rest, "lr": lr})
            if rps:
                groups.append({"params": rps, "lr": ROUTER_LR})
        opt = AdamW(groups, weight_decay=0.0)
        for g in opt.param_groups:
            g["initial_lr"] = g["lr"]
    else:
        opt = None  # A0: eval only

    n_steps = len(blocks) // (micro * acc)
    log = LOGS / f"{args.arm}_{dom}_s{args.seed}_{args.tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = 0
    if opt is not None:
        model.train()
        for ep in range(1):
            rng = np.random.default_rng(args.seed + ep)
            order = rng.permutation(len(blocks) // (micro * acc) *
                                     (micro * acc))
            for s in range(n_steps):
                chunk = order[s * micro * acc:
                              (s + 1) * micro * acc]
                model.zero_grad(set_to_none=True)
                loss_v = 0.0
                for mi in range(0, len(chunk), micro):
                    xb = torch.from_numpy(
                        blocks[chunk[mi:mi + micro]]).cuda()
                    out = model(xb, labels=xb.long())
                    loss_v += out.loss.item() / acc
                    (out.loss / acc).backward()
                if kind != "fullft":
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in opt.param_groups for p in g["params"]],
                        1.0)
                frac = common.cosine_frac(step, n_steps)
                if kind == "fullft":
                    opt.step(frac)
                else:
                    for g in opt.param_groups:
                        g["lr"] = g["initial_lr"] * frac
                    opt.step()
                step += 1
                if step % 16 == 0 or step == n_steps:
                    dt = time.time() - t0
                    tps = step * micro * acc * 512 / dt
                    eta = (n_steps - step) * dt / max(1, step)
                    print(f"[{args.arm} s{args.seed}] step {step}/{n_steps} "
                          f"loss {loss_v:.4f} {tps:.0f} tok/s ETA "
                          f"{eta/60:.1f}m", flush=True)
                    with open(log, "a") as f:
                        f.write(f"step {step} loss {loss_v:.4f} "
                                 f"tok/s {tps:.0f}\n")
    model.eval()

    # eval: free the stale training gradients (3.4 GiB for A1) so the
    # eval forward (fp32 cross-entropy buffer) has headroom
    if opt is not None:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    out = {"arm": args.arm, "domains": doms, "seed": args.seed,
           "r": args.r, "E": args.E, "kind": kind,
           "trainable_params": n_train,
           "train_tokens": len(blocks) * 512,
           "zero_init_maxdiff": zic,
           "wall_min": (time.time() - t0) / 60,
           "lr": lr, "micro": micro, "acc": acc,
           "hardware": "1x RTX 5080 Laptop (16GB), torch 2.15.0+cu132",
           "ppl": {}}
    eval_doms = doms if single else DOMAINS
    for d in eval_doms:
        if args.toy:
            if d not in valcache:
                vb = load_blocks(d, "val")
                txt = qtok.decode(vb[:, :].reshape(-1).tolist(),
                                   skip_special_tokens=True)
                enc = gpt2tok(txt, add_special_tokens=False)["input_ids"]
                enc = np.asarray(enc, dtype=np.int32)
                flat = enc[:enc.size // 512 * 512].reshape(-1, 512)
                valcache[d] = flat[:max(1, min(len(vb), len(flat)))]
            vblocks = valcache[d]
        else:
            vblocks = valcache[d]
        out["ppl"][d] = eval_domain_ppl(model, vblocks)
    # mixture ppl = token-weighted mean of per-domain (equal block counts)
    ppls = [math.log(out["ppl"][d]) for d in eval_doms]
    out["ppl"]["mixture"] = math.exp(sum(ppls) / len(ppls))
    if deltas and any(hasattr(m, "_stats") for m in deltas):
        rs = routing_stats(deltas, len(deltas))
        if rs:
            out["routing"] = rs
    if deltas and getattr(deltas[0], "mode", None) in ("p1", "p2"):
        mu, mx = common.expert_cosines(deltas)
        out["expert_cosine"] = {"mean": mu, "max": mx}
    if args.toy and args.arm == "A6":
        d, d_ff, L = 768, 3072, 12
        out["active_flops_per_token_ffn"] = 2 * 2 * d * d_ff * L * 2
        out["brain_ffn_flops"] = 3 * 2 * d * d_ff * L
    else:
        d, d_ff, L = (768, 3072, 12) if args.toy else (2048, 6144, 28)
        out["brain_ffn_flops"] = common.ffn_flops(d, d_ff, L)
        if deltas and hasattr(deltas[0], "mode") \
                and deltas[0].mode in ("p1", "p2"):
            k = 2 if args.arm in ("A4", "A5") else 1
            out["delta_flops_per_token"] = \
                common.delta_flops(d, d_ff, L, args.r, k)
    tag = f"_{args.tag}" if args.tag else ""
    if deltas and args.arm in ("A2", "A4", "A5", "A7"):
        dp = RES / "deltas" / \
            f"{args.arm}_{dom}_s{args.seed}_r{args.r}E{args.E}{tag}.npz"
        dp.parent.mkdir(parents=True, exist_ok=True)
        save_deltas(deltas, dp)
        out["delta_file"] = str(dp)

    RES.mkdir(parents=True, exist_ok=True)
    rp = RES / f"{args.arm}_{dom}_s{args.seed}_r{args.r}E{args.E}{tag}.json"
    rp.write_text(json.dumps(out, indent=1))
    print(f"wrote {rp}", flush=True)


if __name__ == "__main__":
    main()
