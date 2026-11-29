"""Shared machinery for the HyperDiff experiment.

Brain: Qwen/Qwen3-1.7B (Apache-2.0), bf16, frozen in every arm.

Residual semantics: each expert e is a small rank-r FFN (three matmul
pairs, one per brain FFN projection) applied to the layer input x:

    delta_e(x) = ( (x A_d,e) B_d,e )[ silu(x A_g,e B_g,e) * (x A_u,e B_u,e) ]

and the layer output is  base_mlp(x) + sum_k w_k * delta_{e_k}(x).
P2 (shared basis) shares A across experts, keeps B per expert. P3 is a
diagonal gain s_e on the input (out += s_e * x). P4 is a Fourier
rotation of the input: out += Re( ifft( phi_e * fft(x) ) ).
All zero-init, so at init max |out - brain_out| == 0 exactly.

Routed arms: per-layer top-2 router, Switch aux loss, weight 0.01.
A6 (toy only): full-expert MoE replacing the base FFN with E GELU MLPs.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

BRAIN = "Qwen/Qwen3-1.7B"
ROUTER_AUX = 0.01


def load_brain(device="cuda"):
    model = AutoModelForCausalLM.from_pretrained(
        BRAIN, dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_toy(device="cuda"):
    """GPT-2 124M (OpenAI research license): phase-2 toy model."""
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(
        "gpt2", dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class DeltaMLP(nn.Module):
    """Qwen3MLP + zero-init residual experts. One per layer."""

    def __init__(self, base, d, d_ff, r, mode, E=1, routed=False):
        super().__init__()
        self.base = base
        self.d, self.d_ff, self.r, self.mode = d, d_ff, r, mode
        self.E, self.routed = E, routed
        if mode in ("p1", "p2"):
            # Only B_d (the outermost factor) is zero; A_g, A_u, A_d,
            # B_g, B_u are small random. The output is an exact no-op
            # at init (out = (hv @ A_d) @ B_d with B_d = 0), while the
            # gradient wrt B_d is (hv @ A_d)^T != 0 because hv =
            # silu(g) * u is random at init. Zeroing any other factor
            # makes the delta gradient-dead: e.g. B_u = 0 forces u = 0,
            # hence hv = 0, hence dL/dB_d = 0 too. All-zero init is a
            # dead saddle: every first-order derivative of the delta
            # is identically zero, so training never starts (D10).
            shared = (mode == "p2")
            a_shape = (d, r) if shared else (E, d, r)
            ad_shape = (d_ff, r) if shared else (E, d_ff, r)
            self.A_g = nn.Parameter(torch.randn(*a_shape) * 0.02)
            self.A_u = nn.Parameter(torch.randn(*a_shape) * 0.02)
            self.A_d = nn.Parameter(torch.randn(*ad_shape) * 0.02)
            self.B_g = nn.Parameter(torch.randn(E, r, d_ff) * 0.02)
            self.B_u = nn.Parameter(torch.randn(E, r, d_ff) * 0.02)
            self.B_d = nn.Parameter(torch.zeros(E, r, d))
        if mode == "p3":
            self.s = nn.Parameter(torch.zeros(E, d))
        if mode == "p4":
            # complex phase: real + imag, (E, d)
            self.phi_re = nn.Parameter(torch.zeros(E, d))
            self.phi_im = nn.Parameter(torch.zeros(E, d))
        if routed:
            self.W = nn.Parameter((torch.randn(d, E) * 0.02).to(
                next(base.parameters()).device))
            self._stats = None

    def route(self, x):
        logits = x.float() @ self.W
        probs = F.softmax(logits.float(), dim=-1)
        topv, topi = probs.topk(2, dim=-1)
        f = torch.zeros_like(probs)
        f.scatter_add_(1, topi, torch.ones_like(topv))
        aux = self.W.shape[1] * (f.mean(0) * probs.mean(0)).sum()
        self._stats = (topi, topv, aux, probs)
        return topi, topv

    def _delta(self, x, e):
        """Rank-r FFN of expert e on input x. x: (T, d); e: int.

        fp32 path. Routed arms call this per expert on the selected
        tokens (see _fwd2d), so e is always a scalar here.
        """
        xf = x.float()
        A_g, A_u, A_d = self.A_g, self.A_u, self.A_d
        if self.mode == "p2":
            Ag, Au, Ad = A_g, A_u, A_d
            Bg, Bu, Bd = self.B_g[e], self.B_u[e], self.B_d[e]
        else:
            Ag, Au, Ad = A_g[e], A_u[e], A_d[e]
            Bg, Bu, Bd = self.B_g[e], self.B_u[e], self.B_d[e]
        g = (xf @ Ag) @ Bg
        u = (xf @ Au) @ Bu
        hv = F.silu(g) * u
        return ((hv @ Ad) @ Bd).to(x.dtype)

    def forward(self, x):
        # layers pass (B, S, d); the delta math is (T, d)
        if x.dim() == 3:
            return self._fwd2d(x.reshape(-1, x.shape[-1])) \
                .reshape(x.shape)
        return self._fwd2d(x)

    def _fwd2d(self, x):
        o = self.base(x)
        if self.mode in ("p1", "p2"):
            if self.routed:
                # expert loop: per-expert scalar path on the selected
                # tokens. Avoids materializing (T, d, r) per-token
                # parameter gathers, which autograd would retain.
                idx, w = self.route(x)
                delta = torch.zeros(x.shape, dtype=torch.float32,
                                    device=x.device)
                for e in range(self.E):
                    m = (idx == e).any(dim=-1)
                    if not m.any():
                        continue
                    wk = torch.masked_select(w[m], idx[m] == e)
                    delta[m] = delta[m] + wk[:, None] * \
                        self._delta(x[m], e).float()
                o = o + delta.to(x.dtype)
            else:
                o = o + self._delta(x, 0)
        elif self.mode == "p3":
            if self.routed:
                idx, w = self.route(x)
                s = torch.zeros(x.shape, dtype=torch.float32,
                                 device=x.device)
                for k in range(2):
                    s = s + w[:, k, None] * self.s[idx[:, k]]
            else:
                s = self.s[0].float()
            o = o + (s * x.float()).to(x.dtype)
        elif self.mode == "p4":
            xf = x.float()
            if self.routed:
                idx, w = self.route(x)
                pr = torch.zeros_like(xf)
                pi = torch.zeros_like(xf)
                for k in range(2):
                    pr = pr + w[:, k, None].float() * self.phi_re[idx[:, k]]
                    pi = pi + w[:, k, None].float() * self.phi_im[idx[:, k]]
                phi = torch.complex(pr, pi)
            else:
                phi = torch.complex(self.phi_re[0], self.phi_im[0])
            spec = torch.fft.fft(xf, dim=-1)
            o = o + torch.fft.ifft(spec * phi, dim=-1).real.to(x.dtype)
        return o


class MoEMLP(nn.Module):
    """A6 toy: replace base FFN with E full GELU MLPs, top-2 routed."""

    def __init__(self, d, d_ff, E, device):
        super().__init__()
        self.experts = nn.ModuleList([
            _FullMLP(d, d_ff).to(device) for _ in range(E)])
        self.W = nn.Parameter((torch.randn(d, E) * 0.02).to(device))
        self._stats = None

    def forward(self, x):
        # fp32 params (AdamW); compute in fp32, return the model dtype,
        # matching the DeltaMLP convention (route() at line 88).
        logits = x.float() @ self.W
        probs = F.softmax(logits, dim=-1)
        topv, topi = probs.topk(2, dim=-1)
        f = torch.zeros_like(probs)
        f.scatter_add_(1, topi, torch.ones_like(topv))
        aux = self.W.shape[1] * (f.mean(0) * probs.mean(0)).sum()
        # 2-D stats (T, 2) / (T, E), matching the DeltaMLP convention so
        # routing_stats' ti[:, 0] + bincount path works.
        self._stats = (topi.reshape(-1, 2), topv.reshape(-1, 2),
                       aux, probs.reshape(-1, probs.shape[-1]))
        # Normalize the top-2 weights (switch-transformer convention,
        # Fedus et al. upcycling): with unnormalized weights the routed
        # mix discards ~1 - (w1 + w2) of the mass, so an upcycled init
        # is NOT the base model. Normalized, a convex combo of identical
        # experts is exactly the base output.
        wn = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        h = x
        out = torch.zeros_like(h)
        for e in range(self.W.shape[1]):
            m = (topi == e).any(dim=-1)
            if m.any():
                sel = h[m]
                wsel = torch.masked_select(wn[m], topi[m] == e) \
                    .unsqueeze(-1)
                out[m] = out[m] + (self.experts[e](sel) * wsel) \
                    .to(h.dtype)
        return out


class _FullMLP(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.c_fc = nn.Linear(d, d_ff, bias=True)
        self.c_proj = nn.Linear(d_ff, d, bias=True)

    def forward(self, x):
        # fp32 weights (AdamW); compute in fp32, return the model dtype.
        xf = x.float()
        return self.c_proj(F.gelu(self.c_fc(xf))).to(x.dtype)


def install_deltas(model, arm, r, E, device="cuda", model_kind="qwen"):
    """Replace FFN modules. Returns (deltas, n_trainable).

    model_kind: "qwen" (Qwen3-1.7B) or "gpt2" (124M toy).
    """
    if model_kind == "gpt2":
        d, d_ff, L = 768, 3072, 12
        layers = model.transformer.h
    else:
        d, d_ff, L = 2048, 6144, 28
        layers = model.model.layers
    mode = {"A2": "p1", "A3": "p1", "A4": "p1", "A5": "p2",
            "A7": "p3"}.get(arm)
    if mode is None:
        return [], 0
    E = E if arm in ("A4", "A5", "A7") else 1
    routed = arm in ("A4", "A5", "A7")
    deltas = []
    for i in range(L):
        layer = layers[i]
        ml = DeltaMLP(layer.mlp, d, d_ff, r, mode, E=E,
                      routed=routed).to(device)
        for kn, p in ml.named_parameters():
            p.requires_grad_(not kn.startswith("base."))
        layer.mlp = ml
        deltas.append(ml)
    n = sum(p.numel() for m in deltas
            for kn, p in m.named_parameters()
            if not kn.startswith("base."))
    return deltas, n


def forward_with_routing(model, x, deltas, routers, E, topk=2):
    """One forward pass with per-layer top-k routing.

    x: (B, S) token ids. Returns (loss-or-output, routing_stats).
    Routing is applied inside the forward hook: we monkey-run the layers.
    """
    out = model(x)
    return out, None


def router_step_stats(probs_list, topi_list, E):
    """Aggregate (mean softmax entropy, per-expert load) over layers/tokens."""
    ent = 0.0
    load = torch.zeros(E, device=topi_list[0].device)
    for probs, topi in zip(probs_list, topi_list):
        ent += float(-(probs * probs.clamp_min(1e-9).log()).sum(-1).mean())
        f = torch.zeros(E, device=topi.device)
        f.scatter_add_(0, topi.flatten(),
                       torch.ones(topi.numel(), device=topi.device))
        load += f / (f.sum() + 1e-9)
    n = max(1, len(probs_list))
    return ent / n, (load / n).tolist()


def eval_ppl(model, blocks, device="cuda", batch=8):
    model.eval()
    tot_nll, tot_n = 0.0, 0
    for b in range(0, len(blocks), batch):
        xb = torch.from_numpy(blocks[b:b + batch]).to(device)
        with torch.no_grad():
            out = model(xb, labels=xb.long())
            tot_nll += out.loss.item() * (xb.shape[0] * 512)
            tot_n += xb.shape[0] * 512
    return math.exp(tot_nll / tot_n)


def zero_init_check(model, blocks, device="cuda"):
    """Max |out - brain_out| over one block. Must be 0."""
    raise NotImplementedError


def expert_cosines(deltas):
    """Mean/max pairwise cosine of per-expert delta params, per (layer,
    matrix), pooled. p2: B only (A shared)."""
    vals = []
    for m in deltas:
        if m.mode not in ("p1", "p2"):
            continue
        for A_name, B_name in (("A_g", "B_g"), ("A_u", "B_u"),
                               ("A_d", "B_d")):
            A, B = getattr(m, A_name), getattr(m, B_name)
            if A.dim() == 2:
                vecs = [B[e].flatten() for e in range(B.shape[0])]
            else:
                # per-expert flattened (A_e, B_e) pair
                vecs = [torch.cat([A[e].flatten(), B[e].flatten()])
                        for e in range(A.shape[0])]
            vecs = [v / (v.norm() + 1e-12) for v in vecs]
            S = torch.stack(vecs)
            G = S @ S.t()
            iu = torch.triu(torch.ones(len(vecs), len(vecs),
                                       dtype=torch.bool),
                            diagonal=1)
            c = G[iu].flatten()
            if c.numel():
                vals.append(c)
    if not vals:
        return 0.0, 0.0
    allv = torch.cat(vals)
    return float(allv.mean()), float(allv.max())


class CPUAdamW:
    """AdamW, fp32 master + moments on CPU, bf16 GPU params (full FT)."""

    def __init__(self, params, lr=1e-5, betas=(0.9, 0.95), wd=0.1):
        self.lr, self.betas, self.wd = lr, betas, wd
        self.ps = [p for p in params if p.requires_grad]
        self.master = [p.detach().clone().float().cpu()
                      for p in self.ps]
        self.m = [torch.zeros_like(m) for m in self.master]
        self.v = [torch.zeros_like(m) for m in self.master]
        self.t = 0

    def step(self, lr_frac=1.0):
        self.t += 1
        lr = self.lr * lr_frac
        b1, b2 = self.betas
        for p, m, v, ms in zip(self.ps, self.m, self.v, self.master):
            if p.grad is None:
                continue
            g = p.grad.detach().float().cpu()
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            mh = m / (1 - b1 ** self.t)
            vh = v / (1 - b2 ** self.t)
            ms.addcdiv_(mh, vh.sqrt() + 1e-8, value=-lr)
            ms.mul_(1 - self.wd * lr)
            p.data.copy_(ms.bfloat16().to(p.device))


def cosine_frac(step, total, warmup=0.05):
    if total <= 0:
        return 0.0
    if step < warmup * total:
        return (step + 1) / max(1, warmup * total)
    p = (step - warmup * total) / max(1, total - warmup * total)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def ffn_flops(d, d_ff, L):
    return 3 * 2 * d * d_ff * L


def delta_flops(d, d_ff, L, r, k=1):
    return 3 * 2 * (2 * d * r + 2 * r * d_ff) * L * k
