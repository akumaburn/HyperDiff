# HyperDiff

A dense, VRAM-resident base model with algorithmic experts. The base model
(a dense 12B "brain") stays in VRAM at all times. Each mixture-of-experts
expert is a small program: a fixed algorithm from a compact DSL plus a
short argument vector (KB to hundreds of KB). The program runs on top of
the brain's computation, so serving a token never streams expert weights.
A 128×32 expert pool that a full-expert design stores as ~1.1 TB of
weights occupies 2.1 GB (rank programs) or 33.6 MB (gain and rotation
programs).

## The problem

Classical MoE scales total parameters by adding full experts. A 12B-class
model with 128 full SwiGLU FFN experts per layer (d=4096, d_ff=11008,
L=32) holds about 554B expert parameters (~1.1 TB in bf16). Inference
streams the routed expert's weights from HBM or SSD for every token
(~271 MB per top-1 135M-param expert). The model is bandwidth-bound, and
the expert pool is what pushes it past a single GPU.

## The idea

- **Brain.** A dense 12B model, resident in VRAM at all times (24 GB bf16,
  12 GB fp8). It owns attention, embeddings, and a generic FFN path.
- **Program experts.** Expert e is not a weight matrix. It is a program:

  ```text
  y = brain(x) + program_e(x)        # e = router(x), top-k over E experts
  ```

  The router picks which program runs; the argument vector is the only
  per-expert state, and it is what gets trained and stored.
- **DSL constraints.** Every program in the family obeys three
  constraints:
  1. **Compressible.** The whole expert serializes in at most a few
     hundred KB (P1), a few KB for P3/P4 — 500× to 33,000× smaller than a
     full expert.
  2. **Fast.** At most ~1% of the brain's per-token FLOPs.
  3. **Trainable.** End-to-end differentiable in the arguments; no
     discrete search at training time. The program family is fixed; the
     arguments are continuous.
- **No-op init.** Arguments at init give zero output, so an expert is a
  no-op until trained. Experts can be added or swapped without disturbing
  the brain; at start, the model is exactly the dense brain.

The reference DSL (implemented in `sketch/diff_program.py`; d=4096, r=32):

| Program | Algorithm | Arguments | Bytes/expert-layer (bf16) | FLOPs/token/layer |
|---|---|---|---|---|
| P1 LowRank | `silu(x·A_e)·B_e` | A_e (d·r), B_e (r·d) | 512 KB | 0.52 M |
| P2 SharedBasis | `silu(x·A_s)·B_e`, A_s fixed shared | B_e (r·d) | 256 KB | 0.52 M |
| P3 DiagGain | `s_e ⊙ silu(x)` | s_e (d) | 8 KB | ~0.004 M |
| P4 Fourier | `Re(IFFT(φ_e ∘ FFT(x)))` | φ_e (d) | 8 KB | ~0.49 M |

**The role of the program family.** Each program is a claim about what the
specialization *is*: rank-r says "a low-rank correction"; a diagonal gain
says "per-channel rescaling"; a Fourier program says "a frequency-domain
rotation". The router then allocates *kinds* of specialization, not only
quantities of it. That is the inductive bias the design offers.

**Training.** Arguments train with plain SGD/Adam; the backprop graph
through a program is tiny (a few small matmuls at most), so per-expert
training is cheap even with hundreds of experts. Program *selection* is
discrete: v1 keeps the family fixed per layer, and a per-token program
gate (Gumbel-softmax over the family) comes after the arguments are
validated.

## Results

A decision experiment (pre-registered in `experiments/BRIEF.md`, results
and deviations in `experiments/RESULTS.md`) ran the frozen-brain recipe
on a 1.7B brain (Qwen3-1.7B, d=2048, L=28, bf16) across six licensed
text domains, with rank-r program residuals (P1/P2), a full-expert MoE
reference, and three seeds per arm. One 16 GB GPU, ~23 h total.

Headline: **the domain-specific part of fine-tuning is small, shared,
and cheap to store — and the simplest configuration wins.**

- **Small.** A rank-16 per-domain residual recovers 92–99 % of the full
  fine-tuning gain (mean 95.7 %; pre-registered bar 80 %), and the
  recovery curve is flat from rank 4. Example, web-domain val PPL:
  frozen brain 27.75 → full fine-tune 20.26 → rank-16 residual 20.35.
- **Shared.** Across domains the residuals are nearly collinear: one
  shared direction carries 62 % of the delta energy (3.7× the random
  baseline), and pairwise domain-subspace angles average ~1°. The
  specialization is mostly scale, not direction.
- **Cheap.** A program pool storing 1/50.8 of a full-expert MoE's
  parameters (8.92M vs 453.4M, toy scale) lands within 0.72 PPL points
  of it (pre-registered bar: 1 point). Mixture val PPL, toy gpt2 brain:
  frozen 28.07, rank-8 pool 22.80, full experts 22.08.
- **No router needed (at this scale).** Routed 8-expert pools beat a
  single shared residual by 0.34 % (bar: 2 %), and shared-basis vs
  independent experts is a 0.01 % tie. The minimal configuration —
  frozen brain plus one small shared residual — matches everything the
  fancier arms buy at this budget, so the design's core claim stands on
  its cheapest version.

Caveats, carried in the results doc: reduced token budget (524K
tokens/domain, parity across arms); Q5 measured at toy scale because a
6.9B full-expert pool does not fit 16 GB; one domain-seed (web, r=64)
diverged and is reported as-is, not re-tuned. Every per-run JSON, the
scripts, figures, and logs are committed under `experiments/`.

## Cost math

Reference shape: d=4096, d_ff=11008, L=32 layers, E=128 experts, r=32.
All values are produced by `sketch/diff_expert.py`.

| Item | Full-expert MoE | HyperDiff P1 (rank-32) | HyperDiff P3/P4 |
|---|---|---|---|
| Expert pool | ~554B params (~1.1 TB bf16) | 1.07B params (~2.1 GB bf16) | 16.8M params (~33.6 MB bf16) |
| Weights streamed per token (top-1) | ~271 MB | 0 (args resident) | 0 (args resident) |
| Active params per token | 12B | 12B + ~8.4M | 12B + ~0.13M |
| Extra FLOPs per token per layer | — | 0.52 M (~0.19% of FFN) | ≤ 0.5 M (≤ ~0.18%) |

Total footprint: ~26 GB bf16 with P1 (~14 GB with an fp8 brain), and
~24 GB bf16 with P3/P4 programs. A 128-expert model that a full-expert
design cannot fit on one GPU lives on the same card as the 12B brain.

## Training options

1. **Frozen brain (reference recipe).** Start from a pretrained 12B.
   Train only routers and deltas. Deltas learn residual specialization on
   top of a strong generic base. Cheapest, and it makes the mechanism
   testable in isolation.
2. **Dense-to-delta conversion.** Initialize every delta to zero (the
   model is then exactly the dense brain), then co-train brain and deltas
   from there.
3. **Progressive growth.** Add experts and grow rank r as capacity
   demands it; a zero-initialized delta is a no-op, so growth is
   non-disruptive.

## Related work

The core move has prior art. HyperDiff's standing must be defined against
it; the full novelty sweep with arXiv ids and gap analysis is in
`IDEA.md`:

- **Routed low-rank experts on a frozen backbone** (the P1 pattern):
  LoRAMoE, LLaVA-MoLE, AdaMix, MoRE, RoME, RotMoLE. Well established as
  parameter-efficient fine-tuning; not a capacity-scaling design.
- **Shared base + per-expert delta** (the P2 structure), as
  post-training compression: D²-MoE, Sub-MoE, MoBE, SLBF, LorExperts,
  LightMoE, TileQ.
- **Spectral experts** (the P4 family), as single-family PEFT: FourierMoE,
  FRAME, CDNN.
- **Small expert state + generator** (the closest prior work): MoEGen
  (expert codes + hypernetwork), IntBMoE (codebook + hypernetwork),
  Infinite-Parameter LLMs, ButterflyViT (rotations of a shared
  prototype), HMOE, HyperMoE. All use a *learned* transform.

HyperDiff v1 is the opposite extreme of the generator line:
hand-designed programs, no learned generator. A learned generator over the
DSL is the natural v2.

Candidate differentiators (to be decided):

- **The program framing.** Experts as short algorithms from a fixed DSL,
  so capacity scales in KBs of arguments and the router allocates kinds
  of specialization (gain, rotation, rank, ...) rather than only
  quantities.
- **A functional delta.** The transform operates on the expert
  computation (gates, activations, both paths of the FFN), not just one
  low-rank term added to the output.
- **Block-spanning deltas.** Deltas cover the whole block (attention
  projections included), so a single "expert" re-tunes both sub-layers.
- **A frozen, reusable brain.** Expert capacity scales as a plugin on top
  of any pretrained dense model, the deployment story the related papers
  do not center.

## Open questions

- Expressivity ceiling: how much specialization do program deltas capture
  vs full experts at matched active compute? — Answered at toy scale
  (Results): within 0.72 PPL points of full experts at 1/50.8 storage;
  open at 12B.
- DSL design: which fixed program family (rank, gain, Fourier, small MLP,
  generated) hits the best compressibility-for-expressivity point, per
  layer? — Partially: rank dominates here (the gain-only P3 arm
  underfits by ~18 %), Fourier untested.
- Router health: with a strong shared base, do experts collapse (load
  balance) the way full-MoE experts do? — Partially: the A6 toy pool
  shows no collapse at convergence (routing entropy 2.07 vs max 2.08,
  per-expert load 0.10–0.19).
- Transfer: does the frozen-brain recipe hold at 12B scale, and at what
  data budget? — Directionally yes at 1.7B with 524K tokens/domain
  (Results); 12B open.
- Program gate: after arguments work, does a per-token Gumbel gate over
  the family beat a fixed per-layer family?
- Per-expert conditioning: a global learning rate is limited by the
  densest expert, while sparse experts converge slowly (verified in the
  sketch). A real trainer needs per-expert (Adam-style) scaling.
- Serving: batch tokens by routed program, then run the tiny op in one
  grouped kernel per expert.
- Validation ladder: prove the mechanism at toy scale (e.g. 120M brain,
  64 rank-16 deltas) before spending on 12B. — Done: 124M toy gate,
  then the 1.7B decision experiment (Results).

## Repository layout

```text
HyperDiff/
├── README.md              # this document
├── IDEA.md                # idea write-up: novelty sweep, decision experiment
├── experiments/           # decision experiment (branch experiment/shared-residuals)
│   ├── BRIEF.md           # pre-registered questions Q1-Q5, gates, criteria
│   ├── RESULTS.md         # results, decisions, deviations D1-D15, budget
│   ├── scripts/           # run_arm.py, common.py, analysis, plots
│   ├── results/           # per-run JSONs (raw data/ and delta dumps ignored)
│   ├── figures/           # rank curve, subspace figure
│   └── logs/              # per-run training logs
└── sketch/
    ├── diff_expert.py     # weight-delta reference: mechanism + cost accounting
    └── diff_program.py    # program-expert reference: 4-program DSL
```

Run the sketches:

```sh
python3 sketch/diff_expert.py
python3 sketch/diff_program.py
```
