# HyperDiff: a brain with program experts

A standalone write-up of the HyperDiff idea, intended for a third party
to pick up and build. The mechanism is sketched in runnable NumPy under
`sketch/`; the cost numbers cited here are produced by those sketches.
The novelty question was answered by a literature sweep on 2026-11-26;
the assessment is in section 7.

## 1. The idea in one paragraph

Keep a dense model (the "brain", e.g. 12B) resident in VRAM at all times.
Add capacity the way MoE does — by routing tokens to experts — but make
each expert a *program*: a fixed algorithm from a small hand-designed
family (the DSL) plus a short argument vector (KB to hundreds of KB).
The router picks which program runs; the arguments are the only
per-expert state, and they are what gets trained and stored. A 128×32
expert pool that a full-expert design stores as ~1.1 TB of weights
becomes 2.1 GB (rank programs) or 33.6 MB (gain and rotation programs),
and serving a token streams nothing.

## 2. The problem

Classical MoE scales total parameters by adding full experts. A 12B-class
model with 128 full SwiGLU FFN experts per layer (d=4096, d_ff=11008,
L=32) holds ~554B expert parameters (~1.1 TB in bf16). Inference streams
the routed expert's weights from HBM or SSD per token (~271 MB per top-1
135M-param expert). The model is bandwidth-bound, and the expert pool is
what pushes it past one GPU.

## 3. The design

- **Brain.** A dense 12B model, resident in VRAM (24 GB bf16, 12 GB fp8).
  It owns attention, embeddings, and a generic FFN path.
- **Program experts.** Expert e is a program, not a weight matrix:

  ```text
  y = brain(x) + program_e(x)          # e = router(x), top-k over E experts
  ```

  The residual form is the compressed version of "the program transforms
  the base weights." Computing with transformed weights,
  `x·(W1 + A_e)`, expands to `x·W1 + x·A_e` — the brain's matmul plus the
  program's small matmul, which is the equation above. Keeping the delta
  as a runtime program argument instead of materializing `W1 + A_e`
  (a full d×d matrix, ~33 MB per expert-layer) is what keeps each expert
  at KB-scale storage and streams zero bytes per token.

- **DSL constraints.** Every program in the family obeys three
  constraints:
  1. **Compressible.** Serializes in at most a few hundred KB.
  2. **Fast.** At most ~1% of the brain's per-token FLOPs.
  3. **Trainable.** End-to-end differentiable in the arguments; no
     discrete search at training time. The program family is fixed; the
     arguments are continuous.
- **No-op init.** Arguments at init give zero output, so an expert is a
  no-op until trained. Experts can be added or swapped without
  disturbing the brain, and zero-init makes the model exactly the dense
  brain at start.
- **Router.** Standard top-k gating. Routing selects a *program to run*,
  not a matrix to fetch.

Reference DSL (implemented in `sketch/diff_program.py`; d=4096, r=32):

| Program | Algorithm | Arguments | Bytes/expert-layer | FLOPs/token/layer |
|---|---|---|---|---|
| P1 LowRank | `silu(x·A_e)·B_e` | A_e (d·r), B_e (r·d) | 512 KB | 0.52 M |
| P2 SharedBasis | `silu(x·A_s)·B_e`, A_s shared | B_e (r·d) | 256 KB | 0.52 M |
| P3 DiagGain | `s_e ⊙ silu(x)` | s_e (d) | 8 KB | ~0.004 M |
| P4 Fourier | `Re(IFFT(φ_e ∘ FFT(x)))` | φ_e (d) | 8 KB | ~0.49 M |

**The point of the family.** Each program is a claim about what
specialization *is*: rank-r says "a low-rank correction"; a diagonal gain
says "per-channel rescaling"; a Fourier program says "a frequency-domain
rotation". The router allocates *kinds* of specialization, not only
quantities of it. That is the inductive bias the design offers.

## 4. Why a program, not a learned generator

The natural objection is that a hypernetwork can also produce small
per-expert state (section 7 lists several). The contrast is deliberate:

- A learned generator adds a network that must be trained, stored, and
  served, and its output space is unconstrained: it can emit any weights,
  including ones that exceed the compression budget at serving time.
- A hand-designed program is fixed, interpretable, and auditable. Its
  arguments have known meaning, and its serving cost is known exactly
  before training starts. Capacity scales as KBs of arguments, not as a
  bigger generator.
- The learned generator is the natural v2: a model over the DSL that
  emits arguments, trained jointly. v1 keeps the family fixed so the
  mechanism can be tested in isolation.

## 5. Cost math (verified in `sketch/diff_expert.py`)

| Item | Full-expert MoE | P1 (rank-32) | P3/P4 |
|---|---|---|---|
| Expert pool | ~554B params (~1.1 TB bf16) | 1.07B params (~2.1 GB bf16) | 16.8M params (~33.6 MB bf16) |
| Streamed per token (top-1) | ~271 MB | 0 (args resident) | 0 (args resident) |
| Active params per token | 12B | 12B + ~8.4M | 12B + ~0.13M |
| Extra FLOPs per token per layer | — | 0.52 M (~0.19% of FFN) | ≤ 0.5 M (≤ ~0.18%) |

Total footprint: ~26 GB bf16 with P1, ~24 GB with P3/P4. A 128×32 model
that a full-expert design cannot fit on one GPU lives on the same card as
the brain.

## 6. Verified properties (toy scale)

The sketches run in seconds, pure NumPy, no GPU:

```sh
python3 sketch/diff_expert.py     # mechanism + cost accounting
python3 sketch/diff_program.py     # 4-program DSL + invariants
```

Verified at the reference shape (64-dim toys, single layer):

- **No-op init.** With untrained arguments the block output equals the
  brain output exactly (max |diff| = 0) for all four programs.
- **Fit to representable targets.** A target built from the pool's own
  no-op state is recovered by plain SGD on the arguments to relative loss
  P1 2.4e-10, P2 4.7e-20, P3 4.9e-4, P4 7.9e-7. The programs are
  learnable end-to-end through the arguments.
- **Cost ladder.** The table in section 5, recomputed by the scripts.
- **Per-expert conditioning.** Per-expert condition numbers vary 50×
  (λ_max 0.34–16.5), so a global learning rate is capped by the densest
  expert while sparse experts converge slowly. A real trainer needs
  per-expert (Adam-style) scaling.
- **Joint A/B training of P1 is unstable** at practical learning rates;
  freezing A and training B works. Joint training is a v2 research item.

None of this claims the mechanism wins at model scale. It establishes
that the mechanism is well-posed, trainable, and cheap.

## 7. Prior work and the novelty assessment

Method: arXiv API and OpenReview searches over "mixture of experts"
crossed with low-rank, hypernetwork, compression, sub-expert, Fourier,
diagonal, program, and delta, plus the named systems below. Sweep date
2026-11-26.

**Well established (not claimed as novel here):**

- Routed low-rank experts on a frozen backbone (the P1 pattern):
  [LoRAMoE](https://arxiv.org/abs/2312.09979),
  [LLaVA-MoLE](https://arxiv.org/abs/2401.16160),
  [AdaMix](https://arxiv.org/abs/2205.12410),
  [MoELoRA](https://arxiv.org/abs/2502.15828),
  [MoRE](https://arxiv.org/abs/2505.22694),
  [RoME](https://arxiv.org/abs/2607.06109),
  [RotMoLE](https://arxiv.org/abs/2605.25565),
  [InstructMoLE](https://arxiv.org/abs/2512.21788).
- Shared base + per-expert delta, as post-training compression:
  [D²-MoE](https://arxiv.org/abs/2502.17298),
  [Sub-MoE](https://arxiv.org/abs/2506.23266),
  [MoBE](https://arxiv.org/abs/2508.05257),
  [SLBF](https://arxiv.org/abs/2610.09342),
  [LorExperts/BTExperts](https://arxiv.org/abs/2608.07814),
  [LightMoE](https://arxiv.org/abs/2603.12645),
  [TileQ](https://arxiv.org/abs/2605.09281),
  [REAP](https://arxiv.org/abs/2510.13999), low-rank offloading
  compensators ([2512.17073](https://arxiv.org/abs/2512.17073)).
- Spectral experts, as single-family PEFT:
  [FourierMoE](https://arxiv.org/abs/2604.01762),
  [FRAME](https://arxiv.org/abs/2607.00162),
  [CDNN](https://arxiv.org/abs/2605.08171).

**Closest prior work (the direct competition):**

- [MoEGen](https://arxiv.org/abs/2608.03275): each expert is a small
  learnable vector (an "expert code"); a hypernetwork generates the
  low-rank update. Small per-expert state plus fixed compute — but the
  transform is *learned*.
- [IntBMoE](https://arxiv.org/abs/2609.21346): a learned codebook of
  expert bases, composed per token by a hypernetwork. Deployed in
  production (AMap). Same shape, learned generator.
- [Infinite-Parameter LLMs](https://arxiv.org/abs/2609.18842): a compact
  hypernetwork turns data into low-rank modulations of a shared base.
  Same shape, learned generator, online setting.
- [ButterflyViT](https://arxiv.org/abs/2603.06746): experts are learned
  rotations of a shared ternary prototype; sub-linear in expert count;
  354× memory reduction. The closest analog to "expert = small transform
  argument on a shared substrate" — in vision, single family, learned
  rotation.
- [HMOE](https://arxiv.org/abs/2211.08253),
  [HyperMoE](https://arxiv.org/abs/2402.12656): the
  hypernetwork-generates-expert-weights line.

**The gap no hit fills.** In none of the papers above is the expert a
*hand-designed program from a fixed DSL* with a short argument vector,
where the router allocates *kinds* of specialization and the transform is
not learned. FRAME is closest in spirit — it makes the transform's domain
a learned per-expert scalar (fractional-Fourier order) — but it is one
continuous transform family with learned coefficients, not a routed
family of distinct programs. Searches for "program experts" and
"diagonal experts" returned zero results.

**Verdict.** P1 alone: not novel. P2 as compression: not novel. P4 as a
spectral adapter: not novel. P3: no direct prior found. The combination —
fixed program family, arguments as expert state, router over program
kinds, frozen-brain deployment as the first-class goal — appears novel as
of this sweep. Two caveats: the sweep is search-term-limited (a
different name for the same idea would evade it), and two earlier
internal candidates ("MoLE", ICLR 2025, 262B/34B; "AdaMIX", ICLR 2025,
sub-expert MoE) could not be located on arXiv or OpenReview and are
treated as unverified here.

## 8. The decision experiment

The open question is expressivity: do KB-scale program deltas capture
enough specialization to beat full experts at matched active compute?
Cheapest decisive test:

- Brain: a 1–3B pretrained dense model (frozen).
- Arm A: full FFN experts (128 per layer, standard MoE recipe).
- Arm B: P1 rank-32 program deltas.
- Arm C: P3/P4 program pool.
- Same token budget, same router training. Measure quality at
  convergence, not at a fixed step.

If the 64× smaller pool lands within ~1 point of Arm A, this is a
publishable compression-for-quality result at a scale anyone can
reproduce. If it does not, the DSL ceiling question is answered cheaply
and the project pivots to the learned-generator v2 (a hypernetwork over
the DSL), which MoEGen and IntBMoE make plausible but have not combined
with a hand-designed family.

## 9. Validation ladder

1. Toy (done): mechanism, invariants, cost table — `sketch/`.
2. 120M brain, 64 experts, rank 16, frozen brain: does the delta pool
   learn specialization at all? (load balance, expert distinctness,
   perplexity vs. the no-delta baseline)
3. 1–3B: the section 8 experiment.
4. 12B frozen brain, P1 pool, downstream task: the deployment story.
5. v2: learned program gate (Gumbel over the family), then learned
   generator over the DSL.

## 10. Known risks

- **Expressivity ceiling is the value bet.** P3/P4 are demonstrated
  trainable, not demonstrated useful. Fourier experts are a
  demonstration of the ladder, not a conviction.
- **Scale gap.** Everything verified so far is 64-dim toys; nothing here
  speaks to 12B behavior, data budgets, or router health with a strong
  shared base.
- **Frozen-brain recipe has no prior at scale.** The low-rank-MoE-on-
  frozen-backbone papers are all PEFT (few experts, downstream tasks),
  not 128-expert capacity scaling on a dense base.
- **Training.** Per-expert conditioning (section 6) means the trainer
  needs per-expert scaling before comparisons are fair.
- **Serving.** Batch tokens by routed program and run the tiny op in one
  grouped kernel per expert; that kernel does not exist yet.

## 11. Recommended first steps for a builder

1. Port `sketch/diff_program.py` to PyTorch (the interface is already
   program-shaped: `zeros`, `apply`, `token_grad`).
2. Run ladder step 2 (120M brain) and report load balance, expert
   distinctness, and perplexity. This confirms or refutes the idea at a
   modest compute budget.
3. If step 2 passes, run the section 8 experiment. Do not start the 12B
   brain before it.

## 12. Repository layout

```text
HyperDiff/
├── README.md              # idea doc (short form)
├── IDEA.md                # this write-up: design, verified numbers,
│                          #   novelty sweep, decision experiment
└── sketch/
    ├── diff_expert.py     # weight-delta reference: mechanism + costs
    └── diff_program.py    # program-expert reference: 4-program DSL
```
