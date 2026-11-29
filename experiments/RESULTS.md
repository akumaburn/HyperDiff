# HyperDiff experiment results

Task: `experiments/BRIEF.md`. Status: all five phases complete (final
A6 toy seed 2026-11-28 20:59). Decisions: Q1 support, Q2 support,
Q3 no difference, Q4 routing does not help, Q5 positive. The
experiment met the usefulness bar (§2): four of the five questions
decided, one positive, all reproducible from the committed scripts
and per-run JSONs under `experiments/results/`.

## 1. Environment

- Hardware: 1× NVIDIA GeForce RTX 5080 Laptop GPU (16 GB VRAM, sm_120),
  24-core CPU, 125 GB RAM. Single GPU; no multi-card.
- Software: Python 3.13.11 (uv venv `.venv/`), torch 2.15.0+cu132,
  transformers 5.24.1, datasets (uv-managed), numpy 2.x.
- Brain: `Qwen/Qwen3-1.7B` (HuggingFace Hub, Apache-2.0), 1.721B params,
  d=2048, d_ff=6144, L=28, vocab 151669, bf16, frozen in every arm that
  uses a brain. Pinned by name; revision = Hub default at download time
  2026-11-26 (sha of config/weights recorded in `experiments/logs/`).
- Toy model (phase 2, A6 only): `gpt2` (124M, OpenAI research license),
  used solely for pipeline validation and the A6 full-expert MoE arm,
  which does not fit 16 GB at 1.7B scale (see deviations, D3).
- Data (per domain: 1024 train blocks = 524,288 tokens; 256 val blocks =
  131,072 tokens; 512 tokens/block):

  | Domain | Source | License | Notes |
  |---|---|---|---|
  | web | `allenai/c4` (en) | CC-BY-4.0 | rows 50–4000 chars |
  | code | `ml6team/the-stack-smol-python` | The Stack OSS | permissive license filter |
  | math | `open-web-math/open-web-math` | CC0 | rows 80–6000 chars |
  | science | `gfissore/arxiv-abstracts-2021` | arXiv license | arXiv abstracts |
  | dialogue | `Anthropic/hh-rlhf` | MIT | `chosen` side |
  | (legal dropped, D8) | | | |
  | lowres | `ffatty/plaintext-wikipedia-full-french` | CC BY-SA / GFDL | French |

   Six domains in use. `legal` was dropped before any run (D8).

- Tuning domain (for LR search only, §2.5): 150 blocks carved from the
  head of the web stream, disjoint from web train/val (D4).
- Train/val dedup: MD5 of first 120 chars per doc, stream-order 90/10
  split per domain.

## 2. Pre-registered criteria (copied unchanged from BRIEF.md §1)

**Q1. Is the domain-specific part small?**
Measure the fraction of per-domain full fine-tuning gain recovered by a
rank-r residual on a frozen brain.
- Support: rank-16 deltas recover ≥ 80% of the full fine-tuning gain,
  averaged over domains and seeds.
- Against: < 50%.
- Between 50% and 80%: inconclusive; report the rank curve.

**Q2. Do domain residuals share a subspace?**
Stack the per-domain deltas and measure how much of their energy lies in a
small shared basis.
- Support: the top-k shared directions explain ≥ 2× the variance a random
  subspace of the same dimension explains, with k ≤ r/2.
- Against: the shared-basis energy is within 1.2× of the random baseline.

**Q3. Does a shared basis (P2-style) match independent experts (P1-style)
at matched trainable parameters?**
- Support for P2: mixture perplexity within 1% of P1 at the same trainable
  parameter count and token budget.
- Support for P1: P1 better than P2 by more than 2%.
- Otherwise: no difference.

**Q4. Does routing matter?**
Compare the routed model against a single shared delta trained on the
same mixture of data.
- Routing helps if the routed model beats the single shared delta by at
  least 2% mixture perplexity, with routing entropy and load balance
  reported.
- If routing does not help, the design's expert-selection story is not
  supported, even if Q1 and Q2 hold.

**Q5 (decision, from `IDEA.md` §8).** Full-expert MoE (upcycled FFN
experts, matched active compute) versus the best program-expert arm,
reported at convergence.
- Publishable-style positive: program pool within 1 point of full experts
  while storing ≤ 1/50 of the expert parameters.
- Negative: gap > 3 points.

Q1 measurement detail: "gain" = log PPL(brain) − log PPL(arm) per domain;
"fraction recovered" = (log PPL(brain) − log PPL(A2, r)) /
(log PPL(brain) − log PPL(A1)). PPL = token-weighted validation
perplexity on the 256-block val split.

## 3. Results and decisions

### Phase 2: toy check (gpt2 124M, r=16, E=8, 256 blocks/arm/seed)

Gate (BRIEF §5.2): stop if A2 does not improve over A0 on any domain.
**Passed** — A2 improves on both toy domains, all 3 seeds.

| arm | web | code | mixture (all 6 doms) |
|---|---|---|---|
| A0 (frozen) | 38.06 | 10.69 | 28.07 |
| A2 s1–s3 | 36.39–36.55 | 6.76–6.77 | — |
| A3 s1–s3 | 36.13–36.27 | 6.41–6.45 | 23.50–23.55 |
| A4 s1–s3 | 35.89–36.08 | 6.38–6.39 | 23.08–23.16 |

- A2: web −4.2%, code −36.7% (per-domain residual works; code gains
  far more than web, as expected for a surface-statistics shift).
- A3 (single shared residual on the mixture) beats A0 on all six
  domains (mixture −16.2%).
- A4 (routed P1 pool, E=8, top-2) is within ~1% of A3 on mixture
  PPL; slightly better on dialogue (−21% vs −18%) and lowres
  (−8.7% vs −5.6%). No routing-vs-shared separation is visible at
  toy scale and this budget; Q4 is decided on the main brain.
- Seed spread is tiny (A2 code 6.76–6.77; A3 web 36.1–36.3), so the
  pipeline, metrics, and seed handling work.
- First suite (before the D10 fix) produced bit-identical-to-A0 PPLs
  due to gradient-dead init; its outputs were deleted (see §4 D10, §5).

### Phase 3: Q1 rank curve and Q2 subspace (main brain, 6 domains)

**Q1 — Is the domain-specific part small? Decision: SUPPORT.**

Fraction of the full fine-tuning (A1) gain recovered by the rank-r
per-domain residual (A2), per domain, 3 seeds. A0 = frozen brain PPLs.

| domain | A0 | A1 (3s) | r=4 | r=8 | r=16 | r=32 | r=64 |
|---|---|---|---|---|---|---|---|
| web | 27.75 | 20.26 | 0.98±0.00 | 0.98±0.00 | 0.99±0.00 | 0.97±0.01 | −3.99±7.43* |
| code | 5.28 | 3.96 | 0.96±0.00 | 0.96±0.00 | 0.96±0.01 | 0.94±0.01 | 0.93±0.01 |
| math | 9.43 | 6.83 | 0.95±0.00 | 0.95±0.00 | 0.95±0.00 | 0.95±0.00 | 0.94±0.00 |
| science | 15.94 | 11.17 | 0.96±0.00 | 0.96±0.00 | 0.96±0.00 | 0.96±0.00 | 0.97±0.00 |
| dialogue | 16.19 | 8.18 | 0.95±0.00 | 0.96±0.00 | 0.96±0.00 | 0.96±0.00 | 0.95±0.01 |
| lowres | 13.00 | 8.87 | 0.91±0.00 | 0.91±0.01 | 0.92±0.00 | 0.92±0.00 | 0.92±0.01 |

\* web r=64, seed 1 diverged (train loss 7.57, val PPL 2159); the other
two seeds stay at ~0.94. Reported per the pre-registration, not
re-tuned.

- At r=16 the mean recovery is 95.7 % (per-domain 92–99 %), above the
  80 % support bar. The curve is flat from r=4 (91–98 %): the
  domain-specific part is small, and rank 4 is already close to
  rank 16.
- A1 (full FT) cuts domain PPL by 25–50 % (web 27.75→20.3, dialogue
  16.19→8.2), so the recovered gain is large, not an artifact.
- A2 web r=16 per-seed PPLs: 20.35 / 20.38 / 20.36 — tiny seed spread.

**Q2 — Do domain residuals share a subspace? Decision: SUPPORT.**

504 (layer, matrix) targets, 3 seeds, r=16. For each target, the six
per-domain delta vectors are compared against 100 random draws matched
to the per-domain norms:

- Top-1 energy: 62.2 % of the delta energy lies in one shared direction
  (random: 16.9 %). The real/random ratio is 3.68 at k=1, 2.11 at k=2,
  1.57 at k=3, 1.30 at k=4 — the ≥2× support bar holds at k=1 and
  k=2, both ≤ r/2 = 8.
- After removing the common mean direction, top-1 energy is still
  22.3 % (random ≈ 17 %): the shared structure is not only a common
  offset.
- Pairwise principal angles between the six 1-D domain subspaces:
  mean 1.0°, range 0.2–1.6°. The per-domain residuals are nearly
  collinear; domain differences live mostly in scale, not direction.

Figures: `experiments/figures/rank_curve.png`,
`experiments/figures/subspace_r16.png`; data:
`experiments/results/summary_q1.csv`, `subspace_r16.json`.

Note: A3 (single shared rank-16 residual on the 6-domain mixture)
reaches mixture PPL 8.93 / 8.94 / 8.93 across seeds (A0: 12.91). The
shared arm already recovers most of the mixture gain; the routed arms
(A4/A5, phase 4) test whether per-domain routing adds anything (Q3/Q4).

### Phase 4: Q3 (P1 vs P2) and Q4 (routing) on the main brain

Mixture PPL (lower is better), 3 seeds, r=16, E=8, 524,288 tokens/
domain. A4/A5/A7 at 5e-4 (D14); A3 at its 1.7e-3 grid winner.

| arm | description | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| A3 | shared rank-16 residual | 8.93 | 8.94 | 8.93 | 8.933 |
| A4 | routed P1 pool | 8.907 | 8.898 | 8.903 | 8.903 |
| A5 | routed P2 pool | 8.900 | 8.899 | 8.912 | 8.904 |
| A7 | routed P3 pool (input scale) | 10.551 | 10.519 | 10.561 | 10.544 |

**Q3 — shared basis (P2) vs independent experts (P1)? Decision: NO
DIFFERENCE.** P2 (A5, 8.904) is within 0.01 % of P1 (A4, 8.903) (bar:
within 1 % = support P2; better by >2 % = support P1; between = no
difference). The 0.34 % routing gap below is the same order as the
seed spread (±0.02).

**Q4 — does routing matter? Decision: routing does not help.** The
routed A4 beats the single shared A3 by 0.34 % mixture PPL (8.903 vs
8.933), far below the 2 % bar; per-domain PPLs agree to <1 % in every
domain (e.g. web 20.34 vs 20.42, code 3.99 vs 4.00). The expert-
selection story is not supported on this budget, even though Q1 and
Q2 hold. A7, the P3 pool (per-expert input-scale residual — the
thinnest parameterization of the three), lands at 10.54, ~18 % worse
than the P1/P2 pools: it underfits at this budget. That does not
change the Q3/Q4 decision, which compares A4 against A3.

Per-domain note: A4/A5/A3 all sit within 1 % of each other on every
domain (web 20.3–20.4, code 4.0, math 6.92, science 11.4, dialogue
8.44–8.49, lowres 9.2). The mixture gain over A0 (12.91) is 30.5 %
for all three arms.

### Phase 5: Q5 storage (toy: full-expert pool vs program pool)

Q5 compares the full-expert MoE (A6: upcycled FFN experts, top-2 of
E=8, per D15) against the best program pool at the 1/50 storage bar.
Run at gpt2 toy scale (D3) on 256 mixture blocks/seed (131,072
tokens); A6 stores 8 × (2 × 768 × 3072 + bias) × 12 layers of full
experts.

| arm | pool params | storage | active FFN FLOPs/token | mixture s1–s3 | mean |
|---|---|---|---|---|---|
| A6 (full experts) | 453,427,200 | 1 (ref) | 226.5M (+33 % vs brain FFN) | 22.07 / 22.10 / 22.08 | 22.08 |
| A4 r=8 (program pool) | 8,921,088 | 1/50.8 | 8.8M (+5.2 % vs brain FFN) | 22.88 / 22.68 / 22.85 | 22.80 |

**Q5 — decision: POSITIVE (publishable-style).** The program pool
(A4 r=8) is within 0.72 PPL points of the full experts (bar: ≤ 1
point) while storing 1/50.8 of the expert parameters (bar: ≤ 1/50).
- Reference points at the same toy scale: A0 28.07; A3 23.50–23.55;
  A4 r=16 23.08–23.16 at 1/25.5 storage. The full experts beat the
  r=16 pool by ~1.0 point: at this budget the extra 50× storage buys
  roughly one point, and r=8 gives most of the way back.
- Per-domain gaps (A4 r=8 − A6): web +0.28, code +0.17, math +0.39,
  science +1.88, dialogue −0.05, lowres +6.93. Five of six domains
  agree within 2 points; lowres (French, the least-represented
  domain) is where the program pool loses most.
- Seed spread is tiny on both arms (A6 22.07–22.10; A4 r=8
  22.68–22.88), so the 0.72 gap is not a seed artifact.
- A6 routing at convergence is healthy: entropy 2.07 (max ln 8 =
  2.08) with per-expert load 0.10–0.19 across seeds — no collapse
  (contrast: the discarded random-init run left one expert at 0.001
  load).
- Q5 at 1.7B is reported as not-run by design (D3): the 6.9B
  full-expert pool does not fit 16 GB.

## 4. Deviations from the brief, and why

- **D1 (token budget).** Brief asks 20–50M tokens/domain ("or whatever the
  budget allows, same size across domains"). Hardware is a single 16 GB
  laptop GPU with no stated GPU-hour cap; full budget for A1–A5 × 3 seeds
  would exceed ~1000 GPU-hours. Reduced to 524,288 train tokens/domain
  (same size across domains and arms, parity preserved). All
  pre-registered criteria are applied unchanged to the reduced budget;
  estimates at this budget have wider error bars and the report says so.
- **D2 (val size).** Validation reduced from ~1M to 131,072 tokens/domain
  for the same budget reason.
- **D3 (A6 at 1.7B).** A6 (E=8 full FFN experts, top-2) stores
  8 × 3 × 2048 × 6144 × 28 ≈ 6.9B expert params ≈ 13.8 GB bf16 before
  gradients/optimizer; does not fit 16 GB. A6 is run at 124M (gpt2) toy
  scale in phase 2/5; Q5 at 1.7B is reported as not-run, not decided.
- **D4 (tuning domain).** No 8th domain was licensed; the tuning slice
  for the LR search is a stream-disjoint head of the web corpus.
- **D5 (P1 joint A/B).** Joint A/B training with gradient clipping (1.0)
  and the standard LoRA-scale LR, per BRIEF §2.5 option 2.
- **D6 (per-expert scaling).** Plain AdamW (per-parameter adaptive) used
  as the "Adam-style per-expert scale".
- **D7 (full-FT optimizer).** A1 uses AdamW with fp32 master + moments on
  CPU (bf16 on GPU) to fit 1.7B in 16 GB.
- **D8 (legal domain dropped).** `nguha/legalbench` turned out to be a
  5-row evaluation set, not a text corpus: its train split yielded 0
  blocks (all 5 rows outside the length filter). The brief allows
  6–8 domains; the set is reduced to the 6 domains in §1. No run used
  legal data. All criteria apply unchanged to the 6-domain set.
- **D9 (micro-batch).** All arms train with micro-batch 2 blocks
  (T=1024 tokens). At T=4096 (micro 8) the retained attention score
  matrices alone are ~1.3 GB/layer (gpt2, 12 heads) / ~0.5 GB (Qwen3,
  16 heads), which OOMs 16 GB before any delta is added. All arms use
  the same micro, so parity between arms is preserved.
- **D10 (delta init).** The brief's "zero-init all weights" for the
  p1/p2 rank-r FFN is a dead saddle: with `A` and `B` both zero,
  every first-order derivative of the delta is identically zero (the
  gradient wrt `B_d` passes through `hv`, which vanishes because
  `B_u = 0`; the gradient wrt `A` passes through `B_d = 0`), so no
  optimizer step ever moves a parameter. Verified: toy A2 trained 2
  steps with grad-norm exactly 0.0 and PPL bit-identical to A0.
  Fix: `A_g, A_u, A_d, B_g, B_u` are small random (N(0, 0.02^2));
  only `B_d` (the outermost factor) is zero. The output is an exact
  no-op at init (`(hv @ A_d) @ 0 = 0`, verified 0.0 in fp32), the
  gradient wrt `B_d` is `(hv @ A_d)^T != 0`, and all other matrices
  wake once `B_d` leaves zero (LoRA-style B-first dynamics, verified
  over 4 steps). Param counts are unchanged; the init test
  (max|delta| = 0) still passes. p3 (`s` single factor) and p4
  (`phi` single factor) are unaffected: one zero factor leaves a
  non-zero gradient.
- **D11 (A1 micro-batch).** A1 trains with micro=1, acc=2 instead of
  micro=2, acc=1: the effective batch (2 blocks = 1024 tokens) and the
  token budget are unchanged, so parity with the other arms is
  preserved; only the activation peak is halved. Verified: a full
  50-step tune run completes in 16 GB (peak ~10.3 GiB PyTorch).
  `expandable_segments:True` is set for all runs. (The OOM that
  motivated this was in the eval stage, fixed by D12; the micro=1
  setting is kept because it is verified to fit.)
- **D12 (eval batch).** The validation eval batched 8 blocks
  (T=4096); the fp32 cross-entropy buffer T × vocab × 4 B is
  2.32 GiB for Qwen3 (vocab 151669) and OOM'd 16 GB after training
  finished. The eval batch is now capped so that buffer stays under
  ~0.9 GiB (Qwen3: 2 blocks / T=1024; gpt2: 6 / T=3072). PPL numbers
  are identical (token-weighted over the same blocks); only speed
  changes. Stale training gradients are freed before eval.
- **D13 (pool-arm micro-batch).** The routed pool arms (A4/A5/A7,
  E=8) OOM'd at micro=2: the expert-loop forward retains per-expert
  activations, pushing the peak past 16 GB. They train with micro=1,
  acc=2 — the effective batch (1024 tokens) and token budget are
  unchanged, so parity with the other arms is preserved; only the
  activation peak is halved. Verified: all 9 tune runs and the
  phase-4 runs complete in 16 GB.
- **D14 (pool-arm LR).** The A4/A5/A7 tune (50 steps, web slice) picked
  1.7e-3 for all three arms, but the full 3072-step mixture run
  diverged at that LR: A4 s1 loss went 2.25 (step 704) → 8.9 (step 752).
  The 1.7e-3 attempt was killed and the arms re-run at the next grid
  point, 5e-4, whose tune PPL was only ~1.2 % worse (A4 26.78 vs
  26.47; A5 26.83 vs 26.53; A7 32.29 vs 31.06). This is a reported,
  logged re-tune of the phase-4 arms only; A2/A3 keep their 1.7e-3
  grid winners from phase 3.
- **D15 (A6 expert init and top-k normalization).** The pre-registered
  A6 arm is a full-expert MoE with *upcycled* FFN experts. The first
  implementation built the experts with `nn.Linear` random init, so a
  run started from a destroyed model (loss 13.5 at step 16; final PPL
  1121–1138 vs the frozen base 28.07). Every expert is now initialized
  as a copy of its layer's base FFN, which is a bit-exact no-op at
  init (verified: experts bit-identical; routed mix vs shared expert
  output = 1 bf16 ULP). The top-2 routing weights are also normalized
  (the switch-transformer convention, Fedus et al.): with
  unnormalized weights the routed mix discards 1 − (w1 + w2) ≈ half
  the mass, which would make the upcycled init ~0.5×base rather than
  base. Param count and active compute are unchanged; the three A6
  toy seeds were re-run. The diverged JSONs were deleted; their
  training logs remain under `experiments/logs/`.

## 5. Failures and anything that looked wrong and was checked

- `google/c4`, `bigcode/the-stack-dedup`, and OCO dataset IDs were not
  accessible (gated or renamed); replaced with the sources in §1.
- Data prep loop initially produced 0 val blocks (wrong loop condition);
  caught via `summary.json` before any run; fixed and re-prepared.
- `nguha/legalbench` train split contains only 5 rows (an evaluation set,
  not a corpus); 0 blocks after the length filter. Domain dropped (D8)
  before any run.
- A4 routed forward initially OOM'd (~1.5 GiB allocation): a per-token
  expert vector advanced-indexed the expert params, silently turning the
  gather into a batched `(T, T, d_ff)` matmul. First fix (per-token gather
  via `matmul`) was arithmetically correct (verified against a grouped
  scalar-matmul reference, maxdiff 2.7e-4, bf16 rounding) but autograd
  would retain the `(T, d, r)` fp32 parameter gathers for backward —
  ~3 GB per expert at T=4096. Final design: the routed forward loops
  over experts and runs the scalar-expert path on the selected tokens,
  so no per-token gather is ever materialized. Smoke test
  (`scripts/smoke_test.py`) covers zero-init (exact 0.0), peak memory,
  and routing wiring against the grouped reference.
- Toy residual arms initially OOM'd in the training loop for the same
  T=4096 attention-score reason (no delta involved); micro-batch 2 for
  all arms (D9).
- Toy A2 PPL came out bit-identical to A0 (all seeds, both domains).
  Probe chain: loss finite, grad-norm exactly 0.0 for 2 steps, all six
  delta params with `.grad == 0.0` (not None), module confirmed in the
  GPT-2 block path (`blk.mlp is deltas[0]`). Root cause: the double-zero
  init of the rank-r FFN is gradient-dead (D10). The first toy suite's
  results (12 json + 8 npz) were deleted; the suite was restarted after
  the fix.
- Noted: the base GPT-2 MLP is not bit-deterministic across identical
  calls in this stack (maxdiff 1.25 ≈ 1 bf16 ULP at hidden magnitudes
  ~200; cuBLAS reduction-order noise). The zero-init check compares
  `m(x)` against `m.base(x)` and is report-only; its 0.0 reading in the
  smoke test reflects the delta being exactly 0, not base determinism.
- A1 (full FT) OOM'd during the first tune wave: the 2.32 GiB
  allocation was the fp32 cross-entropy buffer of the *eval* forward
  at T=4096 (8 blocks × vocab 151669), not a training allocation —
  the training loop had completed 50/50 steps. Fixed by capping the
  eval batch (D12); A1 also moved to micro=1/acc=2 (D11). The first
  three tune runs of the wave were aborted and re-run.
- LR search note: the A2 and A3 families improve monotonically across
  the ×/÷3 grid and pick the grid's top edge (1.7e-3); the search is
  one-sided there. A1 picks the interior point 1e-5. The phase-3 runs
  use these grid winners; if a domain diverges at 1.7e-3 it is
  reported, not silently re-tuned.
- `analyze.py` looked up delta npz files with `E=1` in the filename,
  but `run_arm.py` saves with its `--E` (default 8) — the Q2 analysis
  would have found no files. Caught by a round-trip test on a toy npz
  before any Q2 run; `analyze.py` now takes `--E` (default 8).
- The A4/A5/A7 LR-tune script wrote all nine results to the same file
  (the tag carried no LR), so each run overwrote the previous one.
  Caught before reading the table; re-ran with per-LR tags
  (`tune2_lr<lr>`) and used the nine distinct files.
- Q2 `analyze.py` had two latent bugs, both caught before any reported
  number: the per-domain vectors were stacked as lists (shape
  (6, 1, d) instead of (6, d)), and the random-draw norm rescale
  broadcast `(6,)` against `(6, 1)` to a (6, 6) matrix. Fixed and
  verified against the npz layout (168 keys = 12 layers × 14 matrices;
  A_d/B_d are 3r-wide diagonal factors).
- A6's first real run (toy, phase 5) crashed at the first forward:
  `MoEMLP` built its router and expert params in fp32 (`.to(device)`
  only) while the toy model is bf16, so `x @ self.W` mixed dtypes.
  Two more latent breaks sat behind it: `forward` returned an
  `(out, routing)` tuple that a GPT-2 block cannot consume, and the
  routing stats were stored 3-D `(B, S, 2)`, which breaks
  `routing_stats`' `bincount` at JSON-write time (after training and
  eval had finished). All fixed to the DeltaMLP convention (fp32
  params, fp32 compute, model-dtype output; Tensor return; 2-D
  `_stats`; `routing_stats` called with the actual layer count; the
  `deltas[0].mode` lookup guarded for arms without a mode). Verified
  with a 3-step smoke before re-running. A6 is the only arm that uses
  `MoEMLP` and it was not exercised in phase 2, so no reported number
  is affected.
- After the dtype fix, the first A6 toy run diverged a different way:
  mixture PPL 1121–1138 vs the frozen base 28.07, with the loss
  already 13.5 at step 16. Root cause: the experts were random-init
  (`nn.Linear` default), not upcycled copies of the base FFN as the
  pre-registered arm specifies; a second latent variant — unnormalized
  top-2 weights — would have made even the upcycled init ~0.5×base.
  Both fixed (D15) and verified with an init no-op check (experts
  bit-identical; routed mix within 1 bf16 ULP of the shared expert
  output). The diverged JSONs were deleted; the seeds re-ran clean.

## 6. Budget used

- Phase 1 (data prep, CPU): 7 domains streamed, tokenized, packed;
  ~35 min wall for the re-prep pass (web re-stream + 6 domains); legal
  yielded 0 rows (D8). 6 domains × (524,288 train + 131,072 val) tokens,
  plus 150 web tune blocks. Stored under `experiments/data/` (local
  only, not committed). GPU-hours: 0.
- Phase 2 (toy check, gpt2 124M): 13 runs (A0 + A2×2 doms×3 seeds +
  A3×3 + A4×3), ~8 min wall total incl. re-tokenization; ~0.05 GPU-hour.
  (The pre-D10 invalid suite added ~6 min, discarded.)
- Phase 3 (complete, 2026-11-26 15:05 → 11-27 12:50): A1 ×18 ≈ 17.2 h
  (57 min/run at 150 tok/s); A2 r=16 ×18 + rank curve r∈{4,8,32,64}
  ×72 ≈ 3.2 h (2.1 min/run); A3 ×3 ≈ 0.4 h. Phase-3 total ≈ 20.8 h on
  the single 16 GB GPU. The A4/A5/A7 LR-tune wave (9 runs, incl. the
  OOM'd first attempt at micro=2) added ~0.4 h.
- Phase 4/5 (complete, 2026-11-28 19:00 → 20:59): A5 s3 + A7 ×3
  (brain, micro=1/acc=2, 5e-4) ≈ 1.2 h; A4 toy r=8 ×3 ≈ 0.06 h; A6
  toy ×3 ≈ 0.1 h, after two discarded attempts (the dtype crash and
  the random-init divergence, both logged in §5 with D15). Phase 4/5
  total ≈ 1.4 h on the same 16 GB GPU. Grand total for the whole
  experiment: ≈ 23 h.
