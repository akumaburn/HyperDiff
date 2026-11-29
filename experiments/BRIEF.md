# HyperDiff experiment brief: shared logic plus small domain residuals

Task brief for an agent. Read this whole file before starting. Everything
needed to run the work is here or in the repo (`README.md`, `IDEA.md`,
`sketch/`). If something is ambiguous, pick the conservative option,
write the choice down in `experiments/RESULTS.md`, and continue.

## 0. Context

HyperDiff keeps a dense "brain" model frozen and adds capacity through
routed "program experts": small residual deltas drawn from a fixed family
(see `IDEA.md` §3). The design rests on one assumption:

> Most of what a network learns is shared, generic structure. The
> domain-specific part is small, and it can be expressed as a low-rank or
> otherwise compact residual on a frozen base.

This experiment tests that assumption directly and then tests the two
design choices it bears on: whether experts should be independent
(P1, per-expert low-rank) or share a basis (P2), and whether routing
helps at all compared with one shared delta.

Nothing here tests 12B-scale behaviour. The target is a 1–3B base.

## 1. Questions and pre-registered criteria

Write these criteria into `RESULTS.md` before running any arm that could
decide them. Do not change them afterwards. If you need to deviate, log
the deviation and why.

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

## 2. Setup

### 2.1 Brain
- A pretrained dense decoder-only model of 1–3B parameters, open weights,
  permissively licensed. Pin the exact model name and revision in the
  results. Freeze all of its weights in every arm that uses a brain.
- Check the base first: run the no-delta brain on each domain's validation
  set and record the loss. If the brain is already near full fine-tuning
  quality on a domain, that domain tells us little. Report it, but do not
  let it drive the conclusions.

### 2.2 Domains
Use 6–8 domains with clearly different surface statistics and held-out
validation sets. Suggested mix (choose what you can license and download):
- general web text
- source code (one or two languages)
- mathematics / formal reasoning text
- scientific abstracts
- legal or financial text
- dialogue / chat-formatted text
- a low-resource language if one is available

Each domain: a training split of 20–50M tokens (or whatever the budget
allows, same size across domains), and a held-out validation split of
about 1M tokens. Record the exact sources and filters. Deduplicate
between train and validation. Do not use any domain's validation data for
selection.

### 2.3 Residual programs
Use the same program family as the repo, applied to the brain's linear
layers in the FFN (up, gate, down projections) first. Attention projections
are a second stage, only if the first stage finishes in budget.

- **P1 LowRank:** `ΔW_e = A_e B_e`, rank r, both trained.
- **P2 SharedBasis:** `ΔW_e = A_s B_e`, with `A_s` a fixed or shared
  basis (learned once on the mixture, then frozen), `B_e` per expert.
- **P3 DiagGain** and **P4 Fourier**: run only in a secondary arm, if
  budget allows. Their role in the questions above is small.

Initialize every residual to zero so each arm starts exactly at the brain
(verify max |output − brain output| = 0 at init, as in `sketch/`).

Use the same rank r (start with r = 16 and r = 32) across arms.

### 2.4 Arms

| Arm | Description | Purpose |
|---|---|---|
| A0 | Frozen brain, no residual | floor |
| A1 | Full fine-tune per domain | ceiling for Q1 |
| A2 | Rank-r residual per domain, trained separately | Q1 |
| A3 | Single shared rank-r residual on the mixture | Q4 baseline |
| A4 | Routed P1 pool, E experts, top-k routing | Q3, Q4 |
| A5 | Routed P2 pool, E experts, top-k routing, shared basis | Q3 |
| A6 | Full-expert MoE, upcycled FFN experts, matched active compute | Q5 |
| A7 | Routed P3/P4 pool (secondary) | Q5 extension |

Match active compute across A4–A7 and trainable parameter counts across
A4–A5 as closely as possible. Report both counts for every arm.

Use E = 8 domains-worth of experts for A4–A5 (one per domain), and also
E = 32 as a stress test if budget allows. With E = 8 the router has an
easy job; with E = 32 it has to find structure that is not aligned with
the labels.

### 2.5 Training
- Optimizer: AdamW for all arms, same learning-rate search per arm family
  (search on validation of a held-out tuning domain, not on the reported
  domains). Log the schedule.
- Per-expert learning-rate scaling: `IDEA.md` §6 found per-expert
  conditioning varies 50×. Use an Adam-style per-expert scale (or report
  results both with and without it, if you have budget).
- Joint A/B training of P1 is known to be unstable (`IDEA.md` §6). Either
  freeze A and train B, or train jointly with gradient clipping and a
  small learning rate. Say which you did.
- Seeds: at least 3 seeds for every reported number. Report mean and
  standard deviation.
- Routing: top-2 over E, with the usual load-balancing auxiliary loss.
  Report the auxiliary loss weight.

## 3. Measurements

For every arm, report:
- Validation perplexity per domain, and mixture perplexity (token-weighted).
- Trainable parameters, stored bytes, and active FLOPs per token.
- Routing: entropy, per-expert load, fraction of tokens per top-1 expert.
- Expert distinctness: pairwise cosine similarity of the expert
  arguments (flattened ΔW_e), mean and max.
- Wall-clock training time and hardware.

For Q2, the subspace analysis:
- Stack the per-domain deltas for each target matrix. Compute SVD.
- Report the fraction of energy in the top-k directions, for k = 1, …, r.
- Compare against a random baseline: the same shapes, filled with
  Gaussian noise drawn from the matched covariance (or matched norm). Use
  at least 100 random draws for the baseline.
- Report principal angles between the domain subspaces.

For Q1, the rank curve:
- For each domain, plot the fraction of the full fine-tuning gain recovered
  against rank r ∈ {4, 8, 16, 32, 64}, with error bars from seeds.

## 4. Controls and pitfalls

- **Leakage.** Validation data must not enter any tuning, the learning-rate
  search, or the choice of rank. Keep a separate tuning domain.
- **Full fine-tuning baseline must be tuned as well**, or Q1 is biased
  against the residuals.
- **Token budget parity.** Every trained arm sees the same number of
  training tokens. Report it.
- **Brain quality.** If the chosen brain is weak on a domain, both
  residuals and full fine-tuning may look bad. The brain check in §2.1 is
  what protects against misreading this.
- **Subspace artifacts.** Deltas trained from zero with similar data
  share directions for trivial reasons (common gradient directions). The
  random baseline in §3 is there to catch this. Also report the result
  after removing the top gradient-mean direction, as a robustness check.
- **Do not claim generic "logic."** The experiment measures shared
  structure in the weight residuals. It does not measure reasoning. Do
  not write up Q2 as evidence that the shared part is "logical causation."
  If you want that claim, it needs a separate reasoning benchmark, which
  is out of scope.

## 5. Phases and gates

Work in order. Each gate has a stop rule. If a gate fails, write up what
you have and stop.

1. **Setup (gate 0).** Pick the brain and domains, document data and
   licenses, check the no-delta baseline, verify zero-init equivalence for
   P1 and P2. *Stop if* data cannot be licensed or downloaded for at least
   5 domains.
2. **Toy check.** On the 120M-class model (or a 124M-scale open model),
   run A0, A2 at r = 16, A3, and A4 with E = 8. Confirm the pipeline,
   metrics, and seeds work. *Stop if* A2 does not improve over A0 at all
   on any domain; that points to a bug, not a result.
3. **Q1 and Q2 on the main brain.** Run A0–A3 across all seeds. Compute
   the rank curve and the subspace analysis. Write RESULTS.md section 1–2
   after this phase, with the criteria from §1.
4. **Q3 and Q4.** Run A4, A5 and a matched-parameter A3. Write section 3–4.
5. **Q5.** Run A6 and, if budget allows, A7. Write section 5.
6. **Stress tests.** E = 32 routing, and attention-projection residuals,
   only if phases 1–5 are complete and budget remains.

Keep a budget log: GPU-hours per phase, and the estimated remaining budget.
If the estimate exceeds the cap given to you, stop after the current phase
and report.

## 6. Deliverables

Put everything under `experiments/` in the repo:

```text
experiments/
├── BRIEF.md           # this file (do not edit except for a deviation log at the end)
├── RESULTS.md         # results and decisions per question, with the criteria stated first
├── configs/           # one config per arm, including seeds and hyperparameters
├── scripts/           # training, evaluation, subspace analysis, plotting
├── results/           # raw metrics as JSON or CSV, one file per arm per seed
└── figures/           # rank curves, subspace energy, routing load, expert cosines
```

`RESULTS.md` must contain, in this order:
1. Environment: hardware, library versions, brain name and revision,
   data sources and licenses, token counts per domain.
2. The pre-registered criteria from §1, copied unchanged.
3. Results and a decision per question (support, against, or inconclusive),
   with the numbers that decided it.
4. Deviations from this brief, and why.
5. Failures and anything that looked wrong and was checked.
6. Budget used.

Do not write conclusions beyond what the numbers support. If a question
came out inconclusive, say so.

## 7. Committing the results

Commit only if the results are **useful**. For this brief, useful means at
least one pre-registered question was decided (support or against), and the
results are reproducible from the scripts and configs in the commit. A
clean negative result counts as useful. A run that crashed, a result that
could not be reproduced, or a result that depends on a deviation nobody
can justify does not count.

If the results are useful:
- Create a branch named `experiment/shared-residuals`. Do not commit to
  `main`.
- Commit the `experiments/` directory only. Do not commit raw data, model
  weights, or checkpoints. Keep results JSON small. If anything large is
  needed, reference it by path and hash.
- Do not push unless the user asks. Report the branch name and commit hash.

If the results are not useful, do not commit. Leave the working tree in
place and report what happened, so the user can decide.

## 8. Final report

When finished, report in a few sentences: which questions were decided and
how, whether the core assumption (small domain residuals sharing a basis)
held, whether P2 or P1 looked better, whether routing helped, whether the
results were committed (and the branch and hash), and anything that
blocked progress. Link to `experiments/RESULTS.md`.
