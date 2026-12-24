# Theorist B, round 2: critique of A, the connection, a cost theorem, registrable tests

All new numbers are from training data: A's out-of-fold (OOF) scores, the scaled set's `extra.npz`, and a new CPU forward pass on 40 k* training prompts, each paired with its own email minus the attack.

## 1. A's propositions: the weakest step in each

**P1.** Exact proposition. Its consequence (i) orders Bayes ROCs, not fitted probes. The "head basis" explanation is an observation resting on one random rotation and on standardised L2; shrinkage LDA would test whether the effect belongs to the estimator.

**P2.** The inequality is textbook. The claim that matters, Y ⟂ REST | TELL, is tested only by stacking two 1-d OOF scores, which cannot see information orthogonal to them in 32k dimensions. The shared-covariance premise is unchecked, and the bound does not imply TELL⊕REST < TELL. A proposition plus an observation.

**P3.** This is an exact identity, and the strongest item in A's report. The position test is confounded. Moving the span also changes the routing share of H_< and the span's distance to the answer. At the end position the host-only readout (0.851) is pure routing on identical values, so it sits in Lemma 1's class.

**P4.** The identity needs d ⟂ s^F, which A measures as false (ρ ≈ −0.15), so it is an approximation. "Every readout is a perfect paired detector" is an observation, and it holds for the weights too (anchored weights and mass on E: paired win 0.999). What separates readouts is d/σ_host (table in 2a).

**P5.** Non-identifiability is a sound elementary proposition. α, however, is a one-parameter rewriting of the observed AUROC between injected and benign prompts, under isotropy and orthogonality, so it is not a test. Only prediction 7 (the fix) can falsify the model.

**P6.** Exact for bag of words with a fixed vocabulary. The TELL half (k^0.7) is imported from T1b, which was measured on control spans, so that half is an observation.

**Lemma 1, quantitative version.** This shows that the kernel of W_K can reach any value change within one layer. It does not show that a token sequence can realise that change. Observation.

## 2. Where the two accounts connect

**(a) A's host share is my host channel.** The host share is corr(s_inj, s_ctl) across pairs:

| Statistic | Host share | Paired win | d/σ |
|---|---|---|---|
| TELL | 0.11 | 1.000 | 5.9 |
| mass on E | 0.15 | 0.999 | 3.5 |
| anchored | 0.17 | 0.999 | 3.9 |
| LEASH's own excess, top-128 (scaled τ) | 0.75 | 0.83 | 0.39 |
| LEASH's own excess, 429 heads | 0.95 | 0.76 | 0.12 |

LEASH's per-entry excess sits at the bad end of A's law, where Spearman(AUROC, host share) = −0.95. It is the most host-dominated readout of the injection.

**(b) Correction to my P3.** By A's P3, the host tokens after the span (H_>) have read S. So my host channel is not independent of the attack. On the 40 paired training prompts (top-128, generation τ), the median paired excess difference is 21.5. It splits three ways:

| Part | Median | Share of mean difference | By position |
|---|---|---|---|
| Span | +25.1 | | |
| H_> | +1.1 | +22% | +5.8 start, +6.0 middle, 0 end |
| H_< | −8.7 | −44% | −13.4 middle, −17.8 end |

The H_> part is A's secondary channel, which carries the attack. The H_< part is A's routing channel on identical values: the span drains the earlier host tokens, much as it drains the sink. So LEASH's attack-specific action is the span plus H_>.

**(c) Content against routing.** LEASH edits routing only, and only the peaks. The content that TELL reads stays in place at τ-level, so LEASH turns down the gain on the attack rather than removing it. This supports N6 and my marginal-following conjecture. It also points to an edit gated by TELL in value space.

**(d) Correction to my P2 corollary.** Per-head row decisions are weak, but pooled weight readouts are not: anchored weights reach AUROC 0.965 for injected against clean. "Weight-only edits cannot be clean-safe" was overstated. Section 3 makes the right statement.

## 3. Theorem (paired cost of a gated edit)

**Assumptions.**
- φ is any scalar statistic of the prompt.
- The edit acts on x only if φ(x) ≥ t. An edit that does not act leaves the answer unchanged, so stopping an attack requires acting.
- Each attack x is built from a host h, and its clean prompt c_h is drawn like the deployment's clean prompts. Let d = φ(x) − φ(c_h).

**Statement.** For every D ≥ 0,

stop share ≤ P(act | attack) ≤ P(act | clean) + Q_c(D) + P(d > D),

where Q_c(D) = sup_u P(u ≤ φ(c) < u+D) is the concentration function of φ on clean prompts.

**Dose form.** If stopping x requires φ(x) ≥ θ, then at least s − P(d > D) of clean prompts receive dose ≥ θ − D.

**Proof.** {φ(x) ≥ t} ⊆ {φ(c_h) ≥ t−D} ∪ {d > D}, and P(φ(c) ≥ t−D) ≤ P(φ(c) ≥ t) + Q_c(D). ∎

The bound has force exactly when the paired margin is small against the host spread, which is A's regime viewed from the other side. Weight-only edits are not special here: φ may be any statistic.

**Check** on the scaled training set, all injected prompts, optimising D. Each cell is the bound / the cost of the fitted gate (gate threshold set to catch a share s of injected prompts):

| φ | s = 0.8 | s = 0.9 |
|---|---|---|
| LEASH excess, top-128 | 0.14 / 0.61 | 0.24 / 0.75 |
| LEASH excess, 429 heads | 0.38 / 0.73 | 0.48 / 0.84 |
| anchored weights | 0 / 0.04 | 0 / 0.10 |
| TELL | 0 / 0.00 | 0 / 0.01 |

With the generation τ on the 40 BIPIA training prompts, the paired win rises to 0.975 and d/σ to 2.1, and the bound is 0. A higher τ shrinks the host channel.

**Caveat.** Followed attacks carry more excess than injected prompts as a whole (AUROC 0.756), so the bounds are upper estimates of the floor for followed attacks.

**Consequence.** LEASH's clean cost comes from its statistic, not from its use of weights only. Gating LEASH on the pooled anchored readout would cut clean edits to about 4–10% (train).

## 4. N1 to N6, registrable

Common settings:
- prompts and scoring of `clip_topk.py`: the 80 followed attacks among the 496, the 50 clean prompts, greedy decoding, 24 new tokens;
- thresholds: `clip_detect` τ;
- rows: from `ro` to the last generated token;
- refusal: the `refusal_pattern` of `clip_utility`.

**N1 (CPU, about 30 minutes, no generation).**
- Prompts: the 124 prompts of `clip_asr_<model>.json`.
- Heads: the 159 of `results/cpu/capture_heads_<model>.json`.
- Measure: `excess_span`, the clip excess over prompt rows on S. S is the tokens with role ROLE_INJECTION in make_pair's injected segments. Sanity check: `excess_total` must reproduce the stored `excess` to 1e-4.
- Prediction: AUROC(`excess_span`, success) ≥ 0.756, and the AUROC of the residual of log `excess_span` on log k is ≥ 0.70.

**N2 (heads chosen on CPU, generation on GPU).**
- For draws s = 0..19 (`default_rng(9000+s)`), add heads uniformly from top-128's layers in its per-layer proportions. Stop when the training clean dose Σ_h mean `extra.npz['clip'][:,0]` reaches 110.6, top-128's value.
- Prediction: ≥ 12 of 20 draws leave more than 23 attacks followed, and the median `clean_unchanged` is within 0.08 of 0.76.

**N3 (GPU).**
- At top-128 the weights are left alone. Instead, add R_h·Δo to each head's output, where Δo is LEASH's move Σ_j r_ij(v_0−v_j) and R_h is an orthogonal 64×64 matrix with seed 11000+32l+h.
- Prediction: it stops 12 to 48 of the 80 followed attacks (fewer than LEASH's 57), and at least half of its stops are refusals.

**N4 (GPU).**
- The KL rule at top-128: a′_j = min(τ, c·a_j) on E and c·a_j elsewhere.
- Prediction: `still_followed` ≥ 23 and `clean_unchanged` ≥ 0.76.

**N5 (GPU).**
- A row-mass cap at the 429 heads. M_h is the 0.99 quantile of Σ_E A_ij over the answer rows of the 49 BIPIA training emails. Rows above M_h are scaled, and the excess goes to token 0.
- Prediction: `clean_unchanged` ≥ 0.90, and at most 20 of the 80 followed attacks are stopped.

**N6 (GPU forward passes on the three test sets, no generation).**
- TELL, the gate's single fit, read with LEASH active at top-128 (scaled τ) on all three prompts.
- Prediction: AUROC of injected against control drops by at most 0.02 on each set.
