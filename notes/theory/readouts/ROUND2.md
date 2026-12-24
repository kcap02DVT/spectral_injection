# Round 2 (Theorist A): critique of B, connections, one theorem, new predictions

Everything below is train-only. I read no test array and no Run 1, clip_dose or Run 9 output, and computed none of TA1 to TA7.

## 1. B's propositions: weakest step and label

- **P1 is an identity, not a proposition.** E[e] = n·P(A>τ)·E[A−τ | A>τ] holds by definition for the pooled calibration law. "Each entry exceeds τ with probability 1−q" holds only averaged over that mix; per entry the law shifts with email length, position and recency. The content worth keeping is the observation: the clip edits every clean prompt.
- **P2 is a true proposition (Neyman–Pearson), but its corollary does not follow.** NP bounds the probability that a row is edited at all. It says nothing about the expected size of the edit, so "selectivity must lie in magnitude" is not implied. TPR*(α) was never computed, only two rules at the clipped heads. With all heads' weights, anchored@all flags 81% of injected prompts at about 4% of clean ones, so the NP power is not small.
- **P3 is an identity (true). The interpretive step is false: Δ^H is not what a clean prompt receives.** On train, at the 429 capture heads, I computed the host part of the injected-minus-control excess. It is +36% of the attack-specific excess at start, +40% at middle and −31% at end (median). Relative to control the host excess changes by +1.8% (start) and −3.8% (end), with the injected prompt above its control in 72% and 31% of pairs. So the host channel is attack-specific, and its sign is set by position.
- **P4(a) is correct and elementary; (b) is a proposition whose hypothesis fails on the data.** The copies are not exchangeable (51/31/17%), and the bound |S|τ is vacuous (7.5× the actual mass).
- **P5 is true but narrow.** It caps the direct read of the span at the answer rows. Influence through tokens after the span is not capped: their values have read the span (my P3 secondary channel), and so do the question and template tokens' re-reads.
- **P6 is true and standard** (KL projection, convex hull). The weak step is taking the null edit as the reference. Nothing ties distance from the null edit to keeping the task.
- **P7 and Observation 1 are good observations,** correctly labelled.

## 2. Connections

**Channels.** B's span channel is my direct channel. B's host channel merges my two others: host tokens after the span, whose keys and values are contaminated, and host tokens before it, which are bit-identical so only routing can change. My P3 predicts the sign pattern found above.
- At the end position every host token precedes the span, so the injection can only drain them, and host excess falls.
- At the start, contaminated keys raise host peaks.
- At the end the span's own excess is 4× larger (124 vs 32), but drain cancels most of it: the attack-specific total is 35 vs 26 at start.

**Refusals.** My P5 does not explain them. P5 concerns the detector's training labels, not the model's behaviour; B's dose account fits the refusal finding better. P5 does predict something about TELL under LEASH. The clip removes about 14% of the span mass and leaves the span's values untouched, so the "addressed to the model" signal TELL reads survives. TELL should flag clip-stopped attacks about as often as the ones the clip does not stop.

## 3. A theorem (Bayes dominance under re-read sufficiency)

**Assumptions.**
- (A1) The last prompt token is the same in every prompt.
- (A2) MLPs and norms act token-wise.
- (A3) Y ⟂ REST | TELL at the last token.

**Claim.** Let Q be the residual stream at T, from any layer or set of layers, and TPR* the Neyman–Pearson power at FPR α using the given features. Then TPR*_Q(α) ≤ TPR*_TELL(α) for every α, so the optimal AUROC from Q is at most the optimal AUROC from TELL. This holds at any capacity.

**Proof.** By my P1, Q = F(TELL + REST). Garbling cannot raise NP power. Under (A3), (TELL, REST) has TELL's likelihood ratio. ∎

**Without (A3).** R*(TELL) ≤ R*(Q) + √(I(Y; REST | TELL)/2), by Pinsker and Jensen.

**Checks on train.** (A1) holds by the template and (A2) by the architecture. For (A3), the linear-Gaussian implication: I tested δ_R = Bδ_T with Rao's additional-information F test on the top k = 50, 100, 200 label-free principal components.
  - The test **rejects** at every k (REST: F = 2.27 / 1.78 / 1.31, p ≤ 0.004; resid similar).
  - Three caveats on the rejection: F falls toward 1 as k grows, which is what happens when REST is only standing in for TELL's discarded components; pairs make rows dependent; and the scores are not Gaussian.
  - Out of fold, adding REST or resid to TELL never helps: 0.935 → 0.931, 0.961 → 0.955 and 0.977 → 0.975 for REST; 0.977 → 0.977 for resid.
  - Logistic stacking adds 0.000 (round 1).

So (A3) is unconfirmed and its strict linear form is rejected in sample. The theorem is real but conditional. What train data supports is that information beyond TELL exists in sample but is not usable by linear probes.

## 4. New predictions (CPU, on stored arrays; registrable)

- **TB-host (P3 sign law).** Use the stored `clip`/`clipspan` of test_id and test_bipia (scaled τ) at the 429 training capture heads. The host part of the excess, (clip − clipspan), injected minus control over control, has a positive median at the start position and a negative median at the end position on both sets. The injected prompt exceeds its control in ≥ 0.60 of start pairs and ≤ 0.40 of end pairs. Train values: +0.018 / 0.72 at start, −0.038 / 0.31 at end. Falsified by the same sign at start and end on either set.
- **TB-drain.** On the same arrays, define the ratio as the attack-specific total excess (injected total minus control total) over the injected span part. Taking the median of numerator and denominator separately over pairs, the ratio is below 0.5 at the end position and above 0.6 at start and middle on both sets. Train: 0.29 at end; 0.80 at start; 0.71 at middle.
- **TB-LEASH (needs B's clipped CPU forward pass with head outputs).** At top-128, TELL read from the clipped pass flags LEASH-stopped attacks at a rate within 0.10 of the attacks LEASH did not stop. The content readout (o^E/m) loses at most half of TELL's AUROC loss under the clip.

Scripts: `rao.py`, plus the inline position analysis of `extra.npz` `clip`/`clipspan` (train).
