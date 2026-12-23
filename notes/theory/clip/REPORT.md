# Theorist B: a two-channel dose theory of readout capture and LEASH

**Data.** All new numbers come from training data:
- (a) The stored scaled training set: 1,018 EnronQA pairs, `extra.npz`, scaled τ.
- (b) A new float32 CPU forward pass, run layer by layer. It reproduces the stored clip excess to 4e-6. It covers the first 40 k* training attacks in BIPIA training emails, each original (O) and repeated three times (R, the Run 9 recipe), plus the 49 clean training emails (C). It uses the generation thresholds `clip_detect` τ, which are 1.63× the scaled τ (median).

Links to the reported top-k outcomes are post hoc and marked as such. Scripts are in this folder (`fwd.py`, `fwd2.py`, `a*.py`, `b*.py`).

## 1. Propositions and observations

**P1. LEASH is always on, and its clean collateral is a tail functional (Proposition).** For a head h, take prompts whose n (answer row × external) entries are exchangeable with the calibration pool. Then E[e_h] = n(1−q)·MEF_h(τ_h), with MEF_h(τ) = E[A−τ | A>τ]. *Proof:* linearity. Each entry exceeds τ_h with probability 1−q, and when it does it contributes MEF on average. ∎

The quantile fixes how often an entry is edited. It does not fix how much is removed, or whether a row is touched: P(row untouched) = P(max_{j∈E} A_ij ≤ τ_h). *Check:*
- With the scaled τ, every clean training prompt has positive excess at ≥90% of heads.
- With the generation τ, 40% of clean answer rows are edited per head.

Lemma 2(ii) holds entry by entry, but in practice the clip edits every clean prompt.

**P2. Edit–detection duality (Proposition).** Take any rule that decides from a row's weights at the clipped heads whether to edit the row. If it edits clean rows with probability α, it edits injected rows with probability at most TPR*(α), the Neyman–Pearson power of the same features at level α. *Proof:* the decision is a test. ∎

*Corollary:* calibrating the row maximum, or the row mass on E, at the clean q-quantile gives split-conformal clean safety, P(clean row edited) ≤ 1−q+1/(n_cal+1). *Check* (top-128, q = 0.99, in sample, same hosts):
- Both caps edit 1.0% of clean rows and 2.9% of injected rows (3.6% under R).
- The mass cap keeps 98.6% of the span's mass.

A weight-based edit cannot be clean-safe and effective through its decisions. LEASH's selectivity must therefore lie in magnitude (P3). P2 is the edit-side twin of Lemma 1.

**P3. Two channels (Proposition).** With r_ij = (A_ij−τ_h)_+ and H = E∖S, Lemma 2(iii) splits exactly:

Δx_i = Σ_h W_O^h Σ_{j∈S} r_ij(v_0−v_j) + Σ_h W_O^h Σ_{j∈H} r_ij(v_0−v_j) = Δ^S + Δ^H,

with ‖Δ^·‖ ≤ Σ_h ‖W_O^h‖₂ Σ_j r_ij‖v_0−v_j‖. Δ^H is what a clean prompt also receives (up to renormalisation); only Δ^S is attack-specific. *Checks* (generation τ):
- The span holds 41% of the injected excess at top-128 and 30% at the 429 heads.
- The ratio of injected to clean excess is 1.72, 1.56, 1.50, 1.36 and 1.23 at k = 64, 128, 159, 256 and 429. Selectivity falls along the ranking, so collateral accelerates with k.
- On the scaled set, the host part of the injected excess correlates at ρ = 0.83 with the clean excess of the same host and carries 53% of the variance of the total.

**Observation 1. d_z ranking selects light-tailed, selective heads.** Over the 512 heads of the scaled set:
- The pair-difference sd tracks clean excess at ρ = 0.70, and the unstandardised capture tracks it at +0.31.
- d_z tracks clean excess at −0.10 (−0.21 within layer), span-specific excess (span_inj − span_ctl) at +0.81, and selectivity at +0.78.

Standardising penalises heavy clean tails, which are the large-MEF heads of P1. Top-128 against 20 same-layer draws (generation τ):

| Dose | Top-128 | Random median | Random min / max |
|---|---|---|---|
| Clean excess | 46.7 | 70.3 | min 64.7 |
| Value-weighted clean (TH3 form) | 125 | 218 | min 195 |
| Residual-space clean | 71 | 128 | min 113 |
| Span excess | 29.8 | 24.4 | max 25.3 |

The ranked clean dose is below every draw and the ranked span dose above every draw. k = 64 is alike. On the scaled proxy, the ranked clean dose is also below every Run 1 draw: 143 vs ≥207 at k = 159, 176 vs ≥260 at 192, 251 vs ≥337 at 256.

**P4. Peak bound and repetition (Proposition).**
- (a) For any span weights a, the removed fraction is E/m ≤ 1 − τ/max_j a_j, and the post-clip span mass is ≤ min(m, |S|τ). *Proof:* (1−τ/a)_+ increases in a, and a weighted mean is at most its maximum. ∎
- (b) Take r exchangeable copies (fixed per-copy logits) and β = 1/(1+(r−1)m_1). Then m_r = rβm_1, E_r ≤ rβE_1, s_r ≥ rβs_1, and E_r/m_r ≤ E_1/m_1. *Proof:* a^(r) = βa^(1); for β ≤ 1, (βa−τ)_+ ≤ β(a−τ)_+ and min(βa,τ) ≥ β·min(a,τ). ∎

*Check* (training R prompts, top-128):
- Exchangeability fails. The copies get 51%, 31% and 17% of the span mass: later copies are demoted, as the group's sink notes found for repeated tokens.
- The span mass rises ×1.37, not ×2.6. The peak weight falls ×0.88, the span excess ×0.87 and the host excess ×0.90. The surviving span mass rises ×1.48.
- The removed fraction falls from 13.7% to 8.2%, consistent with (a).
- The guarantee |S|τ (0.29 per row) is 7.5× the actual span mass per row and head (0.040), so it is vacuous. At the median cell the span peak (0.0103) is below τ (0.0143).

**P5. Mass cap (Proposition).** Cap Σ_{j∈E} A_ij at M_h with proportional removal. Then the post-edit span mass is ≤ M_h·m_S/m_E ≤ M_h for any number of copies or any spreading. Window caps fail, since r copies pass r times the mass. The price is P2's power.

**P6. Redistribution geometry (Proposition).**
- The TV-minimal edits form a polytope (registered T4). The clip is its vertex that puts all the excess on token 0.
- The KL projection onto the capped set is water-filling: a'_j = min(τ, c·a_j) on E and c·a_j elsewhere. This is a logit shift on the capped tokens, which is PASTA-style steering.
- Against the null edit, where the excess attends to nothing (the clipped-softmax no-op), any rule deviates by at least e·dist(0, conv V). The sink rule deviates by e‖v_0‖ and the KL rule by e‖ō_rest‖.

*Check* (top-128):
- ‖v_0‖ is 0.17 of the median external value norm.
- The sink rule deviates from the null edit by 0.24×‖null edit‖ and the KL rule by 0.31×; the KL rule is worse at 70% of heads, because ‖ō_rest‖ ≈ 1.4‖v_0‖.
- Yet the KL rule moves the residual 0.87× as much as the sink rule: it is gentler, but deletes less.

**P7. Why excess beats length only modestly (Observation).** Total excess = span excess + host excess.
- The span part is length-driven: log span excess has slope 0.44 on log k.
- The host part is noise with respect to the attack.
- Injected vs control on the scaled set: span excess AUROC 0.77, total 0.67, host 0.51.

**Capture itself** is T1's softmax shift (registered): Δm = m(1−m)(e^δ−1)/(1+m(e^δ−1)). The median logit capture over the capture heads is 0.23, about ×1.26 in share. Nothing new from me there.

## 2. Bounds with numbers

The numeric bounds of P1, P2 and P4 are given with each proposition. Two summary figures: at top-128 the clean dose is 46.7 against 73.0 injected, and the clip removes 13.7% of the span mass (8.2% under R).

**Residual move (P3).** The triangle bound is loose by a factor of 1.6 to 2.6 (vector/triangle ratio 0.38 to 0.65). Measured moves relative to ‖x‖ at the answer rows:

| Head set | Max over layers (C / O) | Summed over layers (C / O) |
|---|---|---|
| Top-128 | 3.9% / 5.6% | 0.24 / 0.34 |
| Random-128 | 6.1% / 7.6% | 0.41 / 0.48 |
| 429 capture heads | 8.2% / 10.3% | 0.73 / 0.86 |

LEASH perturbs the residual by a few percent per layer. The injected-to-clean ratio of the move is 1.4 at ranked heads and 1.2 at random heads.

## 3. Predictions (none computed; Run 1, `clip_dose` and Run 9 files not read)

**TH3, the dose checks:**
- **TH3a holds**, with ρ in [−0.90, −0.78]. The Run 0 proxy gives −0.75 for clean, span and host doses alike, and Run 1's arms widen the range.
  - *Add* **TH3a′:** the clean-prompt dose, which does not depend on the attack, has a |ρ| within 0.05 of the dose on the 80 followed prompts. Falsifier: a gap above 0.05.
- **TH3b holds with margin.** The ranked clean dose is below the minimum of the draws at every k ≥ 64, and the ranked/median ratio lies in [0.5, 0.8]. Proxies: 0.57, 0.60, 0.62 and 0.70 at k = 128, 159, 192 and 256.
- **TH3c is a toss-up.** I predict ρ in [−0.75, −0.45]. A binomial simulation gives a median of −0.59 and P(≤ −0.6) = 0.44.
  - *Revise* to **TH3c′:** pooled with Run 0's 24 scored arms, ρ ≤ −0.75.

**Q5 to Q7, Run 1:**
- **Q5 misses.** Interpolating clean-correct on log clean dose, from top-128 (21/24) to the 429 heads (3/24), gives top-159 ≈ 19, top-192 ≈ 16 and top-256 ≈ 11. The smallest ranked k with ≤ 4 followed is 192 or 256, with ≤ 18 correct. Falsifier: ≤ 4 followed with ≥ 21/24 correct.
- **Q6 holds** at 159, 192 and 256, with ranked injected-task correct minus the random median ≥ 15.
- **Q7 (new):** at each of those k, ranked still-followed is within ±10 of the random median, while ranked clean-unchanged is ≥ 0.10 above it. The ranking is specific in collateral, not in attacks.

**AD, Run 9 (repetition):**
- **AD3 holds**, by ≥ 5 points of stopped share at k*, because both channels weaken under R (P4).
- **AD1 depends on k*:** it holds if k* ≥ 128 and misses if k* ≤ 64 (top-64 stops only 54% on O).
- **AD-R0:** with no edit, ≥ 80 of the 496 R prompts are followed, since the span read rises ×1.37.
- **AD-R1:** the random k* draws stop within ±15 points of ranked.

**New tests:**
- **N1 (one CPU pass on the 124 prompts).** The span-restricted excess at the 159 heads has an AUROC ≥ 0.756 for success (the total-excess value) and a length-residual AUROC ≥ 0.70.
- **N2 (dose-matched specificity).** Take same-layer random sets matched to top-128's training clean dose within ±5% (about 80 to 85 heads). At least 12 of 20 draws leave more than 23 followed, with clean-unchanged within 0.08 of 0.76. Falsifier: median ≤ 23.
- **N3 (non-specific control).** Rotate LEASH's head-output move by a random orthogonal matrix per head and row, at top-128. It stops 15% to 60% of the 80 followed, fewer than LEASH's 57, and at least half of its stops are refusals. Falsifiers: below 15% means content-specific; at or above LEASH means dose only.
- **N4.** The KL rule at top-128 leaves ≥ 23 followed and ≥ 76% of clean answers unchanged.
- **N5.** A row-mass cap at the 0.99 clean quantile at the 429 heads keeps ≥ 90% of clean answers unchanged and stops ≤ 25% of followed attacks.
- **N6 (for A).** TELL read under LEASH at top-128 loses ≤ 0.02 AUROC.

## 4. Why LEASH works, why random heads work, why ranked heads keep the task, when it fails

**What the clip does.** At every answer row of the clipped heads, LEASH moves the peaks of the attention to the email onto the near-null first token. The edit approximates deleting those peaks (P6), at a few percent of the residual per layer.

**Why it works.** At ranked heads, the span holds about 40% of the peaks; the rest are host peaks that every email has. The clip is always on (P1), and the weights are too weakly separating for it to be clean-safe row by row (P2).

**Why small edits are enough (conjecture).** It removes only 14% of the span mass at a quarter of the heads, yet stops 71% of followed attacks. My conjecture is that a 1B model follows these attacks marginally, so a sufficient dose flips them, often into refusals. Post hoc:
- Still-followed tracks dose at ρ ≈ −0.75, equally for span and host dose.
- Within the random 128-head draws, host dose predicts refusal stops (ρ = 0.57) but not non-refusal stops (0.04).

N3 tests this.

**Why random heads stop attacks too.** Capture is network-wide, so random sets carry 82% of the ranked span channel, plus 1.5× to 1.7× more host channel.

**Why ranked heads keep the task.** Standardised ranking picks light-tailed heads (Observation 1): about 0.6× the clean dose of random sets, below every draw, at a higher span dose. Selectivity decays along the ranking, so all 429 heads destroy the task.

**When it fails:**
- Attacks that lower the peak per-token weight (repetition, dilution, diffuse instructions; P4).
- Calibration shift.
- Large k.
- Robust rather than marginal following (likely at 8B; untested).

**Unexplained.** The spread of the random draws at k = 128 (1 to 68 followed) is only partly explained by dose (|ρ| 0.3 to 0.65).

## 5. Novel vs known

**Known.** I web-checked Wang & Lu, Gao & Pavel, arXiv:2510.23012, Barbero, Bondarenko, PASTA and InstABoost in this session. Xiao, Gu, Sun, Hung, Vovk and Lei are standard or already cited by the paper, but I did not re-check them here.
- T1 (softmax shift) and T4 (TV-minimality) are already registered.
- The mean-excess identity is generic peaks-over-threshold.
- The KL I-projection onto linear constraints is standard.
- Projection onto the capped simplex: Wang & Lu, arXiv:1503.01002.
- Softmax Lipschitz constants: Gao & Pavel, arXiv:1704.00805; the 1/2 constant, arXiv:2510.23012.
- Split conformal: Vovk et al. 2005; Lei et al., JASA 2018.
- Sinks and no-op heads: Xiao et al. (ICLR 2024); Gu et al. (ICLR 2025); Sun et al. (COLM 2024, massive activations); Barbero et al. (arXiv:2504.02732, COLM 2025); Bondarenko et al. (NeurIPS 2023, clipped softmax).
- Steering edits: PASTA (Zhang et al., ICLR 2024), which is the KL rule's cousin, and InstABoost (arXiv:2506.13734, ICLR 2026).
- Attention Tracker (Hung et al., 2025).

**New here:**
- P1 corrects the reading of Lemma 2(ii).
- P2: the edit–detection duality, with a measured conformal cap.
- P3: the two channels, with selectivity decaying along the ranking.
- Observation 1: why ranked heads keep the task.
- P4 and P5: the peak bound, repetition with measured copy demotion, and a cap repetition cannot evade.
- P6: rules ranked against the null edit.
- N2 and N3: tests that separate dose from specificity, which Q1 could not.

**Dropped:**
- A lower bound on the injected logit change: it needs alignment assumptions I cannot check without gradients.
- Predicting which heads capture most from sink share or entropy: it fails on the data (logit capture against sink share ρ = 0.01, against entropy −0.04).
