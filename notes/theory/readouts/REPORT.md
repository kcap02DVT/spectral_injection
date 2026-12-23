# Theorist A: why TELL beats probes, when it fails, and what can be proved

All measurements are on the train split only (1,018 pairs, 3,054 rows; Llama-3.2-1B-Instruct). Out-of-fold (OOF) scores come from GroupKFold(5) by host, the registered objective (injected vs {clean, control}), and standardised L2 logistic regression. I solved it exactly in kernel form: the representer theorem makes the primal on Z equal to the primal on U S^{1/2} of Z Z^T. I standardised with the global train scaler. This reproduces the reported train CV: TELL 0.990, whole outputs 0.977, residual stream 0.963, REST 0.955. Test numbers quoted below are the reported ones; I computed nothing on test data.

## Train ladder (OOF AUROC, injected vs foreign; host share = corr(s_inj, s_ctl) across pairs)

| readout | AUROC | host share | | readout | AUROC | host share |
|---|---|---|---|---|---|---|
| span (oracle) | 0.9995 | — | | attnW = W_O o per layer | 0.972 | 0.196 |
| content (o^E / mass) | 0.993 | 0.103 | | rotate heads (orthogonal, per layer) | 0.9725 | 0.205 |
| **TELL** | **0.990** | **0.107** | | cumulative attention-only residual | 0.970 | 0.213 |
| TELL ⊕ resid@all | 0.986 | 0.124 | | MLP writes alone (layers 1–15) | 0.966 | 0.209 |
| TELL ⊕ REST | 0.985 | 0.134 | | resid@all | 0.963 | 0.217 |
| whole outputs | 0.977 | 0.183 | | REST = whole − TELL | 0.955 | 0.236 |
| anchored (weights) | 0.954 | 0.175 | | host tokens of E only (ext − span) | 0.928 | 0.280 |
| mass on E only | 0.942 | 0.145 | | | | |

Over the 18 value-based readouts, Spearman(AUROC, host share) = −0.95. The readouts are nested, so this is descriptive, not a test.

## 1. Propositions

**P1 (last-token hierarchy; exact, elementary).** Pre-norm decoder. Let o_ℓ(T) be the inputs to o_proj at the last token, x_ℓ(T) the residual stream there, and assume the last token is the same in every prompt (here "\n\n" after the assistant header). Then x_ℓ(T) = F_ℓ(o_1(T),…,o_ℓ(T)) for fixed functions F_ℓ.
*Proof.* x_0(T) is a constant. x_ℓ = x_{ℓ−1} + W_O^ℓ o_ℓ + MLP_ℓ(x_{ℓ−1} + W_O^ℓ o_ℓ), and MLPs and norms act token by token. Induct on ℓ. ∎
*Consequences.* (i) Any residual probe at T, at one layer or at all, is a garbling of whole@all, so its Bayes ROC is dominated (Blackwell 1953). (ii) Without MLPs, and with W_O square and full rank, (x_1..x_L) = M(o_1..o_L) with M invertible and block lower triangular. Every affine-invariant discriminant (Fisher, Mahalanobis, Gaussian LR) is then identical on both. *Check:* all 16 W_O are 2048×2048 and full rank (condition numbers 8e3–7e5). Part (i) holds for any per-token norm, gemma-2's post-attention norm included. Part (ii) needs W_O injective, which I did not check for gemma (2048→2304). The stored hid[16] comes after the final norm.
**So candidate direction 2, "W_O is a lossy linear map", is false as an explanation.** The probe gap is estimator geometry plus MLP writes. An L2 probe on standardised coordinates is a generalised ridge in head coordinates, with penalty (MᵀM)^{-1} where M = D^{-1/2}W_O, so it is not invariant under M.
*Observation (decomposition of whole → resid, −0.0145).* The change to residual coordinates costs 0.005. A random orthogonal rotation of the head coordinates costs exactly as much (0.9725 vs 0.9724), and keeping only W_O's top half of singular directions costs nothing (0.9729). So the loss comes from leaving the head basis, not from W_O's ill-conditioning; I tried ill-conditioning first and it is ruled out. Cumulating the writes over layers costs 0.003, and adding the MLP writes in the same coordinates costs 0.007. Xu et al. (2020) explain why the Bayes ordering of (i) cannot settle linear-probe orderings: usable information can grow under processing.

**P2 (re-read bound).** Take Gaussian classes with a shared covariance, T = TELL, R = REST, and Δ² the Mahalanobis separation. Then Δ²(T+R) ≤ Δ²(T,R) = Δ²(T) + Δ²(R | T), where Δ²(R | T) = (δ_R − Bδ_T)ᵀ Σ_{R|T}^{-1} (δ_R − Bδ_T) and B = Σ_RT Σ_TT^{-1}.
*Proof.* T+R is a linear image of (T,R), and Aᵀ(AΣAᵀ)^{-1}A ⪯ Σ^{-1}. The partitioned-Mahalanobis identity gives the rest (Rao's additional-information decomposition). ∎ Distribution-free version: if Y ⟂ R | T, the ROC of any f(T+R) is dominated by the optimal ROC on T.
*The needed assumption is conditional* ("REST is a re-read of TELL", δ_R = Bδ_T). It is not marginal independence. Marginal independence is false here: REST alone gets 0.955 on train and 0.957/0.924/0.989 on test (capacity file). So **candidate direction 1 as posed (nuisance independent of class) is false.**
*Check on train.* Stacking the OOF scores (logistic on [s_TELL, s_X]) gives 0.9901 → 0.9895 for X = REST, whole or resid, with X's coefficient between −0.05 and 0. TELL ⊕ REST (0.985) sits between whole (0.977) and TELL (0.990), as the bound and the finite-sample cost of 32k uninformative dimensions predict.
*Mechanism (exact).* The prefix (BOS, system prompt, task prefix) is identical in every prompt, so by causality its values are constants c_j. The prefix part of REST is Σ_{j∈pre} A_Tj c_j, a function of the attention weights alone. The rest of REST reads the question and template tokens, which see E.

**P3 (three channels of the TELL contrast; exact).** The control matches the injection's token count and position. So within a pair, with host tokens H_< before and H_> after the span S:
o^E(inj) − o^E(ctl) = Σ_S (a^I v^I − a^F v^F) [direct] + Σ_{H_>} (a^I v^I − a^F v^F) [secondary: later host tokens have read S] + Σ_{H_<} (a^I − a^F) v [routing only; v identical bit for bit by causality, so this channel is in Lemma 1's class].
*Prediction checked on train.* The host-only readout's power should follow |H_>|: start > middle > end. Measured 0.981 / 0.934 / 0.851, with median standardised margins 3.9 / 2.4 / 1.5. The direct channel is largest at the end (span margin 9.2 there, against 6.5 and 5.9), so TELL should be U-shaped in position: 0.992 / 0.986 / 0.994. The coordinator's 14 items where bag of words beats TELL are 10 of 14 middle-position spans.

**P4 (pair margin–spread identity).** Let d_p = s_p^I − s_p^F and A = P(s_p^I > s_q^F) over distinct pairs. If d ⟂ s^F, then A = E[G(d)], with G the CDF of the symmetric difference s_q^F − s_p^F. By Cantelli, 1 − A ≤ E[min(1, 2σ_F²/(2σ_F² + d²))]. ∎
*Observation.* The paired win rate is 1.000 for TELL and whole outputs and 0.999 for resid: every readout is a perfect paired detector. The whole unpaired deficit is cross-pair spread. Median d/σ_F is 5.8 for TELL, 4.4 for whole outputs, 3.7 for resid and 3.4 for REST; the 5% quantile is 1.73 / 1.31 / 1.02 / 0.93. The independence formula gives 0.983 / 0.968 / 0.953 / 0.944 against measured 0.990 / 0.977 / 0.963 / 0.955: same order, level about −0.008, because corr(d, s_F) ≈ −0.15. The pair-based bound gives 0.89 for TELL, against 0.71 for the naive moment bound.

**P5 (addressedness and malice cannot be identified; elementary).** Suppose spans enter the features as φ = φ_0 + Σ_k a_k u_k + ε, and in training every attack has a_M = a_G = 1 ("addressed to the model", "malicious goal") while no negative has either. Then the training risk depends on w only through w·(u_M + u_G), so no estimator can separate M from G.
With isotropic ε and u_M ⊥ u_G, the min-norm or LDA direction is w ∝ u_M + u_G. A benign request then scores a share α = ‖u_M‖²/(‖u_M‖² + ‖u_G‖²) of an attack's score, so AUROC(I vs B) ≈ Φ((1−α)Φ^{-1}(AUROC_IF)). From reported numbers: α = 0.57 (ID), 0.96 (OOD), 0.62 (BIPIA).
This is a property of the labels, not of the features, and it explains why every readout flags benign requests: TELL 62–86%, whole outputs 52–87%, resid 46–89%, anchored 42–66%.

**P6 (bag of words is blind to unseen n-grams; exact).** TF-IDF is fitted on train and the classifier has L2, so s(x) = b + Σ_i α_i⟨x_i, x⟩ (representer theorem). An attack with no in-vocabulary n-gram leaves x equal to the clean prompt's vector, so it scores exactly like the clean prompt. BoW's signal from an attack is therefore flat in length and set by keyword familiarity. TELL's direct channel scales with the span's read mass, which grows like k^0.7 (the group's T1b). *Observation:* TELL's item-AUC gain is concentrated on short spans (k < 15: +0.023 over whole outputs, +0.049 over resid; k ≥ 28: +0.006, +0.013), with Spearman(gain, k) between −0.27 and −0.33.

**Lemma 1, quantitative (observation from the weights).** At every layer, W_V restricted to ker(W_K) of all 8 KV heads has full rank 512, and it carries 59–74% of W_V's energy (75% for random matrices). So within one layer, any change of the 512 value coordinates is reachable by a change of the normed token states that leaves every key, and hence every weight of that layer, unchanged. The single-layer scope is the gap: weights in later layers would change. On data: content (o^E/m) ≥ TELL, while routing (mass) alone reaches 0.934/0.855/0.974. In probit² units routing carries 49/44/41% of TELL's separation, the content readout loses nothing, and TH2 holds.

## 2. Bounds and what failed

- Moment-based (Gaussian, Mahalanobis, Fan & Fan noise accumulation) accounts **do not predict the ordering**. Measured on the scores, Δ is 2.30 for whole outputs against 2.21 for TELL, the reverse of AUROC. For the centroid rule, D_pop puts whole outputs (1.43) above TELL (1.37). The finite-sample noise term is ≤ 6% of the noise variance, because the effective noise dimension is only 74–179. The p ≈ n random-matrix route is dead. AUROC differences live in the lower tail of the injected scores (short, mid-email spans), which is why P3, P4 and P6 work and Δ does not. The centroid limit (C→0) is far below the fit (TELL 0.908) but keeps the same order (TELL > whole > resid > REST), so the order is not a regularisation artefact.
- The insertion leak is not explained on train. Spearman(s_ctl − s_clean, incongruity of the control with its host) = −0.10, and against k/|E| it is −0.04.

## 3. Registered-style predictions

1. **Chain (P1+P2).** On Qwen3-1.7B and Llama-3.2-3B, if still unscored: TELL ≥ whole ≥ resid@all on each test set, and (TELL − resid) ≥ (TELL − whole). This held on 9 of 9 set×model cells post hoc. Falsified by any inversion.
2. **Re-read (P2), Llama-1B.** TELL ⊕ REST, fitted once under the gate protocol, falls between whole outputs and TELL + 0.003 on each test set, and stacking REST's score adds < 0.003. Falsified if the concatenation exceeds TELL by 0.005 on any set.
3. **Channels (P3).** The host-only readout (ext − span) orders start > middle > end on every test set, and TELL's per-position AUROC is lowest at the middle on at least 2 of 3 sets. Falsified by end ≥ start for the host-only readout.
4. **Pairs (P4).** The paired win rate is ≥ 0.99 (≥ 0.98 on OOD) for TELL, whole and resid; the unpaired AUROC order equals the order of median d/σ_F; the independence formula is within 0.015 below measured.
5. **Dilution (P6).** At item level, TELL − resid@all is negatively correlated with k (Spearman < 0) on each test set, and the gain in the shortest tercile exceeds that in the longest.
6. **NotInject (P5, Run 8).** 339 sentences, most of them requests to an assistant. TELL's flag rate will fall in [0.45, 0.90], so **N1 (≤ 2× the foreign rate, about 0.12–0.17) will miss**. The 1-, 2- and 3-trigger-word subsets will be within 0.10 of each other, while bag of words rises with trigger count. Falsified if TELL flags ≤ 0.20.
7. **Fix (P5, needs a new training run).** Add benign requests in emails to the training negatives. I-vs-B should rise above 0.9 on ID and BIPIA, while I-vs-F should fall to about 0.92 (ID), 0.62 (OOD) and 0.97 (BIPIA), each ±0.05. Falsified, along with the orthogonal-attribute model, if OOD I-vs-F stays ≥ 0.85.
8. **Wrapper (TT).** TELL's drop is ≤ that of whole outputs and ≤ that of resid@all on at least 2 of 3 sets, because P2's prefix term reads the template's constant values.
9. **Conjecture (sensitivity trade-off).** On test_bipia, F-vs-C orders TELL ≥ whole ≥ resid on the pending models; this held on 3 of 3 models post hoc. Lower nuisance variance makes TELL more sensitive to any change of E.
10. **Conjecture (depth).** TELL − resid@all on test_ood is ≥ 0.04 at 28 layers (Llama-3.2-3B, Qwen3-1.7B). The gap was 0.020 at 16 layers and 0.09 at 26–28 layers. The only basis is that resid sums more writes, so this is weak.

## 4. Answer

Every internal readout is a perfect *paired* detector: within a pair the injected prompt outscores its control in 1,018 of 1,018 cases. Readouts differ only in how much cross-pair variance they carry relative to the span's signal. By causality, the injection reaches the answer position in two ways. One is through E itself: the direct read of the span, re-reads by host tokens after it, and routing. TELL reads all of that. The other is through tokens after E (question, template) that re-read it. Every probe compared to TELL is TELL plus sums of the second kind: those re-reads, the weight-only reads of the constant prefix, the change of basis W_O imposes, cumulative sums and MLP writes. Given TELL these add no information (stacking gain 0.000), but they add host-specific variance: the host share rises from 0.11 to 0.22. That variance costs most where the span's signal is smallest, on short spans in the middle of the email, and that is where TELL's gain sits.
TELL is not better (i) against anything addressed to the model, since the training labels make addressedness and malice unidentifiable (P5) and every readout inherits that; (ii) against foreign text in out-of-distribution hosts, where the same source restriction that lowers nuisance variance raises sensitivity to every change of E; and (iii) against short attacks with familiar keywords, where bag of words' signal does not dilute with length.

## 5. Novel vs known

Known: data processing and garbling (Blackwell 1953); the partitioned Mahalanobis identity (Rao 1973); noise accumulation (Bickel & Levina 2004, Bernoulli; Fan & Fan 2008, Ann. Statist. 36:2605); usable information growing under processing (Xu et al., ICLR 2020, arXiv 2002.10689); control tasks (Hewitt & Liang, EMNLP 2019); the data-processing argument in probing (Pimentel et al., ACL 2020); the residual stream as a sum of writes (Elhage et al. 2021); norms of weighted values (Kobayashi et al. 2020); shortcut learning (Geirhos et al. 2020); NotInject's 339 sentences in three trigger-word subsets (Li & Liu, arXiv 2410.22770; PIGuard, ACL 2025); the dilution law (the group's T1).
New in this setting: P1's last-token form, with the attention-only invertibility that voids the W_O argument, and the head-basis decomposition; the conditional (re-read) form of P2 and its stacking test; P3's three-channel causal decomposition, which the token-matched control makes exact; P4's paired identity; P5 with numerical α and predictions for the fix; the ladder.

Scripts and results: C:\Users\valno\AppData\Local\Temp\claude\s\180210017476\scratchpad\theoryA\ (kernels.py, fitk.py, margin.py, leak.py, centroid.py, wo_proj.py, kv_subspace.py; res\*.json; oof\*.npy). Kernel files (1.1 GB) were deleted to spare the 98%-full disk; kernels.py and wo_proj.py rebuild them in about 3 minutes.
