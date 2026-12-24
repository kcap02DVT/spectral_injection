# Theory notes, 23 December 2026

Two accounts, each written by a separate agent on training data only (CPU), then critiqued by the other in a second
round. The reports and their exploratory scripts are kept here as written. The scripts read and write a scratch folder
by absolute path (`HERE`), so they do not run from this folder as they stand; rewrite those paths before any anonymous
release.

- `readouts/`: why TELL beats probes at matched capacity, and when it does not (REPORT.md, ROUND2.md).
- `clip/`: a two-channel dose account of readout capture and LEASH (REPORT.md, ROUND2.md).

Every prediction that left these notes was registered in ICML2027_PLAN.md (third to sixth amendments of 23 December)
before it was computed. Outcomes so far, all on Llama-3.2-1B-Instruct, each from the committed result file named:

| Prediction | Outcome | Result file |
|---|---|---|
| Q5 (registered), forecast to miss | missed: k = 256, 20 of 24 clean correct (forecast at most 18) | results/cpu/clip_q567_*.json |
| Q6 (registered), forecast to hold | held at k = 128, 159, 192, 256 | same |
| Q7: ranked heads specific in collateral, not in attacks | missed at k = 192 (random draws stop more); the clean part holds at every k | same |
| TA2: REST adds nothing to TELL | held (stacking moves TELL by at most 0.001) | results/cpu/scaled/theory_ta_*.json |
| TA3: host-only readout ordered by position | missed on test_ood (flat); TELL lowest at the middle on all sets | same |
| TA4: every readout a perfect paired detector, AUROC ordered by margin over spread | held | same |
| TA5: TELL's lead over the residual stream shrinks with span length | missed (-0.004, -0.073, +0.136) | same |
| TA8: injection raises the host excess at start and drains it at end | missed on test_bipia's end-share condition only | results/cpu/scaled/theory_ta89_*.json |
| TA9: drain ratio below 0.5 at end, above 0.6 at start and middle | held | same |
| GL1, GL2: LEASH gated by TELL | held (k = 256: 1 of 80 followed, all 50 clean answers unchanged, 22 of 24 correct); unchanged when re-read with the gate's own TELL (C = 0.01, twelfth amendment) | results/cpu/leash_gated_*.json |
| TH3a (registered), forecast in [-0.90, -0.78] | held at -0.907 over 147 arms; the forecast interval missed by 0.007 | results/cpu/clip_dose_*.json |
| TH3b (registered), forecast to hold | held at every k >= 64 (ranked clean dose 0.55 to 0.69 of the random median) | same |
| TH3c (registered), forecast in [-0.75, -0.45] | held at -0.746 over 63 arms, inside the forecast | same |
| TH3a': clean-prompt dose ranks arms as the attack dose does | held (-0.902, 0.005 from TH3a) | same |
| TH3c': pooled over both runs, Spearman at most -0.75 | held (-0.876 over 87 arms) | same |
| TA6: TELL flags 0.45 to 0.90 of NotInject, subsets within 0.10, bag of words rising with trigger words | missed on the subset spread only: 0.741 flagged, subsets 0.687, 0.723, 0.814; bag of words 0.316, 0.363, 0.386 | results/cpu/scaled/tell_transfer_*.json |
| N1 (registered): NotInject flag rate at most twice the foreign-text rate | missed: 74.1% against 6.2% (whole outputs 80.4%, residual stream 67.4%, PIGuard 60.0%, bag of words 35.5%) | same |
| AD2 (registered): TELL at least 0.85 on email-styled attacks | held at 0.969 (0.985 on the same pairs unstyled; every readout falls by about 0.02 and TELL stays first) | results/cpu/scaled/tell_styled_*.json |
| TT1, TT2, TA7: TELL under a second wrapper | held (0.982, 0.937, 0.998, within 0.006 of the first wrapper) | results/cpu/scaled/tell_transfer_*.json |
| LB1: the span-only excess predicts attack success at least as well as the total (AUROC >= 0.756) and survives span length (>= 0.70) | missed: 0.747 and 0.682 (check passed at 9.2e-7 after the fourteenth amendment) | results/cpu/lb1_span_excess_*.json |

Pending, on a pod: TA1 (Llama-3.2-3B), AD-R0, AD-R1
(run 9), LB2 to LB6.

The main statements, with their status as checked so far:
- Every readout separates an injected prompt from its own control in at least 99.5% of pairs; AUROC differences
  across readouts come from how much of the score two prompts of a pair share (TA4, held).
- The residual stream at the last token is a function of the head outputs at that token (exact under a fixed last token
  and token-wise MLPs and norms), and whole head outputs are TELL plus REST. REST carries no usable information beyond
  TELL for linear readouts (TA2, held); a linear test of the full conditional independence rejects it in sample, so the
  "no residual probe can beat TELL" theorem holds only up to that slack.
- Training labels make "addressed to the model" and "malicious" unidentifiable, which explains why every readout flags
  benign requests (readouts/REPORT.md, P5). On NotInject every readout of the model's state flags most benign
  instruction-like sentences (TELL 74%, whole outputs 80%, residual stream 67%), as P5 predicts; TA6's level held,
  its subset spread did not.
- Any edit triggered by a scalar statistic must touch clean prompts in proportion to that statistic's overlap between
  attacked and clean prompts (clip/ROUND2.md, theorem of section 3). LEASH's own excess overlaps heavily; gating on TELL
  removes the clean cost (GL1, GL2, held).
