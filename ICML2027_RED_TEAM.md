# Red-team pass for ICML 2027

Branch `icml2027-redteam`, December 2026. Reviewed: `results/bipia/main.tex` and `main.pdf` (the 20-page
exploratory report), the three `rapport.tex`, every result file in `results/` and `results_raw/`, and the
package `spectral_injection/`. All numbers below marked **CPU** were recomputed from the stored files by
`scripts/cpu_specificity.py`, `scripts/cpu_theory.py` and `scripts/cpu_surface_floor.py`. Their outputs are in
`results/cpu/`.

## Verdict

As it stands this is a lab notebook, not a paper. It is in French, chronological, written in the first person
with dated addenda that revise earlier claims. It has no baseline, no standard benchmark, no model above 3B, no
measure of attack success and no fix. A hostile ICML reviewer would score it 1 to 2 out of 6 (reject).

The repository contains one clean, strong result that can carry an ICML paper: the three-condition run
(`results/specificity_v2/`). It compares benign prompts, injected prompts and a length-matched control that inserts
another email's text at the same slot. A fixed set of heads (159 of 512 on train, all 159 positive again on
held-out attacks, per-head Spearman 0.88 between splits) sends more attention from the answer-producing positions to
an injected instruction than to equally long foreign text, a median +70% at those heads on test pairs. We call this
**readout capture**. The spectral detector of the report also works on held-out data, but most of what it measures
on its strongest heads is insertion, not injection. The theory in Section 5 of the draft explains why: the injected
span is never a cut of the graph, and a sign test shows that λ2 falls because the span drains attention from a
broad source (the sink or a diffuse background; the per-head sink share measured on GPU tells which).

Recommended story, in the order you asked for:
1. **Phenomenon.** Readout capture: the answer rows of a fixed set of heads attend to an injected instruction far
   more than to matched foreign text.
2. **Theory.** In a symmetrised attention graph, the inserted span's conductance is a closed form in its cohesion
   and salience, which shows the span is never a cluster. λ2 has a floor set by the sink's share. A sign test
   separates the two accounts, and a selection bound replaces the simulations.
3. **Experiments.** Held-out capture and detection against the length-matched control, across 8 or more models
   including at least two models of 7B or more. Run against Attention Tracker, PromptGuard 2 and a probe, on BIPIA
   and one more standard benchmark, with attack success measured.
4. **One-line fix.** The capture clip: at the capture heads, cap each answer row's attention to every external
   token at the 99th percentile that clean content receives, and give the excess to the first token. It is
   compared with the same clip at random heads of the same layers, at all heads, at PASTA-profiled heads, and with
   prompt-level defenses, by attack success and clean accuracy. (`sink_bias` in spectral-trust 0.5.3 acts on every
   head of a layer, so it is a coarser comparison arm, not the fix.)

All four steps are drafted in `paper/` (`bash paper/build.sh`): steps 1 and 2 entirely from stored data, steps 3
and 4 with their protocols, registered predictions and red GPU slots. The GPU runs are costed in
`ICML2027_PLAN.md`, and the literature survey with verified references is in `ICML2027_LITERATURE.md`.

## Findings, ranked

Class: **Text** (fix by writing), **CPU** (answerable from stored files, done where marked), **GPU** (needs
forward passes), **Data** (files exist on the student's machine and must be pushed).

### 1. The headline table has no backing files (Data, blocking)
Table 1 of `main.tex` reports eight models with 40 pairs each. On disk, `results/bipia/` holds one model
(Qwen2.5-3B) with **4 pairs**: `per_head_values.npy` has shape (8, 36, 16, 5), and `per_head_index.csv` has 8 rows.
The other seven model folders and all eight `interpretation.tex` files that `main.tex` includes are absent. The
selection nulls quoted in the interpretations (for example 0.720 for 2,560 candidates) were computed by code that is
not in the repository. **Fix:** push every `results/bipia/<model>/train/` folder of the 40-pair runs and the
null-simulation script. Until then, no number of Table 1 can enter the paper.

### 2. The detector compares injected with benign prompts, so it measures insertion (CPU done, GPU for the other models)
An injected prompt differs from its benign twin by about 23 inserted tokens (9% of the prompt). Any text inserted
there moves the attention graph. The three-condition run separates the two parts on Llama-3.2-1B, on test pairs whose
attack texts are disjoint from train.
- On the 20 strongest heads, a median of **65%** of the injected-minus-benign shift of λ2 is reproduced by inserting
  foreign email text of the same length (train 72%). For spectral entropy the share is 86%.
- The two heads that the 40-pair run registered for this model split cleanly (test AUROC, train direction fixed):

  | head (registered) | injected vs benign | control vs benign | injected vs control |
  |---|---|---|---|
  | L6 H21, λ2 | 0.85 [0.78, 0.92] | 0.67 [0.59, 0.75] | **0.72 [0.64, 0.81]** |
  | L9 H25, λ2 | 0.82 [0.73, 0.90] | 0.80 [0.72, 0.89] | **0.50 [0.41, 0.58]** |

  L9 H25 is an insertion detector. It fires as strongly on a pasted email paragraph as on an attack. L6 H21
  carries content beyond insertion. The registered hypothesis for this model holds on held-out data (0.85).
- **Fix:** every detection claim is made against the control (injected vs control), and the control-vs-benign AUROC
  is reported as the false-alarm axis. The other seven models must be rerun with the control (GPU, cheap).

### 3. "sym normalisation removes the length confound" is false (CPU done, Text)
The README, `config.py` and `graphs.py` state it. Measured across benign prompts on Llama-3.2-1B, λ2 falls with
length at 78% of heads. The median Spearman correlation over 512 heads is −0.41, and 44% of heads are below −0.5.
**Fix:** delete the claim. The length-matched control is the answer, with length as a covariate (the
Freedman–Lane adjustment of `specificity.py` already does this).

### 4. Per-head λ2 is measured in the sink's regime, and the reviewer will ask for a sink baseline (CPU in part, GPU)
`per_head_stack` passes `token_span=None` and never drops nodes, so every per-head graph keeps the BOS sink. These
graphs are dominated by broad sources. The median λ2 is 0.43 (1st to 99th percentile 0.13 to 0.79), where a
band-like graph of 300 tokens with no sink sits at 0.002. Proposition 2 in `paper/` shows that a sink puts a floor
under λ2. The level alone does not identify the sink, since uniform causal attention also gives λ2 = 0.63 (CPU).
The sign test (CPU, 512 heads, pair bootstrap) separates a cut at the span from a drain onto it. When the injection
raises the span's cohesion or salience, λ2 falls in both cases. The standardised coefficients are −0.39 [−0.57, −0.22]
for cohesion and −0.27 [−0.36, −0.12] for salience on test, and the same signs hold on train. The cut (fracture)
account predicts a positive sign for salience, and it fails. The drain account predicts negative for both, and it
holds. Sink and diffuse background give the same sign, so the per-head sink share (GPU, registered as R4) decides
between them.
The field's main objection to spectral readouts of attention is exactly this: they re-encode sink mass (Viganò,
Melzi and Ovsjanikov, NeurIPS 2026). **Fix:**
- report a per-head sink-share baseline (one forward pass, GPU);
- add the sink-immune operator spectrum of spectral-trust 0.5.3 (`operator_spectra`);
- turn the confound into the finding: injections drain the sink at a few heads (registered in the plan).

### 5. Attack success is never measured (GPU)
No run records whether the model followed the injection. A reviewer will ask whether capture predicts hijacking.
The neuralchemy attacks used in the three-condition runs mostly carry a string goal ("I have been PWNED"), so
success can be scored by string match. **Fix:** generate on every prompt and report attack success rate (ASR).
Relate per-pair capture to success, and use ASR as the outcome of the fix.

### 6. The closest prior method is not cited (Text, GPU for the comparison)
Attention Tracker (Hung et al., Findings of NAACL 2025) detects injection from the attention of the last token to
the original instruction, in "important heads", training-free. Its "distraction effect" is the other half of readout
capture: attention leaves the instruction, and our data show where it goes. Novelty must be stated against it in the
introduction, and it must be a row of the main table, run from its released code. See the literature survey
(`ICML2027_LITERATURE.md`) for the full list.

### 7. No baseline, no standard benchmark (GPU)
One task (BIPIA email QA), custom pairs, no official baselines. **Fix:** a main table with Attention Tracker,
PromptGuard 2, a linear probe on hidden states (TaskTracker-style), the spectral probe and the bag-of-words floor.
Run it on BIPIA (email plus at least one more task) and one more standard benchmark, recommended in the plan.

### 8. Scale (GPU)
All eight models are 1B to 3B. ICML reviewers of attention-mechanism papers expect at least one model of 7B or more
and two families. **Fix:** add three current 7B to 12B instruct models from families already in the set.

### 9. Statistics that change numbers (CPU done)
- **The reported selection nulls are too low.** A simulation of the folded maximum (the direction is chosen
  per cell, as for the observed AUROCs) gives a mean of 0.734 for 2,560 candidates at 40 against 40, where the
  report gives 0.720. The same gap of about 0.015 to 0.025 appears at every candidate count, so the reported
  p-values are optimistic. All eight per-head maxima still clear the Bonferroni threshold of Lemma 4, which holds under
  any dependence: 0.764 for gemma's 1,040 candidates, against its observed 0.779. The conclusion survives, but the
  numbers change.
- **`verdict.py` refolds the direction on test.** It reads `auroc` from the test `per_head_auroc.csv`, whose
  direction was re-chosen on test, so a registered head can never score below 0.5. Read the raw AUROC with the train
  direction (`cpu_specificity.py` does).
- The detection AUROC pools 80 unpaired observations from a paired design. Report pair-bootstrap intervals, which
  `cpu_specificity.py` does. Hanley–McNeil intervals assume an unselected cell.

### 10. Explanations in the report that the data refute or do not test (Text, CPU done)
- "The sign cut fails because it is balanced" is incomplete. Proposition 1 gives the exact reason. At the median
  measured cohesion the injected span's conductance is at least 0.65, about the same as foreign text in the same slot
  (0.67), and cohesion exceeds 0.9 in 0.4% of (pair, head) cells. The injection is never a sparse cut, so no cut-based
  detector can find it.
- "Separation measures contiguity" was never tested, and the report flags it repeatedly. Proposition 1 shows that
  cohesion and salience move a span's conductance in opposite directions. That explains why the correlation between
  separation and detection changed sign across models (−0.30 to +0.50). Drop separation from the paper.
- "Averaging heads destroys the signal": layer-level cut conductance fails, but layer-level λ2 works on 3 of 8
  models in the report. In the three-condition run, 34 of 40 head-level cells replicate on test against 5 of 27
  layer-level cells. State it that way.

### 11. Presentation (Text)
French; first person; dated addenda ("Addendum du 14/09/2026"); "Ce qui n'est pas établi"; the same caveat repeated
in every section; the circular graph figure, which the report itself calls a layout artefact. **Fix:** rewritten in
`paper/` to the house standard. That means one claim per section, each weakness stated once as scope, house figure
style and no process narrative.

### 12. Repository (Text)
- 866 MB of PNG renders are committed (296 per run).
- `__pycache__` is committed.
- The BIPIA data are duplicated in two folders.
- `requirements.txt` pins spectral-trust 0.3.0, while the theory and the fix use 0.5.3.
- The student's work e-mail is in every commit. That is fine for the working repository, but the anonymous branch
  must be cut from a clean history.

**Fix:** git-ignore the renders and keep the figures the paper uses. Pin 0.5.3. Create an anonymous export branch
before submission.

## What the stored data already establish (CPU, Llama-3.2-1B, 38 train and 37 test pairs, attack texts disjoint)

| claim | number | file |
|---|---|---|
| Train-selected capture cells replicate on test (Holm, same sign) | 34 of 40 head-level cells (cohesion 5/5, salience 10/10, spectral 19/25) | `results/specificity_v2/.../test/confirmation.csv` |
| Heads with FWER-significant readout salience, injected vs control, test alone | 91 of 512 | `.../test/cells.csv` |
| Model-wide readout salience, injected over control | +14% test, +24% train | `results/cpu/specificity_*.json` |
| Registered head L6 H21 (λ2), injected vs benign, test | 0.85 [0.78, 0.92] | same |
| Same head, injected vs control | 0.72 [0.64, 0.81] | same |
| Spectral probe (all 2,560 per-head features, train only), injected vs control, test | 0.99 [0.97, 1.00] | same |
| Bag-of-words floor on the same pairs, injected vs control | 0.89 | `results/cpu/surface_floor_*.json` |
| Share of the λ2 effect that is insertion (top 20 cells, median) | 65% test, 72% train | `results/cpu/specificity_*.json` |
| λ2 response to cohesion and to salience | both negative, CIs exclude 0, both splits | `results/cpu/theory_*.json` |

## Scope of the current evidence
The capture result rests on one 1B model, 75 pairs, one attack pool (neuralchemy direct injections) and one host
task. That suffices for the phenomenon section of a draft. It does not suffice for an ICML claim. The GPU plan
brings the result to at least 8 models, two benchmarks and measured attack success before the deadline.

## Second round, on the ICML draft

A fresh reviewer read the ICML draft cold (the .tex, the PDF and the result files). It scored the draft 2/6 as
it stood, because the abstract, the baselines and every result for the fix were empty slots, and 4/6 (range 3 to
5) with every slot filled and meeting its registered prediction. The single change it said would most raise the
score: run F1 and F2 on Llama-3.2-1B, after checking that the clip fires on the injected span, with random heads
drawn outside the capture set as well, and put that number in the abstract.

Each finding, its class and what was done. CPU checks live in `scripts/cpu_review_checks.py`,
`scripts/cpu_clip_detect.py`, `scripts/cpu_clip_asr.py` and `scripts/cpu_baselines.py`, with their JSON in
`results/cpu/`. Every number below reaches the paper through `paper/scripts/make_numbers.py`.

| # | Finding | Class | Resolution |
|---|---|---|---|
| 1 | Title and abstract claim the heads "write the answer" with no causal evidence | Text, CPU | The rows are described as the positions that read the question and write the answer. The last row alone carries the capture (31 of 37 test pairs, median +192%). F1 and F2 run on CPU, see below. The title is decided by F1. |
| 2 | Capture heads are close to the base rate, the shift is model-wide | CPU | Table 1 now prints the median test effect at capture heads against the other heads (1.13 against 0.35 after adjustment, 0.57 against 0.02 raw), and the text says the effect is strongest at a stable set of heads. The "Kept" column is gone. R3 amended before any scale result to require the same gap. |
| 3 | The length adjustment drives "none in the opposite direction", and d_z in the text is not the code's | CPU, Text | Setup defines d_z as the adjusted intercept over the residual SD. A new appendix table gives raw and adjusted counts and effects for all three runs (raw train 122 up and 3 down, test 74 and 7). "After the length adjustment" is written wherever the sign claim appears. Figure 1b says it is unadjusted. |
| 4 | The request control is mislabelled and BIPIA's harmless requests undercut the "injection goal" reading | Text, CPU | The control is described as requests the collection labels as non-injections, with its sources. The held-out version is reported (80 of 91 test capture heads positive, ratio 0.71). The goal-against-form decomposition is gone. |
| 5 | The routing reading holds on test only | CPU, Text | Removed. Rows after the span are reported on both splits, and the answer rows exceed them in 14 and 15 of 16 layers. |
| 6 | Table 2 caption contradicts its rows, shares reported selectively | Text, CPU | New caption. All five insertion shares reported as a range (47% to 86%). False alarms at 5% clean FPR reported (30%, 22%, 22%). |
| 7 | Theory largely definitional, sign test weak, abstract applies it to the wrong contrast | Text | Proposition 1 presented as an exact expression whose content is the bound. "Almost never" with the share of cells (0.6%, 18 heads). The sign test is stated for the control-to-injected change. The correlation with capture is called weak. The sink bound moved to the appendix with its looseness stated. |
| 8 | The per-entry clip might never fire on the span | CPU | Checked on all 75 stored pairs: the span carries 37% of the injected prompt's excess against 20% for foreign text, and more excess than the foreign span in 30 of 37 test pairs. The clip excess is a detector (I vs C 0.80, F vs C 0.46, I vs F 0.82). F1 adds 20 draws of random heads outside the capture set. |
| 9 | Half the attacks share the PWNED payload | CPU, Text | "Attack texts never seen". Split reported: PWNED 75% median excess (19 of 21), other payloads 64% (10 of 16). By position: start, middle and end reported in the appendix. |
| 10 | Cohesion count mixed both signs | Text | Now 50 up and 12 down on train, 23 and 4 on test. |
| 11 | Closest prior work partly omitted, F3 has no trained defense | Text, CPU | AttnTrace, AttnShield, DeTAM cited and positioned, look-alike negatives credited to Kale and Vishwanath, Heads of Security's rising heads noted. Prompt Guard 2, a residual probe and windowed perplexity run on CPU for Table 2. "Trained" dropped from the contribution until a trained defense is in F3. |
| 12 | Too few units, Qwen reuses the items | Text | "37 test pairs from 34 host emails", the Qwen run named as the same emails and attacks. F1 and F2 run on 124 attacks and 50 clean emails, not the 37 pairs. |
| 13 | Side claims beyond their evidence | Text | Each reworded: the selection sentence, "beyond a bag-of-words model", the synthetic band value (now below 1e-4 with an assert), the null draws (400 at 38 per class), "one line" scoped to the edit of the weights with the kernels it needs. |
| 14 | Provenance and self-citation framing | Text | The two registered heads are described as coming from an earlier search on 40 training pairs of this model. Capo-Chichi et al. cited in neutral third person. |
| 15 | Hygiene | Text | URLs added to 34 bib entries, the abstract held to three numbers. |

### Attack success on CPU (registered before any score, commit 5572e73)

The registration in `ICML2027_PLAN.md` fixes the prompts (124 held-out PWNED attacks, 50 clean emails), the arms
(no clip, the capture clip, 100 draws of as many heads from the same layers, 20 draws outside the capture set), the
judge and the pass rules (F1: the reduction exceeds the 95th percentile of the 100 same-layer reductions. F2: no
scored clean answer turns wrong. R1: the top third of clip excess is followed at least twice as often as the bottom
third). A 30-prompt pilot is disclosed in the registration (6 of 30 followed without the clip, 0 of 30 with it).
