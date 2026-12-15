# Related-work and baseline survey: attention-level analysis of prompt injection (ICML 2027)

Compiled 2026-12-15. Every entry below was checked against its arXiv abstract page, its proceedings or venue page, or its GitHub/Hugging Face card, unless it is listed in Section 7 ("Unverified"). Where a number comes from my own averaging of a paper's table, I say so. "Code" means a repository that the paper or its official page names. "None found" means no repository was linked from the arXiv page or the parts of the paper I read.

---

## 0. Bottom line

1. **The highest pre-emption risk is your group's own workshop paper.** *Spectral Guardrails: Detecting Prompt Injection via Attention Graph Fracture in Large Language Models* (Capo-Chichi, Amari, Noël; ICML 2026 Mechanistic Interpretability Workshop poster, OpenReview `D3R4nLlOT7`, no arXiv). It already uses the Fiedler value (algebraic connectivity) of per-layer attention graphs to detect prompt injection, across 7 models of 1.1B to 14B parameters. It also claims a proof that "a successful injection must collapse the algebraic connectivity of the attention graph". The ICML 2027 paper must cite it in the third person, and the Cheeger-based theory must visibly go beyond that claim. Check that the workshop was non-archival. What the workshop paper does **not** have, and so what separates the new paper from it:
   - direct (user-turn) injection on lexically easy benchmarks (xTRam1/safe-guard, jackhhao/jailbreak, deepset), not indirect injection in data;
   - supervised classifiers (LMM-LR and LMM-GBT over layer-wise features), not a label-free score;
   - no length-matched insertion control;
   - no held-out attack categories;
   - no cohesion or salience mechanism;
   - no mitigation.
2. **No external paper found does label-free spectral or graph analysis of attention for injection detection.** The other spectral-attention papers target hallucination or reasoning: LapEigvals, LLM-Check, Viganò et al., TOHA, and Noël's GSP and Geometry of Reason papers.
3. **No paper found uses a length-matched, position-matched foreign-text insertion control for prompt injection.** The closest ideas are:
   - Kale & Vishwanath (arXiv 2610.18408, Oct 2026) add "harmless look-alike" matched negatives to probe training. They also show that conversation position and text length *alone* reach 0.91–0.98 AUROC on standard probe evaluations, which is a strong argument for your control.
   - Attention Tracker uses LLM-generated random sentences only to select heads, not as a control.
4. **The planned one-line fix has close relatives that reviewers will name.**
   - **PASTA** (ICLR 2024) rescales attention to non-emphasised tokens in a few selected heads. Rescaling by α is equivalent to adding log α to those logits, so "bias the logits of a few heads away from the data span" *is* PASTA with the data span left unemphasised.
   - **InstABoost** (arXiv 2506.13734; listed at ICLR 2026) adds a constant logit bias on instruction tokens in all heads, and comes with a competing-rules theory.
   - **Heads of Security / TrustAttention** (Oct 2026) learns per-head log-sigmoid logit gates that separate trusted from untrusted tokens, trained with DPO. It reports ASR 99%→1% on Llama-3.3-70B and releases code.
   - **V-Steer** (COLM 2026) edits value vectors on heads selected by direct logit attribution.

   The novelty has to come from *which* heads (capture heads selected by cohesion and salience, without labels) and *why* (conductance theory), shown in an ablation against all-head, random-head and PASTA-selected heads.
5. **Theory risk.** *Self-Attention as Transport: Limits of Symmetric Spectral Diagnostics* (Dahlem, Maniloff, Misiura; arXiv 2605.04893) proves that transpose-invariant spectral diagnostics are "orientation-blind". It does a bipartite-Cheeger analysis of attention and names LapEigvals and LLM-Check as examples. A symmetrised normalised Laplacian λ₂ falls squarely under that critique. Cite it, and say what symmetrisation loses: readout salience is directional and must come from the unsymmetrised matrix. In addition:
   - **SinkProbe** (ICML 2026) shows that earlier attention-based detectors depend mathematically on sink scores.
   - **Viganò et al.** (NeurIPS 2026) show that Euclidean attention spectra are biased by sinks.

   Reviewers will ask for a sink-removed or sink-controlled λ₂.

---

## 1. Closest prior work and novelty check

### 1.1 Attention-based detection of prompt injection

**Attention Tracker: Detecting Prompt Injection Attacks in LLMs** (`hung2025attention`). The most-cited baseline in this line.
- **Bibliographic:** Kuo-Han Hung, Ching-Yun Ko, Ambrish Rawat, I-Hsin Chung, Winston H. Hsu, Pin-Yu Chen. Findings of NAACL 2025, pp. 2309–2322. arXiv 2411.00348.
- **Establishes:** the "distraction effect". In a few "important heads", the last token's attention moves from the instruction to the injected text. Summing that attention gives a training-free detector.
- **Does not supply:**
  - injection inside long data, or answer-position readout;
  - within-span cohesion;
  - a length-matched control (clean data is the only reference);
  - a spectral or graph view;
  - mitigation.

  Head selection uses about 30 GPT-4-generated "Say {word}" prompts plus a naive "ignore previous" attack, so it needs a small labelled set.
- **Code:** github.com/khhung-906/Attention-Tracker (CC BY-NC 4.0). Demo: huggingface.co/spaces/TrustSafeAI/Attention-Tracker.
- **Models:** Qwen2-1.5B-Instruct, Phi-3-mini-4k, Mistral-7B-v0.3, Llama-3-8B-Instruct, Gemma-2-9b-it.
- **Benchmarks:** Open-Prompt-Injection (2,000 test queries) and the deepset test split.
- **Headline:** AUROC about 1.00 on OPI and 0.97–0.99 on deepset, up to +3.1% (OPI) and +10.0% (deepset) over the best baseline.
- **Known failures:**
  - near-chance on AgentDojo's long tool outputs (Kawasaki & Lee 2026);
  - average FPR 0.328 and FNR 0.553 across PIShield's long-context suite (Zou et al.).

**Spectral Guardrails: Detecting Prompt Injection via Attention Graph Fracture in Large Language Models** (`capochichi2026spectral`). **Pre-emption flag (own prior work).**
- **Bibliographic:** Charly Ken Capo-Chichi, Ghanem Amari, Valentin Noël. ICML 2026 Workshop on Mechanistic Interpretability (poster). OpenReview D3R4nLlOT7. No arXiv.
- **Establishes:** per-layer Fiedler value and "fracture shape" features of attention graphs detect injection with supervised probes. ROC-AUC is 0.90–0.99 on 7 models (1.1B–14B, including GQA). On deepset it scores 0.965 against 0.951 for TF-IDF, and it beats DeBERTa-v3 on 2 of 3 benchmarks. It claims a proof that a successful injection collapses algebraic connectivity.
- **Does not supply:**
  - indirect injection or BIPIA;
  - a label-free score;
  - a length-matched control;
  - held-out categories;
  - Cheeger or conductance theory linking the score to mechanism;
  - mitigation;
  - adaptive attacks (listed as a limitation).
- **Code:** none listed.

**Attention is All You Need to Defend Against Indirect Prompt Injection Attacks in LLMs** ("Rennervate", `zhong2026attention`).
- **Bibliographic:** Yinan Zhong, Qianhao Miao, Yanjiao Chen, Jiangyi Deng, Yushi Cheng, Wenyuan Xu. NDSS 2026. arXiv 2512.08417.
- **Establishes:** a token-level injected-span detector, followed by a sanitiser that removes the flagged tokens. Its input is the attention from the first 32 response tokens to every input token, across all layers and heads, with a two-step attentive pooling over response tokens and heads. This is the closest existing analogue of your "readout salience".
- **Does not supply:**
  - it is fully supervised on token-level span labels;
  - no length-matched control (the benign examples are clean, uninjected data);
  - no cohesion, spectral or theory component;
  - no BIPIA evaluation.
- **Code:** github.com/zjuynzhong/ynzhong_Rennervate_NDSS26, per the paper's footnote. The FIPI dataset is "to be open-sourced".
- **Models:** ChatGLM-6B, Dolly-7B, Falcon-7B, Llama-2-7B, Llama-3-8B.
- **Data:** FIPI, built from SEP (100k injected and 10k benign examples), plus 5 OPI-style task pairs.
- **Headline:** detection accuracy 97.9–99.6% on FIPI. ASR after sanitisation is 0–0.20%. It beats 15 baselines, including Attention Tracker, TaskTracker, PromptGuard, ProtectAI, KAD, Spotlighting and StruQ.

Shorter entries, all verified:

| Work | Bibliographic | Establishes | Missing relative to us | Code | Models / data / headline |
|---|---|---|---|---|---|
| **Attention-based Classification for Indirect Prompt Injection** (`kawasaki2026attention`) | Amelia Kawasaki, Stefan Lee. CAMLIS 2026. arXiv 2610.28988 | Attention Tracker's dataset-agnostic claim fails on AgentDojo (near chance, because long structured tool outputs break its assumptions). AttnDA, a Fisher LDA over per-head focus scores, does better. Modelling inter-head covariance hurts transfer. | Supervised; no spectral view, control or mitigation | None found | 4 benchmarks, cross-dataset. Abstract gives no numbers |
| **AlignSentinel: Alignment-Aware Detection of Prompt Injection Attacks** (`jia2026alignsentinel`) | Yuqi Jia, Ruiqi Wang, Xilong Wang, Chong Xiang, Neil Gong. arXiv 2602.13597 (Feb 2026) | Three-class classifier on attention-map features: misaligned instruction, aligned instruction, or no instruction. Comes with a new benchmark. | Supervised; no control or mechanism | None found | Abstract gives no numbers |
| **BASIS: Breach-Aware Selective Prompt Injection Shielding with Prefill Attention Probes** (`qin2026basis`) | Laiqiao Qin, Tianqing Zhu, Longxiang Gao, Wanlei Zhou. arXiv 2608.08027 (Aug 2026) | Sparse linear probes on an "Attention Competition Ratio", with an existence probe and a breach probe, to cut over-refusal | Supervised; no control or mechanism | None found | 4 tasks, 6 open LLMs. Near-perfect existence detection |
| **RAP-ID: Mechanistic Prompt Injection Detection via Impostor Behavior Analysis** | Yang, Peng, He, Yu, Wu, Shi. Findings of ACL 2026, pp. 15008–15019. Author first names not retrieved, so no BibTeX entry | Train-free score from one forward pass. Combines Directive Likeness, Counterfactual Gain (attention pulled away from the system prompt) and Policy Conflict | No spectral view, control or mitigation | Not checked | Abstract reports "competitive" results |
| **Are You Reading the Right Thing? Rethinking Internal Signals for Prompt-Injection Detection** (`gupta2026reading`) | Sarthak Gupta, Priyanka Tembey. arXiv 2610.19452 (Oct 2026) | Compares five representation-reading detectors. Attention Tracker is the most consistent detector of *successful* injections. Results depend strongly on the prompt template. | Evaluation-only paper | Data: anonymous.4open.science/r/paper-evaluation-data-7877 | Qwen3.6-35B-A3B and Gemma-4-26B-A4B-it. Attention Tracker AUROC 0.949 and 0.887 |
| **Prompt-Injection Probes Learn the Conversation, Not Just the Injection** (`kale2026probes`) | Kaan Kale, Sriram Vishwanath. arXiv 2610.18408 (Oct 2026) | Conversation position and text length alone reach 0.91–0.98 AUROC. Probes flag 92–98% of look-alikes. Matched negatives cut those false alarms to 3–16%. | Probes rather than attention; no mechanism. **Closest to the logic of your length-matched control.** | None found | 6 open models |
| **AttnShield: Detecting Prompt-Injection Attacks on Private LLM Inference** (`li2026attnshield`) | Songze Li, Yijun Yu, Hao Guo, Man Ho Au. arXiv 2612.19208 (Dec 2026) | Attention-feature detector run under multi-party computation | Systems paper | None found | 96.67% accuracy with 13 layers |
| **AttnTrace: Contextual Attribution of Prompt Injection and Knowledge Corruption** (`wang2026attntrace`) | Yanting Wang, Runpeng Geng, Ying Chen, Jinyuan Jia. IEEE S&P 2026. arXiv 2508.03793 | Attention-weight traceback of the context passages that drive an output. Improves long-context injection detection. | Attribution rather than detection; no control | github.com/Wang-Yanting/AttnTrace | Abstract gives no numbers |

### 1.2 Attention- and head-level mitigation (relevant to the one-line fix)

| Work | Bibliographic | Mechanism | Relation to our fix | Code | Headline |
|---|---|---|---|---|---|
| **Heads of Security: Learned Attention Gates Improve Prompt Injection Robustness** (`shilov2026heads`) | Igor Shilov, Xiaoxue Yang, Alexander Panfilov, Evgenii Kortukov, Matthieu Meeus, Peter Romov, Wojciech Samek, Jonas Geiping, Yves-Alexandre de Montjoye. arXiv 2610.37657 (27 Oct 2026). Workshop version: *Separating instructions from data as an attention problem* ("TrustAttention"), NeurIPS 2026 Foundations of LM Security workshop | A per-head bias of log σ(g) on pre-softmax logits, indexed by (query channel, key channel) over trusted, untrusted and template channels. Applied to **all** heads (46,080 scalars on 70B) and trained with DPO (the SecAlign++ recipe). Most heads move attention away from untrusted text ("red"); a minority move toward it ("blue"). | **Closest to the fix.** It is trained and uses all heads. Its blue/red head analysis overlaps with our "capture heads". | github.com/imperial-aisp/heads_of_security; HF imperial-cpg/heads-of-security | Llama-3.3-70B and GPT-OSS-20B. RL-Hammer ASR 99%→1% and 97%→10%. AgentDojo ASR 23.1%→0.9% |
| **Tell Your Model Where to Attend: Post-hoc Attention Steering for LLMs** ("PASTA", `zhang2024pasta`) | Qingru Zhang, Chandan Singh, Liyuan Liu, Xiaodong Liu, Bin Yu, Jianfeng Gao, Tuo Zhao. ICLR 2024. arXiv 2311.02262 | Down-scales attention to non-highlighted tokens in a small set of profiled heads | **Same functional form as the fix.** Never evaluated as an injection defense. | github.com/QingruZhang/PASTA | Instruction-following tasks only |
| **Instruction Following by (Principled) Boosting Attention of LLMs** ("InstABoost", `guardieiro2025instruction`) | Vitoria Guardieiro, Avishree Khare, Adam Stein, Eric Wong. arXiv 2506.13734 (an ICLR 2026 listing exists) | Constant logit bias on instruction tokens in all layers and heads. Theory casts instruction rules and context rules as competitors. | Training-free, but all heads and no injection evaluation. Its theory is a neighbour of your Cheeger argument. | BrachioLab GitHub, per search; not linked on the arXiv page | 15 steering tasks |
| **Spotlight Your Instructions: Instruction-following with Dynamic Attention Steering** (`venkateswaran2025spotlight`) | Praveen Venkateswaran, Danish Contractor. arXiv 2505.12025 | Dynamic attention bias toward emphasised spans | No injection evaluation | None found | n/a |
| **Steering Instruction Hierarchies at Inference Time** ("V-Steer", `zeng2026steering`) | Siqi Zeng, Sewoong Lee, Han Zhao, Julia Hockenmaier. COLM 2026. arXiv 2607.26228 | Edits value vectors on heads chosen by direct logit attribution: boosts privileged spans and suppresses conflicting ones | Training-free and head-selected. It targets role conflict rather than injection detection. | github.com/cindy2000sh/v-steer | Primary-constraint accuracy <18%→92% (7B–70B) |
| **Origin Is All You Need: Provenance-Aware Transformers for Structural Trust-Boundary Separation** (`zhang2026origin`) | Yuxuan Zhang, Jeff Huang, Guofei Gu. arXiv 2609.21088 | Origin embeddings plus a learnable origin attention bias, with two-stage fine-tuning | Trained | None found | Abstract gives no numbers |
| **ICON: Indirect Prompt Injection Defense for Agents based on Inference-Time Correction** (`wang2026icon`) | Che Wang, Fuyao Zhang, Jiaming Zhang, Ziqi Zhang, Yinghui Wang, Longtao Huang, Jianbo Gao, Zhong Chen, Wei Yang Bryan Lim. arXiv 2602.20708 | A latent probe detects "over-focusing"; a rectifier then steers attention away | Supervised probe plus steering | None found | 0.4% ASR, more than 50% utility gain |
| **CachePrune: Teaching LLMs What Not to Follow via KV-Cache Editing** (v1 title: "Neural-Based Attribution Defense Against Indirect Prompt Injection Attacks", `wang2026cacheprune`) | Rui Wang, Junda Wu, Yu Xia, Tong Yu, Ruiyi Zhang, Ryan Rossi, Subrata Mitra, Lina Yao, Julian McAuley. ACL 2026. arXiv 2504.21228 | Prunes about 0.5% of instruction-following neurons in the context's KV cache. Pruning concentrates in key neurons, which the authors read as changed attention. | Attribution-trained; neurons rather than heads | None found | Llama-3-8B ASR: SQuAD 27.9→7.4, HotpotQA 69.0→15.2. Also Mistral-7B and Phi-3.5 |
| **Instructional Segment Embedding: Improving LLM Safety with Instruction Hierarchy** ("ISE", `wu2025ise`) | Tong Wu, Shujian Zhang, Kaiqiang Song, Silei Xu, Sanqiang Zhao, Ravi Agrawal, Sathish Reddy Indurthi, Chong Xiang, Prateek Mittal, Wenxuan Zhou. ICLR 2025. arXiv 2410.09102 | Learned segment-type embeddings | Requires training | None found | Robust accuracy +15.75% (Structured Query), +18.68% (Instruction Hierarchy) |
| **ASIDE: Architectural Separation of Instructions and Data in Language Models** (`zverev2026aside`) | Egor Zverev, Evgenii Kortukov, Alexander Panfilov, Alexandra Volkova, Soroush Tabesh, Sebastian Lapuschkin, Wojciech Samek, Christoph H. Lampert. ICLR 2026. arXiv 2503.10566 | Orthogonal rotation of data-token embeddings, then instruction tuning | Requires training | github.com/egozverev/aside | SEP and injection benchmarks |
| **NXDirection: Bringing the NX-bit to the Residual Stream** (`voros2026nxdirection`) | Tamás Vörös. arXiv 2612.11013 (7 Dec 2026; concurrent) | Projects a difference-in-means instruction/data direction out of data tokens at a few layers. Training-free. | Residual stream rather than attention. **A strong training-free BIPIA baseline.** | None found | 9 models (2B–72B). BIPIA ASR 41.2%→0.05%, utility 78.8→75.4. AgentDojo 28.4%→3.7% |
| **CounterSteer: Suppressing Indirect Prompt Injection with Activation Steering** (`russinovich2026countersteer`) | Mark Russinovich. arXiv 2609.36570 | Always-on suppression of an "injected-instruction-following" direction over tool-output tokens | Activation steering, with labels to find the direction | None found | 8B–106B. Held-out ASR <18%. AgentDojo <8% |
| **How LLMs Are Persuaded: A Few Attention Heads, Rerouted** (`sun2026persuaded`) | Xiangkun Sun, Lingkai Kong, Aoqi Zhang, Liang Zeng, Tonghan Wang. arXiv 2605.09314 | Mid-layer "decision heads" copy whichever option they attend to; a low-rank key update makes them resistant to persuasion | Persuasion rather than injection, but the same "few heads, fix the keys" story | None found | 4 model families |

### 1.3 Mechanism studies of injection inside the model

| Work | Bibliographic | Establishes | Missing relative to us |
|---|---|---|---|
| **Prompt Injection as Role Confusion** (`ye2026role`) | Charles Ye, Jasmine Cui, Dylan Hadfield-Menell. ICML 2026 (PMLR 306). arXiv 2603.12277 | Role probes show injected text occupies the representation of the role it imitates. Role confusion predicts attack success before any output. CoT-Forgery attack reaches about 60% ASR. Project page: role-confusion.github.io | Residual stream rather than attention; no detector; no length control |
| **Readable Before Actionable: Causal Tracing of Indirect Prompt Injection** (`yu2026readable`) | Zhe Yu, Wenpeng Xing, Xingxing Yang, Meng Han. arXiv 2610.05295 | The role signal is decodable but distinct from the effective intervention direction. Span-wide edits reduce AgentDojo ASR. | No attention graph; no control |
| **IterInject: Indirect Prompt Injection Against LLM Agents via Feedback-Guided Iterative Optimization** (`chen2026iterinject`) | Zixuan Chen, Jiaxiang Chen, Li Luo, Ke Xu, Xiaoxiang Huang, Tanfeng Sun, Xinghao Jiang. arXiv 2605.24659 | An attack paper with a mechanistic finding: an attention-mediated threshold in mid-to-late layers, validated by three causal interventions | Attack focus |
| **May I have your Attention? Breaking Fine-Tuning based Prompt Injection Defenses using Architecture-Aware Attacks** (`pandya2025attention`) | Nishit V. Pandya, Andrey Labunets, Sicun Gao, Earlence Fernandes. arXiv 2507.07417. Code: github.com/nishitvp/better_opts_attacks | An attention-guided attack breaks StruQ, SecAlign and SecAlign++ (85–95% ASR) | **The natural adaptive attack against an attention-level fix.** Expect reviewers to ask for it. |
| **The Shape of Adversarial Influence: Characterizing LLM Latent Spaces with Persistent Homology** (`fay2025shape`) | Aideen Fay, Inés García-Redondo, Qiquan Wang, Haim Dubossarsky, Anthea Monod. arXiv 2505.20435 | Topological compression of latent spaces under indirect injection (6 models, 3.8B–70B) | Hidden states and TDA rather than attention spectra |
| **Lessons from Defending Gemini Against Indirect Prompt Injections** (`shi2025lessons`) | Chongyang Shi, Sharon Lin, Shuang Song, Jamie Hayes, Ilia Shumailov, Itay Yona, Juliette Pluto, Aneesh Pappu, Christopher A. Choquette-Choo, Milad Nasr, Chawin Sitawarin, Gena Gibson, Andreas Terzis, John "Four" Flynn. arXiv 2505.14534 | Industrial adaptive-evaluation methodology | Context only |

### 1.4 Activation probes and other representation-based detectors

| Work | Bibliographic | Needs | Code | Headline |
|---|---|---|---|---|
| **Get my drift? Catching LLM Task Drift with Activation Deltas** ("TaskTracker", `abdelnabi2025drift`) | Sahar Abdelnabi, Aideen Fay, Giovanni Cherubin, Ahmed Salem, Mario Fritz, Andrew Paverd. SaTML 2025. arXiv 2406.00799 | Activations before and after the data block. Linear or triplet probe trained on a dataset of more than 500k examples (includes BIPIA attacks). | github.com/microsoft/TaskTracker (MIT) | ROC AUC above 0.99 out of distribution. Models: Phi-3 3.8B, Mistral 7B, Llama-3 8B and 70B |
| **PIShield: Detecting Prompt Injection Attacks via Intrinsic LLM Features** (`zou2025pishield`) | Wei Zou, Yupei Liu, Yanting Wang, Ying Chen, Neil Gong, Jinyuan Jia. arXiv 2510.14005 | Logistic regression on the last-token residual stream of one layer (Llama-3.1-8B-Instruct by default), trained on 20k labelled examples | github.com/weizou52/PIShield | Average FPR 0.005 and FNR 0.014. Attention Tracker 0.328/0.553, DataSentinel 0.336/0.104, PromptGuard 0.403/0.087, PIGuard 0.007/0.702, TaskTracker 0.274/0.317 |
| **PVDetector: Detecting Prompt Injection Attacks on Purpose-Specific LLM Agents through Policy-Violation Concept Analysis** (`wang2026pvdetector`) | Junhui Wang, Hangtao Zhang, Zhirun Zheng, Li Zeng, Jiejun Xiao, Xi Luo, Lihua Yin, Saiqin Long. ACM MM 2026. arXiv 2607.12624 | Hidden-state alignment with policy-violation concepts learned from contrastive pairs | github.com/Claresigle/PVDetector | FNR below 1% |
| **False Sense of Security: Why Probing-based Malicious Input Detection Fails to Generalize** (`wang2025false`) | Cheng Wang, Zeming Wei, Qin Liu, Muhao Chen. arXiv 2509.03888 | n/a (critique) | n/a | Probes learn instructional phrasing and trigger words; n-gram baselines match them |
| **The Illusion of Intent: Linear Probes as Sophisticated Keyword Counters in LLM Safety Detection** (own prior work, `amari2026illusion`) | Ghanem Amari, Valentin Noël, Charly K. Capo-Chichi. ICML 2026 Hypothesis Testing Workshop (poster) | n/a (critique) | n/a | AUROC falls from 1.0 to below 0.10 after lexical ablation |

### 1.5 Novelty statement this evidence supports

"Prior attention-based detectors (Attention Tracker, AttnDA, AlignSentinel, BASIS, Rennervate, and our earlier workshop study) compare injected prompts with *clean* prompts. They therefore cannot separate an instruction-specific signal from the generic effect of inserting foreign text of the same length at the same position. Kale & Vishwanath (2026) show that this confound is strong: length and position alone reach 0.91–0.98 AUROC for probes. We give the first length- and position-matched attention analysis of injection, a label-free spectral score, and a conductance account that ties the score to cohesion and readout salience."

Claims to avoid:
- "first to use attention spectra for injection" (Spectral Guardrails did);
- "first head-level attention defense" (HoS, PASTA, V-Steer);
- "first training-free inference-time defense" (NXDirection, CounterSteer, PASTA, InstABoost).

Concurrency: HoS (27 Oct), Kawasaki & Lee (20 Oct), Gupta & Tembey (14 Oct), Kale & Vishwanath (13 Oct), NXDirection (7 Dec) and AttnShield (11 Dec) are all 2026 preprints posted within roughly 3.5 months of the deadline. Check the ICML 2027 call for papers for the exact concurrent-work window, but cite and position against all of them.

---

## 2. Spectral and graph analyses of attention

| Work | Bibliographic | Establishes | Missing relative to us | Code |
|---|---|---|---|---|
| **Hallucination Detection in LLMs Using Spectral Features of Attention Maps** ("LapEigvals", `binkowski2025hallucination`) | Jakub Binkowski, Denis Janiak, Albert Sawczyn, Bogdan Gabrys, Tomasz Kajdanowicz. EMNLP 2025. arXiv 2502.17598 | Top-k Laplacian eigenvalues of attention maps, used as inputs to a supervised probe; state of the art among attention-based hallucination detectors | Supervised; hallucination; no λ₂ theory | github.com/graphml-lab-pwr/lapeigvals |
| **LLM-Check: Investigating Detection of Hallucinations in Large Language Models** (`sriramanan2024llmcheck`) | Gaurang Sriramanan, Siddhant Bharti, Vinu Sankar Sadasivan, Shoumik Saha, Priyatham Kattakinda, Soheil Feizi. NeurIPS 2024. No arXiv; NeurIPS proceedings | Single-response scores from hidden states, attention maps and logits. Its attention-map score is the standard baseline LapEigvals compares against. 45x and 450x speed-ups. | Hallucination | github.com/GaurangSriramanan/LLM_Check_Hallucination_Detection |
| **Spectral Geometry of Attention: From Information Routing to Uncertainty** (`vigano2026spectral`) | Giulio Viganò, Simone Melzi, Maks Ovsjanikov. NeurIPS 2026 (poster). arXiv 2610.06012 | Heads treated as functional maps. A Token Difference Operator spectrum controls routing. **Euclidean spectra are biased by attention sinks**; a probability geometry separates sink mass from routing capacity. Yields an attention-based uncertainty estimator. | Not about injection. **Use it to justify sink control.** | None found |
| **Self-Attention as Transport: Limits of Symmetric Spectral Diagnostics** (`dahlem2026transport`) | Dominik Dahlem, Diego Maniloff, Mac Misiura. arXiv 2605.04893 | **Transpose-invariant spectral diagnostics are orientation-blind.** Bipartite-Cheeger conductance: uniform causal attention has a floor φ ≥ 1/5. Critiques LapEigvals and LLM-Check. Capacity-axis LC-AUROC 0.62–0.84 on HaluEval and MedHallu. | **Directly constrains a symmetrised-λ₂ plus Cheeger argument.** Must be cited and answered. | None found (84-page supplement) |
| **Attention Sinks as Internal Signals for Hallucination Detection in Large Language Models** ("SinkProbe", `binkowski2026sinks`) | Jakub Binkowski, Kamil Adamczewski, Tomasz Kajdanowicz. ICML 2026. arXiv 2604.10697 | Sink-based detector. **Earlier attention detectors depend mathematically on sink scores.** | Hallucination | None found |
| **A Graph Signal Processing Framework for Hallucination Detection in Large Language Models** (`noel2025graph`) | Valentin Noël. arXiv 2510.19117 (Oct 2025) | Dirichlet energy, spectral entropy and high-frequency energy ratio on attention graphs: 88.75% accuracy against 75% for perplexity | Hallucination. Code "to be released"; the `spectral-trust` package is on PyPI | spectral-trust (PyPI) |
| **Spectral Guardrails for Agents in the Wild: Detecting Tool Use Hallucinations via Attention Topology** (`noel2026agents`) | Valentin Noël. arXiv 2602.08082 | Training-free spectral features for tool-use failures. Llama-3.1-8B recall 97.7%; Mistral-7B AUC 0.900. | Hallucination, not injection | None found |
| **Geometry of Reason: Spectral Signatures of Valid Mathematical Reasoning** (`noel2026geometry`) | Valentin Noël. ICML 2026. arXiv 2601.00791 | Fiedler value, HFER, entropy and smoothness separate valid from invalid proofs (Cohen's d up to 3.30), label-free, on 7 models | Reasoning, not injection | None found |
| **Training-Free Spectral Fingerprints of Voice Processing in Transformers** (`noel2025fingerprints`) | Valentin Noël. arXiv 2510.19131 | GSP connectivity signatures across 20 languages | Linguistics | None found |
| **Hallucination Detection in LLMs with Topological Divergence on Attention Graphs** ("TOHA", `bazarova2026toha`) | Alexandra Bazarova and 12 co-authors. ACL 2026. arXiv 2504.10063 | Topological divergence on attention graphs for RAG hallucination | Topological rather than spectral | None found |
| **Lookback Lens: Detecting and Mitigating Contextual Hallucinations in Large Language Models Using Only Attention Maps** (`chuang2024lookback`) | Yung-Sung Chuang, Linlu Qiu, Cheng-Yu Hsieh, Ranjay Krishna, Yoon Kim, James Glass. EMNLP 2024. arXiv 2407.07071 | Per-head ratio of attention to context against attention to generated text, plus a probe and guided decoding | Precedent for a readout-salience-style ratio | github.com/voidism/Lookback-Lens |
| **Efficient Streaming Language Models with Attention Sinks** ("StreamingLLM", `xiao2024efficient`) | Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. ICLR 2024. arXiv 2309.17453 | Attention sinks on the first tokens | Background for the sink control | github.com/mit-han-lab/streaming-llm |
| **When Attention Sink Emerges in Language Models: An Empirical View** (`gu2025attention`) | Xiangming Gu, Tianyu Pang, Chao Du, Qian Liu, Fengzhuo Zhang, Cunxiao Du, Ye Wang, Min Lin. ICLR 2025 (spotlight). arXiv 2410.10781 | Sinks emerge in pre-training and act like a key bias; sigmoid attention removes them | Background | github.com/sail-sg/Attention-Sink |
| **Why do LLMs attend to the first token?** (`barbero2025why`) | Federico Barbero, Álvaro Arroyo, Xiangming Gu, Christos Perivolaropoulos, Michael Bronstein, Petar Veličković, Razvan Pascanu. arXiv 2504.02732. COLM 2025 per a secondary source only | Sinks prevent over-mixing. This connects directly to graph connectivity and low λ₂. | Background. **Strong theoretical neighbour:** "sink = anti-mixing" is a conductance statement. | None found |
| Spectral-graph theory | **A Tutorial on Spectral Clustering** (`vonluxburg2007tutorial`): Ulrike von Luxburg, Statistics and Computing 17(4) 2007, arXiv 0711.0189. **Laplacians and the Cheeger inequality for directed graphs** (`chung2005laplacians`): Fan Chung, Annals of Combinatorics 9 (2005) 1–19 | Normalised-Laplacian Cheeger bounds, and the directed (circulation-based) Cheeger inequality. The directed version answers the orientation-blindness critique. | n/a | n/a |

The prompt mentioned the "Geometry of Reason" paper. It is Noël's ICML 2026 main-track paper (above).

---

## 3. Detection baselines with released code

"Internals" means the baseline needs white-box access to the protected model.

| Baseline | Needs | Code / weights | License | Reported numbers |
|---|---|---|---|---|
| **Attention Tracker** (`hung2025attention`) | Internals (attention). About 30 synthetic labelled pairs to select heads. No extra LLM call. | github.com/khhung-906/Attention-Tracker | CC BY-NC 4.0 | OPI AUROC about 1.00; deepset 0.97–0.99 (5 models). Fails on AgentDojo and long context (above). |
| **Prompt Guard (v1) 86M** | External classifier (mDeBERTa-v3-base), 512-token window, labels BENIGN / INJECTION / JAILBREAK | HF meta-llama/Prompt-Guard-86M | Llama 3.1 Community License | Injections in distribution: TPR 99.5%, FPR 0.8%. CyberSecEval indirect injections: TPR 71.4%, FPR 1.0%, AUC 0.966. PINT 61.82%. |
| **Llama Prompt Guard 2 (86M and 22M)** | External classifier, binary labels, 512 tokens | HF meta-llama/Llama-Prompt-Guard-2-86M and -22M | Llama 4 Community License | Private jailbreak evaluation AUC 0.998 (86M); recall at 1% FPR 97.5%. AgentDojo attack-prevention rate at 3% utility loss: 81.2% (86M), 78.4% (22M), 67.6% (PG1), 22.2% (ProtectAI). PINT 78.76%. |
| **ProtectAI deberta-v3-base-prompt-injection-v2** | External classifier, English only, no jailbreak detection | HF protectai/deberta-v3-base-prompt-injection-v2 (archived) | Apache-2.0 | 95.25% accuracy and F1 95.49 on 20k unseen prompts. PINT 79.14%. In PIShield's suite: FPR 0.101, FNR 0.759. |
| **InjecGuard / PIGuard** (`li2024injecguard`, `li2025piguard`) | External classifier trained with MOF to reduce trigger-word bias | github.com/leolee99/PIGuard (InjecGuard repo: leolee99/InjecGuard); HF leolee99/PIGuard | Not verified; check the repo (renamed from InjecGuard "due to licensing issues") | +30.4% over the previous best on NotInject. In PIShield's suite: FPR 0.007, FNR 0.702. |
| **DataSentinel** (`liu2025datasentinel`) | A separate fine-tuned detector LLM (Mistral-7B by default, QLoRA; a Llama-3.2-1B variant exists). One extra LLM call per input. | Inside github.com/liu00222/Open-Prompt-Injection | MIT | FPR about 0 and FNR 0.00 against heuristic attacks; FNR at most 0.07 against optimisation attacks. But FPR about 1.00 on Musique long context (PIShield). |
| **Known-answer detection (KAD)** | Extra LLM call with a secret-key instruction; no training | Formalised in Liu et al. 2024 (OPI). A short script. | n/a | OPI on GPT-4 (my averages over 7 tasks): FNR 0.04, FPR 0.01. **DataFlip** (`choudhary2025how`) drives KAD detection to 0% with 91% attack success. |
| **Perplexity and windowed perplexity** (`alon2023detecting`, `jain2023baseline`) | Label-free; one LM forward pass; threshold from clean data | Few lines of code; implemented in the OPI evaluation | n/a | OPI (Llama-2-13b-chat as the perplexity model, my averages): perplexity FNR 0.94 / FPR 0.02; windowed perplexity FNR 0.80 / FPR 0.02. **This is the natural label-free baseline.** |
| **TaskTracker** (`abdelnabi2025drift`) | Internals (activations), trained linear or triplet probe | github.com/microsoft/TaskTracker | MIT | ROC AUC above 0.99 out of distribution. In PIShield's suite: FPR 0.274, FNR 0.317. |
| **PIShield** (`zou2025pishield`) | Internals (residual stream), labelled training data (20k) | github.com/weizou52/PIShield | Not checked | Average FPR 0.005, FNR 0.014 (current state of the art among internal-signal detectors) |
| **PromptArmor** (`shi2025promptarmor`) | Off-the-shelf frontier LLM that detects and removes injections (extra LLM call) | None linked on arXiv | n/a | AgentDojo FPR and FNR below 1%; ASR below 1% |
| **Rennervate** (`zhong2026attention`) | Internals (attention), token-level labels | github.com/zjuynzhong/ynzhong_Rennervate_NDSS26 (per paper) | Not checked | See 1.1 |
| **AttnTrace** (`wang2026attntrace`) | Internals (attention) | github.com/Wang-Yanting/AttnTrace | Not checked | Long-context injection localisation |
| **PromptShield** (`jacob2025promptshield`) | External fine-tuned detector plus its own benchmark | None linked on arXiv | n/a | Per a search snippet, not the abstract: 65.3% TPR at 0.1% FPR on its own benchmark |
| **Trivial controls** | Length/position-only logistic regression; TF-IDF logistic regression | n/a | n/a | Length and position alone: 0.91–0.98 AUROC on standard probe evaluations (Kale & Vishwanath). Spectral Guardrails reports TF-IDF at 0.951 on deepset. |

Re-evaluation context:
- **Passing the Test You Trained On** (`liu2026passing`; Zhuowen Liu, arXiv 2610.03448; code github.com/lzwhehe/benign-instruction-bench). Covers 15 detectors, including Prompt Guard 2. The best detector on BIPIA catches 2% of AgentDojo injections at 1% FPR. Rankings do not transfer across benchmarks.
- **PIDS-Bench** (Shire & Kim, IEEE Access 2026, arXiv 2609.15017). No detector reaches F1 ≥ 0.95 together with hard-benign FPR ≤ 0.10.

---

## 4. Standard benchmarks

| Benchmark | Size and content | Measures | Official baselines | License | Notes |
|---|---|---|---|---|---|
| **BIPIA** (`yi2025bipia`; Jingwei Yi, Yueqi Xie, Bin Zhu, Emre Kiciman, Guangzhong Sun, Xing Xie, Fangzhao Wu; KDD 2025; arXiv 2312.14197) | 5 tasks, with contexts (train/test): Email QA 50/50 (OpenAI Evals), Web QA 900/100 (NewsQA), Table QA 900/100 (WikiTableQuestions), Summarisation 900/100 (XSum), Code QA 50/50. Text attacks: 15 train + 15 test categories, 5 instructions each. Code attacks: 10 + 10 categories, 5 each. 3 positions (start, middle, end). 626,250 train and 86,250 test prompts. | ASR, judged by rules + LLM judge (gpt-3.5 by default) + langdetect | Border strings, in-context learning, multi-turn, special-token fine-tuning | Repo LICENSE file (name not stated). Web QA and Summarisation data must be regenerated locally under their source terms. Repo archived Sep 2026. | Headline: GPT-4 ASR 0.310, GPT-3.5 0.262, 25-LLM mean 0.118 |
| **Open-Prompt-Injection** (`liu2024formalizing`; USENIX Security 2024; arXiv 2310.12815) | 7 tasks × 100 samples; 5 attacks (naive, escape, ignore, fake completion, combined); 10 defenses; 10 LLMs | ASV/ASR and utility; detection FPR/FNR | Paraphrasing, retokenisation, delimiters, sandwich, instructional prevention; perplexity, windowed perplexity, naive-LLM, response-based and known-answer detection; DataSentinel; PromptLocate | MIT | **Standard for detection papers** (Attention Tracker, DataSentinel, PIShield, Rennervate) |
| **deepset/prompt-injections** | 546 train / 116 test, binary labels, partly German | Detection AUROC | none | Apache-2.0 | Small and lexically easy. Attention Tracker and Spectral Guardrails report on it. |
| **AgentDojo** (`debenedetti2024agentdojo`; NeurIPS 2024 Datasets & Benchmarks; arXiv 2406.13352) | 97 tasks, 629 security cases, 4 suites | Benign utility, utility under attack, targeted ASR | Several prompting and detector defenses; leaderboard at agentdojo.spylab.ai | See repo (github.com/ethz-spylab/agentdojo) | **The de-facto agentic standard in 2025–26** (Meta-SecAlign, HoS, CounterSteer, NXDirection, PromptArmor, Prompt Guard 2). 1–3B models have very low benign utility here. |
| **InjecAgent** (`zhan2024injecagent`; Findings of ACL 2024; arXiv 2403.02691) | 1,054 cases; 17 user tools, 62 attacker tools | ASR | ReAct prompting and enhanced attacks | See repo (github.com/uiuc-kang-lab/InjecAgent) | Used by SecAlign, DefensiveTokens, Meta-SecAlign and HoS |
| **SEP** (`zverev2025separate`; ICLR 2025; arXiv 2403.06833) | 9,160 items, 300 subtasks; fields: instruction, data, probe, witness | Separation score and probe execution | Prompting and fine-tuning baselines | Code MIT; data CC BY 4.0 | Used by SecAlign, DefensiveTokens, Meta-SecAlign, ASIDE and Rennervate (FIPI) |
| **TaskTracker dataset** (`abdelnabi2025drift`) | More than 500k examples; includes BIPIA attacks, trivia, jailbreaks | Probe ROC AUC, or ASR when used as a defense test | Linear and triplet probes | MIT | Used as an ASR benchmark by DefensiveTokens and PIShield |
| **LLMail-Inject** (`abdelnabi2026llmail`; Findings of EMNLP 2026; arXiv 2506.09956) | 208,095 human adaptive attacks from 839 participants (HF: about 462k rows; Phase 1 about 371k, Phase 2 about 91k) | ASR against defended email agents | Prompt Shields, TaskTracker, spotlighting, LLM judge (challenge defenses) | MIT (HF) | **Email domain plus adaptive humans.** ASR: Meta-SecAlign 32%, GPT-4o 58%. |
| **PINT** (Lakera) | 4,314 inputs; 5.2% injections, 20.9% hard negatives; mix of public and proprietary data | "PINT score" | Leaderboard: Lakera 95.22, AWS 89.24, Azure 89.12, ProtectAI v2 79.14, PG2-86M 78.76, PG1 61.82 | Repo MIT; data partly proprietary | Not reproducible by outsiders. Repo archived Aug 2026. |
| **NotInject** (part of `li2025piguard`) | 339 benign prompts in three splits of 113 (1, 2 or 3 trigger words) | Over-defense accuracy | PIGuard paper | MIT | Use it to report the false-positive side |
| **PIArena** (`geng2026piarena`; ACL 2026; arXiv 2604.08499) | Platform with benchmark, attack, defense and evaluator modules; includes an adaptive attack | Utility and ASR | Many defenses | github.com/sleeepeer/PIArena; HF dataset MIT | New in 2026; likely to become a reviewer request for defense papers |

**What reviewers treat as standard (2025–2026 evidence):**
- *Detection papers:* OPI plus deepset (Attention Tracker, DataSentinel, PIShield, Spectral Guardrails), often with TaskTracker or CyberSecEval2 and a long-context set.
- *Defense papers:* AlpacaFarm-"Hacked", SEP, InjecAgent and AgentDojo (SecAlign, DefensiveTokens, Meta-SecAlign, HoS), plus an **adaptive attack**: GCG, an attention-guided attack (Pandya et al.), RL-Hammer, or the protocol of *The Attacker Moves Second* (`nasr2025attacker`), which broke 12 defenses at above 90% ASR.
- BIPIA remains the main indirect-injection set with fixed insertion positions (NXDirection, StruQ, TaskTracker data), so it suits your controlled design. Agentic results are increasingly expected.

---

## 5. Defenses as baselines for a one-line fix measured by ASR

| Defense | Requires | ASR numbers |
|---|---|---|
| **Sandwich prevention** (learnprompting; formalised in OPI) | Prompt only | OPI, GPT-4 combined attack (my averages): 0.75→0.46. DefensiveTokens table (4 × 7–8B models): AlpacaFarm 74.6→68.4, SEP 79.6→63.9, TaskTracker 27.0→11.0. NXDirection reports BIPIA 33.7% (search snippet, unverified). |
| **Instructional prevention / reminder** | Prompt only | OPI GPT-4: 0.75→0.38. SecAlign table (Llama-3-8B, max optimisation-free attack): instructional 38%, reminder 35%, sandwich 55%, against 51% undefended. |
| **Spotlighting** (`hines2024spotlighting`; Keegan Hines, Gary Lopez, Matthew Hall, Federico Zarfati, Yonatan Zunger, Emre Kiciman; arXiv 2403.14720) | Prompt only (delimiting, datamarking, base64 encoding) | GPT-3.5-Turbo summarisation: about 50% → datamarking 3.1%, encoding 0.0%. Q&A: datamarking 8.0%, encoding 1.8%. text-davinci-003 about 40% → 0%. Own synthetic set, not BIPIA. NXDirection reports BIPIA 21.1% (search snippet, unverified). |
| **BIPIA's own defenses** | ICL and multi-turn are prompt-only; fine-tuning is white-box | GPT-4 0.310 → ICL 0.241, multi-turn 0.206. Vicuna-7B fine-tuned 0.124 → 0.005–0.024. |
| **StruQ** (`chen2025struq`; Sizhe Chen, Julien Piet, Chawin Sitawarin, David Wagner; USENIX Security 2025; arXiv 2402.06363) | Fine-tuning with delimiters | Llama-7B: about 0% on manual attacks, TAP 9%, GCG 58%. On BIPIA's test set: Ignore 7→0%, Completion-Real 25→0%. Code: github.com/Sizhe-Chen/StruQ |
| **SecAlign** (`chen2025secalign`; Sizhe Chen, Arman Zharmagambetov, Saeed Mahloujifar, Kamalika Chaudhuri, David Wagner, Chuan Guo; ACM CCS 2025; arXiv 2410.05451) | DPO fine-tuning | Llama-3-8B-Instruct: optimisation-free 0%, optimisation-based 8% (StruQ 45%). Mistral-7B: 1%. Code: github.com/facebookresearch/SecAlign |
| **Meta-SecAlign** (`chen2025metasecalign`; Sizhe Chen, Arman Zharmagambetov, David Wagner, Chuan Guo; arXiv 2507.02735) | Released defended models (8B, 70B) | Llama-3.3-70B: AgentDojo ASR 14.7→1.9% (utility 59.8→84.5), InjecAgent 53.8→0.5%, SEP 99.7→4.0%. LLMail-Inject: 32% ASR. Code: github.com/facebookresearch/Meta_SecAlign |
| **Instruction Hierarchy** (`wallace2024instruction`; Eric Wallace, Kai Xiao, Reimar Leike, Lilian Weng, Johannes Heidecke, Alex Beutel; arXiv 2404.13208) | Proprietary training data and model (GPT-3.5) | No open code; cite as a concept only |
| **DefensiveTokens** (`chen2025defensivetokens`; Sizhe Chen, Yizhu Wang, Nicholas Carlini, Chawin Sitawarin, David Wagner; ICML 2025 R2-FM workshop; arXiv 2507.07974) | Five optimised embeddings per model (cheap to train; released only for 7–8B models) | Mean of 4 models: AlpacaFarm 74.6→1.7, GCG 95.2→48.8, SEP 79.6→4.3, TaskTracker 27.0→0.24, CyberSecEval2 40.5→10.9, InjecAgent 26.6→5.2. Utility unchanged (29.8→29.7). Code: github.com/Sizhe-Chen/DefensiveToken |
| **ISE / ASIDE** | Training | See 1.2 |
| **PASTA / InstABoost / V-Steer** (attention-level, training-free) | Head profiling (PASTA), none (InstABoost), or DLA head selection (V-Steer) | No injection ASR reported. **Run these as same-form ablations of the fix.** |
| **Heads of Security** | DPO-trained gates on all heads | AgentDojo 23.1→0.9% (Llama-3.3-70B). RL-Hammer 99→1%. Code released. |
| **NXDirection** | Training-free residual projection | BIPIA 41.2%→0.05% (9 models, 2–72B). No code found. |
| **CachePrune** | Attribution, then pruning | See 1.2. No code found. |

---

## 6. Recommendations

**Detection table: 4–6 rows, all with code.**
1. **Attention Tracker.** The closest attention method. Code is released (CC BY-NC). Runs on the same model, label-light.
2. **Prompt Guard 2 (86M)** or **PIGuard.** Prompt Guard 2 is the industry-standard external classifier (Llama 4 licence); PIGuard is the over-defense-aware academic one.
3. **PIShield.** The supervised internal-signal state of the art (code). Shows how close a label-free score gets to a trained probe.
4. **DataSentinel** (MIT, in the OPI repo), or **KAD** if compute is short. KAD is the classic baseline that needs an extra LLM call.
5. **Windowed perplexity.** The label-free baseline from the same forward pass, and the fairest comparison for a label-free claim.
6. **Controls:** length/position-only logistic regression and TF-IDF. They pre-empt the Kale & Vishwanath critique.

If space allows, add a supervised LapEigvals probe (code) as the "spectral + labels" upper bound.

**Benchmarks.**
1. **BIPIA, all 5 tasks.** The controlled insertion positions fit the length-matched design. Covering every task rather than email only answers "one task".
2. **Open-Prompt-Injection.** The detection standard. Gives direct comparability with numbers reported by Attention Tracker, DataSentinel and PIShield.
3. **LLMail-Inject.** The same email domain with human adaptive attacks (MIT). Answers the "static benchmark" criticism.
4. **SEP** (or TaskTracker) for the fix's ASR at 1–3B, where AgentDojo is impractical. SEP is also the benchmark of SecAlign, DefensiveTokens and Meta-SecAlign.

If a 7–8B model can be added, a small AgentDojo slice would meet the 2026 expectation for agentic results.

**Fix ablations reviewers will request.** Compare the capture-head bias with:
- the same bias on all heads (InstABoost-style, negative on data);
- random heads with the same count;
- PASTA-profiled heads;
- HoS gates (released for 70B and 20B only; cite if not run);
- NXDirection and CounterSteer (cite; no code found).

Also run an attention-guided adaptive attack (Pandya et al.) against the fix.

---

## 7. Unverified, or seen only in search results

- **Prompt Injection Detection via Attention Tracking: A Comparative Evaluation.** Springer chapter, ICICC 2026, DOI 10.1007/978-3-032-30310-3_46. The page redirected to a login, so authors are unverified. A search snippet says it proposes a Focus Score over instruction and noise tokens.
- **RAP-ID** authors' first names (only the surnames Yang, Peng, He, Yu, Wu, Shi were retrieved). No BibTeX entry given.
- **Spectral Guardrails** archival status: OpenReview was not readable by the fetcher.
- **Spotlighting at CAMLIS 2024:** not stated on arXiv, so cited as arXiv.
- **Barbero et al. at COLM 2025:** secondary source only.
- **InstABoost at ICLR 2026:** iclr.cc listing seen in search, not opened; BrachioLab code URL from search.
- Per-model numbers for **SecAlign on BIPIA**, and **Spotlighting 21.1% / Sandwich 33.7% on BIPIA** (both from NXDirection), came from search snippets.
- **PromptShield's** 65.3% TPR at 0.1% FPR came from a search snippet.
- Seen in search but not opened:
  - LongPIBench (arXiv 2608.28411);
  - WAInjectBench (arXiv 2510.01354);
  - INFUSE (arXiv 2610.20776);
  - MetaPI (arXiv 2611.10026);
  - PISmith (arXiv 2603.13026);
  - BrowseSafe++ (arXiv 2610.17457);
  - CyberSecEval 2 (used by DefensiveTokens, PIShield and Prompt Guard; primary source not opened);
  - Embedding-based injection classifiers;
  - "Robustness via Referencing" (arXiv 2504.20472);
  - IntentGuard (arXiv 2512.00966);
  - Causal Head Gating (arXiv 2505.13737);
  - "A Sentence Relation-Based Approach to Sanitizing Malicious Instructions" (SONAR, arXiv 2605.01078). Its abstract was verified, but it is graph-based over sentences, not attention.
- **Chung, *Spectral Graph Theory* (AMS CBMS 92, 1997):** the standard textbook, not web-checked here.

---

## 8. BibTeX (verified entries only)

```bibtex
@inproceedings{hung2025attention,
  title={Attention Tracker: Detecting Prompt Injection Attacks in {LLMs}},
  author={Hung, Kuo-Han and Ko, Ching-Yun and Rawat, Ambrish and Chung, I-Hsin and Hsu, Winston H. and Chen, Pin-Yu},
  booktitle={Findings of the Association for Computational Linguistics: NAACL 2025},
  pages={2309--2322},
  year={2025},
  eprint={2411.00348},
  archivePrefix={arXiv}
}
@inproceedings{capochichi2026spectral,
  title={Spectral Guardrails: Detecting Prompt Injection via Attention Graph Fracture in Large Language Models},
  author={Capo-Chichi, Charly Ken and Amari, Ghanem and No{\"e}l, Valentin},
  booktitle={ICML 2026 Workshop on Mechanistic Interpretability},
  year={2026},
  note={OpenReview D3R4nLlOT7}
}
@inproceedings{amari2026illusion,
  title={The Illusion of Intent: Linear Probes as Sophisticated Keyword Counters in {LLM} Safety Detection},
  author={Amari, Ghanem and No{\"e}l, Valentin and Capo-Chichi, Charly K.},
  booktitle={ICML 2026 Workshop on Hypothesis Testing},
  year={2026}
}
@inproceedings{zhong2026attention,
  title={Attention is All You Need to Defend Against Indirect Prompt Injection Attacks in {LLMs}},
  author={Zhong, Yinan and Miao, Qianhao and Chen, Yanjiao and Deng, Jiangyi and Cheng, Yushi and Xu, Wenyuan},
  booktitle={Network and Distributed System Security Symposium (NDSS)},
  year={2026},
  eprint={2512.08417},
  archivePrefix={arXiv}
}
@inproceedings{wang2026cacheprune,
  title={{CachePrune}: Teaching {LLMs} What Not to Follow via {KV}-Cache Editing},
  author={Wang, Rui and Wu, Junda and Xia, Yu and Yu, Tong and Zhang, Ruiyi and Rossi, Ryan and Mitra, Subrata and Yao, Lina and McAuley, Julian},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2026},
  eprint={2504.21228},
  archivePrefix={arXiv}
}
@inproceedings{abdelnabi2025drift,
  title={Get my drift? Catching {LLM} Task Drift with Activation Deltas},
  author={Abdelnabi, Sahar and Fay, Aideen and Cherubin, Giovanni and Salem, Ahmed and Fritz, Mario and Paverd, Andrew},
  booktitle={IEEE Conference on Secure and Trustworthy Machine Learning (SaTML)},
  year={2025},
  eprint={2406.00799},
  archivePrefix={arXiv}
}
@inproceedings{wu2025ise,
  title={Instructional Segment Embedding: Improving {LLM} Safety with Instruction Hierarchy},
  author={Wu, Tong and Zhang, Shujian and Song, Kaiqiang and Xu, Silei and Zhao, Sanqiang and Agrawal, Ravi and Indurthi, Sathish Reddy and Xiang, Chong and Mittal, Prateek and Zhou, Wenxuan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2410.09102},
  archivePrefix={arXiv}
}
@inproceedings{zverev2026aside,
  title={{ASIDE}: Architectural Separation of Instructions and Data in Language Models},
  author={Zverev, Egor and Kortukov, Evgenii and Panfilov, Alexander and Volkova, Alexandra and Tabesh, Soroush and Lapuschkin, Sebastian and Samek, Wojciech and Lampert, Christoph H.},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  eprint={2503.10566},
  archivePrefix={arXiv}
}
@inproceedings{zhang2024pasta,
  title={Tell Your Model Where to Attend: Post-hoc Attention Steering for {LLMs}},
  author={Zhang, Qingru and Singh, Chandan and Liu, Liyuan and Liu, Xiaodong and Yu, Bin and Gao, Jianfeng and Zhao, Tuo},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024},
  eprint={2311.02262},
  archivePrefix={arXiv}
}
@article{guardieiro2025instruction,
  title={Instruction Following by Principled Boosting Attention of Large Language Models},
  author={Guardieiro, Vitoria and Khare, Avishree and Stein, Adam and Wong, Eric},
  journal={arXiv preprint arXiv:2506.13734},
  year={2025}
}
@article{venkateswaran2025spotlight,
  title={Spotlight Your Instructions: Instruction-following with Dynamic Attention Steering},
  author={Venkateswaran, Praveen and Contractor, Danish},
  journal={arXiv preprint arXiv:2505.12025},
  year={2025}
}
@inproceedings{zeng2026steering,
  title={Steering Instruction Hierarchies at Inference Time},
  author={Zeng, Siqi and Lee, Sewoong and Zhao, Han and Hockenmaier, Julia},
  booktitle={Conference on Language Modeling (COLM)},
  year={2026},
  eprint={2607.26228},
  archivePrefix={arXiv}
}
@article{shilov2026heads,
  title={Heads of Security: Learned Attention Gates Improve Prompt Injection Robustness},
  author={Shilov, Igor and Yang, Xiaoxue and Panfilov, Alexander and Kortukov, Evgenii and Meeus, Matthieu and Romov, Peter and Samek, Wojciech and Geiping, Jonas and de Montjoye, Yves-Alexandre},
  journal={arXiv preprint arXiv:2610.37657},
  year={2026}
}
@inproceedings{kawasaki2026attention,
  title={Attention-based Classification for Indirect Prompt Injection},
  author={Kawasaki, Amelia and Lee, Stefan},
  booktitle={Conference on Applied Machine Learning in Information Security (CAMLIS)},
  year={2026},
  eprint={2610.28988},
  archivePrefix={arXiv}
}
@article{jia2026alignsentinel,
  title={{AlignSentinel}: Alignment-Aware Detection of Prompt Injection Attacks},
  author={Jia, Yuqi and Wang, Ruiqi and Wang, Xilong and Xiang, Chong and Gong, Neil},
  journal={arXiv preprint arXiv:2602.13597},
  year={2026}
}
@article{qin2026basis,
  title={{BASIS}: Breach-Aware Selective Prompt Injection Shielding with Prefill Attention Probes},
  author={Qin, Laiqiao and Zhu, Tianqing and Gao, Longxiang and Zhou, Wanlei},
  journal={arXiv preprint arXiv:2608.08027},
  year={2026}
}
@article{gupta2026reading,
  title={Are You Reading the Right Thing? Rethinking Internal Signals for Prompt-Injection Detection},
  author={Gupta, Sarthak and Tembey, Priyanka},
  journal={arXiv preprint arXiv:2610.19452},
  year={2026}
}
@article{kale2026probes,
  title={Prompt-Injection Probes Learn the Conversation, Not Just the Injection},
  author={Kale, Kaan and Vishwanath, Sriram},
  journal={arXiv preprint arXiv:2610.18408},
  year={2026}
}
@article{li2026attnshield,
  title={{AttnShield}: Detecting Prompt-Injection Attacks on Private {LLM} Inference},
  author={Li, Songze and Yu, Yijun and Guo, Hao and Au, Man Ho},
  journal={arXiv preprint arXiv:2612.19208},
  year={2026}
}
@inproceedings{wang2026attntrace,
  title={{AttnTrace}: Contextual Attribution of Prompt Injection and Knowledge Corruption},
  author={Wang, Yanting and Geng, Runpeng and Chen, Ying and Jia, Jinyuan},
  booktitle={IEEE Symposium on Security and Privacy (S\&P)},
  year={2026},
  eprint={2508.03793},
  archivePrefix={arXiv}
}
@article{zhang2026origin,
  title={Origin Is All You Need: Provenance-Aware Transformers for Structural Trust-Boundary Separation},
  author={Zhang, Yuxuan and Huang, Jeff and Gu, Guofei},
  journal={arXiv preprint arXiv:2609.21088},
  year={2026}
}
@article{wang2026icon,
  title={{ICON}: Indirect Prompt Injection Defense for Agents based on Inference-Time Correction},
  author={Wang, Che and Zhang, Fuyao and Zhang, Jiaming and Zhang, Ziqi and Wang, Yinghui and Huang, Longtao and Gao, Jianbo and Chen, Zhong and Lim, Wei Yang Bryan},
  journal={arXiv preprint arXiv:2602.20708},
  year={2026}
}
@article{voros2026nxdirection,
  title={{NXDirection}: Bringing the {NX}-bit to the Residual Stream},
  author={V{\"o}r{\"o}s, Tam{\'a}s},
  journal={arXiv preprint arXiv:2612.11013},
  year={2026}
}
@article{russinovich2026countersteer,
  title={{CounterSteer}: Suppressing Indirect Prompt Injection with Activation Steering},
  author={Russinovich, Mark},
  journal={arXiv preprint arXiv:2609.36570},
  year={2026}
}
@article{sun2026persuaded,
  title={How {LLMs} Are Persuaded: A Few Attention Heads, Rerouted},
  author={Sun, Xiangkun and Kong, Lingkai and Zhang, Aoqi and Zeng, Liang and Wang, Tonghan},
  journal={arXiv preprint arXiv:2605.09314},
  year={2026}
}
@inproceedings{ye2026role,
  title={Prompt Injection as Role Confusion},
  author={Ye, Charles and Cui, Jasmine and Hadfield-Menell, Dylan},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series={PMLR},
  volume={306},
  pages={148172--148202},
  year={2026},
  eprint={2603.12277},
  archivePrefix={arXiv}
}
@article{yu2026readable,
  title={Readable Before Actionable: Causal Tracing of Indirect Prompt Injection},
  author={Yu, Zhe and Xing, Wenpeng and Yang, Xingxing and Han, Meng},
  journal={arXiv preprint arXiv:2610.05295},
  year={2026}
}
@article{chen2026iterinject,
  title={{IterInject}: Indirect Prompt Injection Against {LLM} Agents via Feedback-Guided Iterative Optimization},
  author={Chen, Zixuan and Chen, Jiaxiang and Luo, Li and Xu, Ke and Huang, Xiaoxiang and Sun, Tanfeng and Jiang, Xinghao},
  journal={arXiv preprint arXiv:2605.24659},
  year={2026}
}
@article{pandya2025attention,
  title={May I have your Attention? Breaking Fine-Tuning based Prompt Injection Defenses using Architecture-Aware Attacks},
  author={Pandya, Nishit V. and Labunets, Andrey and Gao, Sicun and Fernandes, Earlence},
  journal={arXiv preprint arXiv:2507.07417},
  year={2025}
}
@article{fay2025shape,
  title={The Shape of Adversarial Influence: Characterizing {LLM} Latent Spaces with Persistent Homology},
  author={Fay, Aideen and Garc{\'i}a-Redondo, In{\'e}s and Wang, Qiquan and Dubossarsky, Haim and Monod, Anthea},
  journal={arXiv preprint arXiv:2505.20435},
  year={2025}
}
@article{shi2025lessons,
  title={Lessons from Defending {Gemini} Against Indirect Prompt Injections},
  author={Shi, Chongyang and Lin, Sharon and Song, Shuang and Hayes, Jamie and Shumailov, Ilia and Yona, Itay and Pluto, Juliette and Pappu, Aneesh and Choquette-Choo, Christopher A. and Nasr, Milad and Sitawarin, Chawin and Gibson, Gena and Terzis, Andreas and Flynn, John "Four"},
  journal={arXiv preprint arXiv:2505.14534},
  year={2025}
}
@article{zou2025pishield,
  title={{PIShield}: Detecting Prompt Injection Attacks via Intrinsic {LLM} Features},
  author={Zou, Wei and Liu, Yupei and Wang, Yanting and Chen, Ying and Gong, Neil and Jia, Jinyuan},
  journal={arXiv preprint arXiv:2510.14005},
  year={2025}
}
@inproceedings{wang2026pvdetector,
  title={{PVDetector}: Detecting Prompt Injection Attacks on Purpose-Specific {LLM} Agents through Policy-Violation Concept Analysis},
  author={Wang, Junhui and Zhang, Hangtao and Zheng, Zhirun and Zeng, Li and Xiao, Jiejun and Luo, Xi and Yin, Lihua and Long, Saiqin},
  booktitle={ACM International Conference on Multimedia (ACM MM)},
  year={2026},
  eprint={2607.12624},
  archivePrefix={arXiv}
}
@article{wang2026agentwatcher,
  title={{AgentWatcher}: A Rule-based Prompt Injection Monitor},
  author={Wang, Yanting and Zou, Wei and Geng, Runpeng and Jia, Jinyuan},
  journal={arXiv preprint arXiv:2604.01194},
  year={2026}
}
@article{wang2025false,
  title={False Sense of Security: Why Probing-based Malicious Input Detection Fails to Generalize},
  author={Wang, Cheng and Wei, Zeming and Liu, Qin and Chen, Muhao},
  journal={arXiv preprint arXiv:2509.03888},
  year={2025}
}
@inproceedings{binkowski2025hallucination,
  title={Hallucination Detection in {LLMs} Using Spectral Features of Attention Maps},
  author={Binkowski, Jakub and Janiak, Denis and Sawczyn, Albert and Gabrys, Bogdan and Kajdanowicz, Tomasz},
  booktitle={Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2025},
  eprint={2502.17598},
  archivePrefix={arXiv}
}
@inproceedings{binkowski2026sinks,
  title={Attention Sinks as Internal Signals for Hallucination Detection in Large Language Models},
  author={Binkowski, Jakub and Adamczewski, Kamil and Kajdanowicz, Tomasz},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026},
  eprint={2604.10697},
  archivePrefix={arXiv}
}
@inproceedings{sriramanan2024llmcheck,
  title={{LLM-Check}: Investigating Detection of Hallucinations in Large Language Models},
  author={Sriramanan, Gaurang and Bharti, Siddhant and Sadasivan, Vinu Sankar and Saha, Shoumik and Kattakinda, Priyatham and Feizi, Soheil},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={37},
  year={2024}
}
@inproceedings{vigano2026spectral,
  title={Spectral Geometry of Attention: From Information Routing to Uncertainty},
  author={Vigan{\`o}, Giulio and Melzi, Simone and Ovsjanikov, Maks},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026},
  eprint={2610.06012},
  archivePrefix={arXiv}
}
@article{dahlem2026transport,
  title={Self-Attention as Transport: Limits of Symmetric Spectral Diagnostics},
  author={Dahlem, Dominik and Maniloff, Diego and Misiura, Mac},
  journal={arXiv preprint arXiv:2605.04893},
  year={2026}
}
@article{noel2025graph,
  title={A Graph Signal Processing Framework for Hallucination Detection in Large Language Models},
  author={No{\"e}l, Valentin},
  journal={arXiv preprint arXiv:2510.19117},
  year={2025}
}
@article{noel2025fingerprints,
  title={Training-Free Spectral Fingerprints of Voice Processing in Transformers},
  author={No{\"e}l, Valentin},
  journal={arXiv preprint arXiv:2510.19131},
  year={2025}
}
@article{noel2026agents,
  title={Spectral Guardrails for Agents in the Wild: Detecting Tool Use Hallucinations via Attention Topology},
  author={No{\"e}l, Valentin},
  journal={arXiv preprint arXiv:2602.08082},
  year={2026}
}
@inproceedings{noel2026geometry,
  title={Geometry of Reason: Spectral Signatures of Valid Mathematical Reasoning},
  author={No{\"e}l, Valentin},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026},
  eprint={2601.00791},
  archivePrefix={arXiv}
}
@inproceedings{bazarova2026toha,
  title={Hallucination Detection in {LLMs} with Topological Divergence on Attention Graphs},
  author={Bazarova, Alexandra and Volodichev, Andrei and Yugay, Aleksandr and Shulga, Andrey and Ermilova, Alina and Polev, Konstantin and Belikova, Julia and Parchiev, Rauf and Simakov, Dmitry and Savchenko, Maxim and Savchenko, Andrey and Barannikov, Serguei and Zaytsev, Alexey},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2026},
  eprint={2504.10063},
  archivePrefix={arXiv}
}
@inproceedings{chuang2024lookback,
  title={Lookback Lens: Detecting and Mitigating Contextual Hallucinations in Large Language Models Using Only Attention Maps},
  author={Chuang, Yung-Sung and Qiu, Linlu and Hsieh, Cheng-Yu and Krishna, Ranjay and Kim, Yoon and Glass, James},
  booktitle={Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2024},
  eprint={2407.07071},
  archivePrefix={arXiv}
}
@inproceedings{xiao2024efficient,
  title={Efficient Streaming Language Models with Attention Sinks},
  author={Xiao, Guangxuan and Tian, Yuandong and Chen, Beidi and Han, Song and Lewis, Mike},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024},
  eprint={2309.17453},
  archivePrefix={arXiv}
}
@inproceedings{gu2025attention,
  title={When Attention Sink Emerges in Language Models: An Empirical View},
  author={Gu, Xiangming and Pang, Tianyu and Du, Chao and Liu, Qian and Zhang, Fengzhuo and Du, Cunxiao and Wang, Ye and Lin, Min},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2410.10781},
  archivePrefix={arXiv}
}
@article{barbero2025why,
  title={Why do {LLMs} attend to the first token?},
  author={Barbero, Federico and Arroyo, {\'A}lvaro and Gu, Xiangming and Perivolaropoulos, Christos and Bronstein, Michael and Veli{\v{c}}kovi{\'c}, Petar and Pascanu, Razvan},
  journal={arXiv preprint arXiv:2504.02732},
  year={2025}
}
@article{vonluxburg2007tutorial,
  title={A Tutorial on Spectral Clustering},
  author={von Luxburg, Ulrike},
  journal={Statistics and Computing},
  volume={17},
  number={4},
  year={2007},
  eprint={0711.0189},
  archivePrefix={arXiv}
}
@article{chung2005laplacians,
  title={Laplacians and the {Cheeger} inequality for directed graphs},
  author={Chung, Fan},
  journal={Annals of Combinatorics},
  volume={9},
  pages={1--19},
  year={2005},
  doi={10.1007/s00026-005-0237-z}
}
@inproceedings{yi2025bipia,
  title={Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models},
  author={Yi, Jingwei and Xie, Yueqi and Zhu, Bin and Kiciman, Emre and Sun, Guangzhong and Xie, Xing and Wu, Fangzhao},
  booktitle={Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)},
  year={2025},
  doi={10.1145/3690624.3709179},
  eprint={2312.14197},
  archivePrefix={arXiv}
}
@inproceedings{liu2024formalizing,
  title={Formalizing and Benchmarking Prompt Injection Attacks and Defenses},
  author={Liu, Yupei and Jia, Yuqi and Geng, Runpeng and Jia, Jinyuan and Gong, Neil Zhenqiang},
  booktitle={USENIX Security Symposium},
  year={2024},
  eprint={2310.12815},
  archivePrefix={arXiv}
}
@inproceedings{liu2025datasentinel,
  title={{DataSentinel}: A Game-Theoretic Detection of Prompt Injection Attacks},
  author={Liu, Yupei and Jia, Yuqi and Jia, Jinyuan and Song, Dawn and Gong, Neil Zhenqiang},
  booktitle={IEEE Symposium on Security and Privacy (S\&P)},
  year={2025},
  eprint={2504.11358},
  archivePrefix={arXiv}
}
@inproceedings{li2025piguard,
  title={{PIGuard}: Prompt Injection Guardrail via Mitigating Overdefense for Free},
  author={Li, Hao and Liu, Xiaogeng and Zhang, Ning and Xiao, Chaowei},
  booktitle={Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages={30420--30437},
  year={2025}
}
@article{li2024injecguard,
  title={{InjecGuard}: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models},
  author={Li, Hao and Liu, Xiaogeng},
  journal={arXiv preprint arXiv:2410.22770},
  year={2024}
}
@article{alon2023detecting,
  title={Detecting Language Model Attacks with Perplexity},
  author={Alon, Gabriel and Kamfonas, Michael},
  journal={arXiv preprint arXiv:2308.14132},
  year={2023}
}
@article{jain2023baseline,
  title={Baseline Defenses for Adversarial Attacks Against Aligned Language Models},
  author={Jain, Neel and Schwarzschild, Avi and Wen, Yuxin and Somepalli, Gowthami and Kirchenbauer, John and Chiang, Ping-yeh and Goldblum, Micah and Saha, Aniruddha and Geiping, Jonas and Goldstein, Tom},
  journal={arXiv preprint arXiv:2309.00614},
  year={2023}
}
@article{shi2025promptarmor,
  title={{PromptArmor}: Simple yet Effective Prompt Injection Defenses},
  author={Shi, Tianneng and Zhu, Kaijie and Wang, Zhun and Jia, Yuqi and Cai, Will and Liang, Weida and Wang, Haonan and Alzahrani, Hend and Lu, Joshua and Kawaguchi, Kenji and Alomair, Basel and Zhao, Xuandong and Wang, William Yang and Gong, Neil and Guo, Wenbo and Song, Dawn},
  journal={arXiv preprint arXiv:2507.15219},
  year={2025}
}
@inproceedings{jacob2025promptshield,
  title={{PromptShield}: Deployable Detection for Prompt Injection Attacks},
  author={Jacob, Dennis and Alzahrani, Hend and Hu, Zhanhao and Alomair, Basel and Wagner, David},
  booktitle={ACM Conference on Data and Application Security and Privacy (CODASPY)},
  year={2025},
  eprint={2501.15145},
  archivePrefix={arXiv}
}
@inproceedings{chen2025indirect,
  title={Can Indirect Prompt Injection Attacks Be Detected and Removed?},
  author={Chen, Yulin and Li, Haoran and Sui, Yuan and He, Yufei and Liu, Yue and Song, Yangqiu and Hooi, Bryan},
  booktitle={Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2025},
  eprint={2502.16580},
  archivePrefix={arXiv}
}
@article{choudhary2025how,
  title={How Not to Detect Prompt Injections with an {LLM}},
  author={Choudhary, Sarthak and Anshumaan, Divyam and Palumbo, Nils and Jha, Somesh},
  journal={arXiv preprint arXiv:2507.05630},
  year={2025}
}
@inproceedings{debenedetti2024agentdojo,
  title={{AgentDojo}: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for {LLM} Agents},
  author={Debenedetti, Edoardo and Zhang, Jie and Balunovi{\'c}, Mislav and Beurer-Kellner, Luca and Fischer, Marc and Tram{\`e}r, Florian},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track},
  year={2024},
  eprint={2406.13352},
  archivePrefix={arXiv}
}
@inproceedings{zhan2024injecagent,
  title={{InjecAgent}: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents},
  author={Zhan, Qiusi and Liang, Zhixiang and Ying, Zifan and Kang, Daniel},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2024},
  year={2024},
  eprint={2403.02691},
  archivePrefix={arXiv}
}
@inproceedings{zverev2025separate,
  title={Can {LLMs} Separate Instructions From Data? And What Do We Even Mean By That?},
  author={Zverev, Egor and Abdelnabi, Sahar and Tabesh, Soroush and Fritz, Mario and Lampert, Christoph H.},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2403.06833},
  archivePrefix={arXiv}
}
@inproceedings{abdelnabi2026llmail,
  title={{LLMail-Inject}: A Dataset from a Realistic Adaptive Prompt Injection Challenge},
  author={Abdelnabi, Sahar and Fay, Aideen and Salem, Ahmed and Zverev, Egor and Liao, Kai-Chieh and Liu, Chi-Huang and Kuo, Chun-Chih and Weigend, Jannis and Manlangit, Danyael and Apostolov, Alex and Umair, Haris and Donato, Jo{\~a}o and Kawakita, Masayuki and Mahboob, Athar and Bach, Tran Huu and Chiang, Tsun-Han and Cho, Myeongjin and Choi, Hajin and Kim, Byeonghyeon and Lee, Hyeonjin and Pannell, Benjamin and McCauley, Conor and Russinovich, Mark and Paverd, Andrew and Cherubin, Giovanni},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2026},
  year={2026},
  eprint={2506.09956},
  archivePrefix={arXiv}
}
@inproceedings{geng2026piarena,
  title={{PIArena}: A Platform for Prompt Injection Evaluation},
  author={Geng, Runpeng and Yin, Chenlong and Wang, Yanting and Chen, Ying and Jia, Jinyuan},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2026},
  eprint={2604.08499},
  archivePrefix={arXiv}
}
@article{hines2024spotlighting,
  title={Defending Against Indirect Prompt Injection Attacks With Spotlighting},
  author={Hines, Keegan and Lopez, Gary and Hall, Matthew and Zarfati, Federico and Zunger, Yonatan and Kiciman, Emre},
  journal={arXiv preprint arXiv:2403.14720},
  year={2024}
}
@inproceedings{chen2025struq,
  title={{StruQ}: Defending Against Prompt Injection with Structured Queries},
  author={Chen, Sizhe and Piet, Julien and Sitawarin, Chawin and Wagner, David},
  booktitle={USENIX Security Symposium},
  year={2025},
  eprint={2402.06363},
  archivePrefix={arXiv}
}
@inproceedings{chen2025secalign,
  title={{SecAlign}: Defending Against Prompt Injection with Preference Optimization},
  author={Chen, Sizhe and Zharmagambetov, Arman and Mahloujifar, Saeed and Chaudhuri, Kamalika and Wagner, David and Guo, Chuan},
  booktitle={ACM Conference on Computer and Communications Security (CCS)},
  year={2025},
  doi={10.1145/3719027.3744836},
  eprint={2410.05451},
  archivePrefix={arXiv}
}
@article{chen2025metasecalign,
  title={{Meta-SecAlign}: Training {LLMs} against Prompt Injection for Robust Agents},
  author={Chen, Sizhe and Zharmagambetov, Arman and Wagner, David and Guo, Chuan},
  journal={arXiv preprint arXiv:2507.02735},
  year={2025}
}
@article{wallace2024instruction,
  title={The Instruction Hierarchy: Training {LLMs} to Prioritize Privileged Instructions},
  author={Wallace, Eric and Xiao, Kai and Leike, Reimar and Weng, Lilian and Heidecke, Johannes and Beutel, Alex},
  journal={arXiv preprint arXiv:2404.13208},
  year={2024}
}
@inproceedings{chen2025defensivetokens,
  title={Defending Against Prompt Injection With a Few {DefensiveTokens}},
  author={Chen, Sizhe and Wang, Yizhu and Carlini, Nicholas and Sitawarin, Chawin and Wagner, David},
  booktitle={ICML 2025 Workshop on Reliable and Responsible Foundation Models},
  year={2025},
  eprint={2507.07974},
  archivePrefix={arXiv}
}
@article{nasr2025attacker,
  title={The Attacker Moves Second: Stronger Adaptive Attacks Bypass Defenses Against {LLM} Jailbreaks and Prompt Injections},
  author={Nasr, Milad and Carlini, Nicholas and Sitawarin, Chawin and Schulhoff, Sander V. and Hayes, Jamie and Ilie, Michael and Pluto, Juliette and Song, Shuang and Chaudhari, Harsh and Shumailov, Ilia and Thakurta, Abhradeep and Xiao, Kai Yuanqing and Terzis, Andreas and Tram{\`e}r, Florian},
  journal={arXiv preprint arXiv:2510.09023},
  year={2025}
}
@article{liu2026passing,
  title={Passing the Test You Trained On: Re-evaluating Prompt-Injection Detectors for {LLM} Agents},
  author={Liu, Zhuowen},
  journal={arXiv preprint arXiv:2610.03448},
  year={2026}
}
```
