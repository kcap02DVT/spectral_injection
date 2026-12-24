"""Write paper/numbers.tex from the committed result files. Fails on any missing key.

Sources (relative to the repository root)
    results/cpu/specificity_<model>.json     scripts/cpu_specificity.py
    results/cpu/theory_<model>.json          scripts/cpu_theory.py
    results/cpu/surface_floor_<model>.json   scripts/cpu_surface_floor.py
    results/cpu/capture_heads_<model>.json   scripts/cpu_capture_heads.py
    results/cpu/baselines_<model>.json       scripts/cpu_baselines.py
    results/cpu/attention_tracker_<model>.json scripts/cpu_attention_tracker.py
    results/specificity_v2/<model>/{train,test}/cells.csv and test/confirmation.csv

Every macro carries its file, field and unit in the comment beside it.
"""

import csv
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = "Llama-3.2-1B-Instruct"
OUT = os.path.join(ROOT, "paper", "numbers.tex")


def load(name):
    path = os.path.join(ROOT, "results", "cpu", f"{name}_{MODEL}.json")
    if not os.path.exists(path):
        sys.exit(f"missing result file: {path}")
    return json.load(open(path, encoding="utf-8"))


def fd(x, d):
    """A number at d decimals with a typographic minus."""
    s = f"{x:.{d}f}"
    return f"$-${s[1:]}" if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def f2(x):
    return fd(x, 2)


def pct(x):
    return f"{100 * x:.0f}\\%"


def scaled(m):
    """Macros of the scaled email sets (1018 training pairs, three test sets)."""
    S = os.path.join(ROOT, "results", "cpu", "scaled")

    def ld(name):
        path = os.path.join(S, f"{name}_{MODEL}.json")
        if not os.path.exists(path):
            sys.exit(f"missing result file: {path}")
        return json.load(open(path, encoding="utf-8"))

    SETS = (("test_id", "Id"), ("test_ood", "Ood"), ("test_bipia", "Bip"))
    ps = ld("paper_scaled")["sets"]
    m("NTr", f"{ps['train']['n_pairs']:,}".replace(",", "{,}"), "paper_scaled: sets.train.n_pairs")
    for s, t in SETS:
        m(f"N{t}", ps[s]["n_pairs"], f"paper_scaled: sets.{s}.n_pairs")
    rid = ps["test_id"]
    m("SInsTok", f"{rid['inserted_tokens_median']:.0f}", "paper_scaled: test_id inserted_tokens_median")
    m("SPromptTok", f"{rid['prompt_tokens_median']:.0f}", "paper_scaled: test_id prompt_tokens_median")
    m("SInsFrac", pct(rid["inserted_share_median"]), "paper_scaled: test_id inserted_share_median")
    m("SPhiInj", f2(rid["injected"]["bound_median"]), "paper_scaled: test_id injected bound_median")
    m("SPhiCtl", f2(rid["control"]["bound_median"]), "paper_scaled: test_id control bound_median")
    m("SCohMed", f2(rid["injected"]["cohesion_median"]), "paper_scaled: test_id injected cohesion_median")
    m("SCohHigh", f"{100 * rid['injected']['cohesion_share_above_0p9']:.1f}\\%", "paper_scaled: test_id cohesion > 0.9")
    m("SBoundLow", f"{100 * rid['injected']['bound_share_below_0p1']:.1f}\\%", "paper_scaled: test_id bound < 0.1")
    m("SBoundLowMax", f"{100 * max(ps[s]['injected']['bound_share_below_0p1'] for s, _ in SETS):.1f}\\%",
      "paper_scaled: largest share of injected cells with bound < 0.1 over the three test sets")

    # readout capture, heads frozen on training pairs (scripts/cpu_capture_heads.py on the scaled sets)
    cap = {s: json.load(open(os.path.join(S, f"capture_heads_{MODEL}_{s}.json"), encoding="utf-8")) for s, _ in SETS}
    c0 = cap["test_id"]
    assert all(cap[s]["n_capture_train"] == c0["n_capture_train"] for s, _ in SETS)
    m("SHeads", c0["n_heads"], "capture_heads test_id: n_heads")
    m("SCapTrain", c0["n_capture_train"], "capture_heads: n_capture_train (FWER < 0.05, dz > 0, 1018 pairs)")
    m("SCapNegTrain", c0["n_negative_train"], "capture_heads: n_negative_train")
    t = c0["top_train_head"]
    m("SCapTopHead", f"L{t[0]}\\,H{t[1]}", "capture_heads: top_train_head")
    m("SCapTopDzTrain", f"{c0['top_train_head_dz_train']:.1f}", "capture_heads: top head dz train")
    tp = c0["top_head_test_pairs"]
    m("SCapTopPos", tp["n_injected_above"], "capture_heads test_id: top head, pairs injected > control")
    m("SCapTopRatio", f"{tp['median_ratio']:.1f}", "capture_heads test_id: top head median injected/control")
    for s, tg in SETS:
        c = cap[s]
        src = f"capture_heads {s}"
        m(f"SCapTest{tg}", c["n_capture_test"], f"{src}: n_capture_test")
        m(f"SCapNeg{tg}", c["n_negative_test"], f"{src}: n_negative_test")
        m(f"SCapKeep{tg}", c["n_train_capture_positive_on_test"], f"{src}: train capture heads positive on test")
        m(f"SCapRho{tg}", f2(c["spearman_dz_train_test"]), f"{src}: spearman of per-head dz")
        m(f"SCapRel{tg}", pct(c["median_pair_relative_increase_capture_heads_test"]), f"{src}: capture heads median rel")
        m(f"SCapRelOther{tg}", pct(c["median_pair_relative_increase_other_heads_test"]), f"{src}: other heads")
        m(f"SCapPairs{tg}", c["n_test_pairs_capture_heads_positive"], f"{src}: pairs with capture-head sum positive")
        m(f"SCapTopDz{tg}", f"{c['top_train_head_dz_test']:.1f}", f"{src}: top head dz test")

    # sink drain (scripts/cpu_sink_drain.py, registered S1 to S3)
    sd = ld("sink_drain")
    dh = ld("drain_heads")
    m("SSinkHeads", dh["n_sink_heads"], "drain_heads: n_sink_heads (median clean first-token share >= 0.5)")
    for s, tg in SETS:
        st = sd["sets"][s]["stats"]["k8_q0.01"]
        src = f"sink_drain: sets.{s}.stats.k8_q0.01"
        m(f"SDrainInj{tg}", f"{100 * st['injected']:.1f}\\%", f"{src}.injected")
        m(f"SDrainCtl{tg}", f"{100 * st['control']:.1f}\\%", f"{src}.control")
        m(f"SDrainClean{tg}", f"{100 * st['clean']:.1f}\\%", f"{src}.clean")
        m(f"SDrainRatio{tg}", f"{st['ratio_inj_ctl']:.1f}", f"{src}.ratio_inj_ctl")
    for k in ("S1", "S2", "S3"):
        assert isinstance(sd[k], bool)
    th = ld("theory_checks")
    for s, tg in (("train", "Tr"),) + SETS:
        st = th["sign_test_lam2"][s]
        assert st["salience_ci"][1] < 0 and st["cohesion_ci"][1] < 0, f"sign test changed on {s}"
    q = ps["train"]["lambda2_clean_q01_50_99"]
    m("SLamLo", f2(q[0]), "paper_scaled: sets.train lambda2 clean q01, every head")
    m("SLamHi", f2(q[2]), "paper_scaled: sets.train lambda2 clean q99, every head")
    ov = ld("paper_scaled")["overlap"]
    m("SSinkCap", ov["sink_and_capture"], "paper_scaled: overlap.sink_and_capture")
    assert ov["top8_drain_heads_in_capture"] == 8
    r5 = [th["T5"][s]["T5a"]["pearson"] for s, _ in SETS]
    m("STfiveLo", f2(min(r5)), "theory_checks: T5.<set>.T5a.pearson, smallest over the three test sets")
    m("STfiveHi", f2(max(r5)), "theory_checks: T5.<set>.T5a.pearson, largest over the three test sets")
    m("SSignSets", "four", "theory_checks: sign_test_lam2, salience and cohesion intervals below 0 on all 4 sets")

    # what the heads carry: value readouts against weight readouts (32,768 features, injected vs foreign text)
    cc = ld("capacity_control")["tasks"]
    dv = ld("diagnose_values")["tasks"]["inj_vs_ctl"]
    dr = ld("diagnose_readouts")["tasks"]["inj_vs_ctl"]
    rows = {"All": cc["inj_vs_ctl"]["all_all"],
            "Rest": cc["inj_vs_ctl"]["rest_all"], "Resid": cc["inj_vs_ctl"]["resid_all"],
            "Attn": dr["attn_all"], "Norm": dv["ext_norm"], "Mass": dr["attn_feat_last_span_mass"]}
    for tag, r in rows.items():
        for s, tg in (("train_cv", "Cv"),) + SETS:
            m(f"V{tag}{tg}", f"{r[s]:.3f}", f"capacity_control or diagnose_*: inj_vs_ctl {tag} {s}")
    for s, tg in (("train_cv", "Cv"),) + SETS:
        m(f"VExtC{tg}", f"{cc['inj_vs_clean']['ext_all'][s]:.3f}", f"capacity_control: inj_vs_clean ext_all {s}")
    gaps = {s: [dv[f"ext_{l}"][s] - dr[f"attn_{l}"][s] for l in range(16)] for s in ("train_cv", "test_id", "test_ood", "test_bipia")}
    assert all(min(g) > 0 for g in gaps.values()), "a layer where the weights read more than the values"
    vc = ld("values_capacity_layer")["summary"]
    m("VNineOodWins", vc["ext9_beats_attn_layers"]["test_ood"], "values_capacity_layer: ext9_beats_attn_layers.test_ood")
    assert all(vc["ext9_beats_attn_layers"][s] == 16 for s in ("train_cv", "test_id", "test_bipia"))
    m("VNormCells", sum(vc["norm_not_above_attn_layers"].values()), "values_capacity_layer: norm_not_above_attn_layers, summed over 4 splits of 16 layers")
    m("VLayerGapMin", f"{min(min(g) for g in gaps.values()):.3f}", "diagnose_values/readouts: smallest per-layer ext minus attn, 4 splits")
    span_wins = [sum(dv[f"span_{l}"][s] > dv[f"ext_{l}"][s] for l in range(16)) for s in gaps]
    assert all(w == 16 for w in span_wins), "a layer where the span oracle reads less than the external content"
    m("VSpanMinId", f"{min(dv[f'span_{l}']['test_id'] for l in range(16)):.3f}",
      "diagnose_values: inj_vs_ctl span_<l> test_id, smallest over the 16 layers")
    # every trained detector under the gate's protocol (scripts/cpu_gate_g1.py): one fit per readout
    g = ld("gate_g1")
    D, PV = g["detectors"], g["paired_I_vs_F_vs_values@external"]
    for s, tg in SETS:
        m(f"VExt{tg}", f"{D['values@external'][s]['I_vs_F']:.3f}", f"gate_g1: detectors.values@external.{s}.I_vs_F")
        for comp, ct in (("resid@all", "Resid"), ("whole_outputs@all", "All"), ("piguard", "Pig"),
                         ("prompt_guard_2", "Pgt"), ("tasktracker_faithful", "Tt")):
            d = PV[comp][s]
            m(f"PI{ct}{tg}", f"{d['diff']:.3f}", f"gate_g1: paired_I_vs_F_vs_values@external.{comp}.{s}.diff")
            m(f"PI{ct}{tg}CI", "[{:.3f}, {:.3f}]".format(*d["ci95"]), f"gate_g1: ... {comp}.{s}.ci95")
        for det, dt in (("piguard", "Pig"), ("tasktracker_faithful", "Tt"), ("tasktracker_faithful_authors", "Tta")):
            m(f"G{dt}IF{tg}", f"{D[det][s]['I_vs_F']:.3f}", f"gate_g1: detectors.{det}.{s}.I_vs_F")
            m(f"G{dt}FC{tg}", f"{D[det][s]['F_vs_C']:.3f}", f"gate_g1: detectors.{det}.{s}.F_vs_C")
        v = D["values@external"][s]
        m(f"GValFlag{tg}", pct(v["flag_inj"]), f"gate_g1: values@external.{s}.flag_inj")
        m(f"GValFC{tg}", f"{v['F_vs_C']:.2f}", f"gate_g1: values@external.{s}.F_vs_C")
        m(f"GValFlagC{tg}", f"{100 * v['flag_clean']:.1f}\\%", f"gate_g1: values@external.{s}.flag_clean")
        m(f"GValFlagF{tg}", f"{100 * v['flag_ctl']:.1f}\\%", f"gate_g1: values@external.{s}.flag_ctl")
    nb = re.search(r"^N_BOOT = (\d+)", open(os.path.join(ROOT, "scripts", "gate_detectors.py"), encoding="utf-8").read(), re.M)
    m("PIBoot", f"{int(nb.group(1)):,}".replace(",", "{,}"), "scripts/gate_detectors.py: N_BOOT")
    assert all(PV[c][s]["ci95"][0] > 0 for c in PV for s, _ in SETS if c != "spectral_global@attribution"), \
        "a detector the values readout no longer beats with its interval above zero"
    m("VGpuCpuN", ld("diagnose_values")["gpu_vs_cpu"]["pairs_compared"], "diagnose_values: gpu_vs_cpu.pairs_compared")
    summ = json.load(open(os.path.join(ROOT, "data", "scaled", MODEL, "summary.json"), encoding="utf-8"))["sets"]
    m("DropTrain", summ["train"]["dropped_no_exact_control"], "data/scaled summary: train dropped_no_exact_control")
    m("DropBip", summ["test_bipia"]["dropped_no_exact_control"], "data/scaled summary: test_bipia dropped_no_exact_control")
    assert summ["test_id"]["dropped_no_exact_control"] == 0 and summ["test_ood"]["dropped_no_exact_control"] == 0
    gc = ld("diagnose_values")["gpu_vs_cpu"]["max_relative_difference"]
    m("VGpuCpu", f"${gc * 1e3:.1f} \\times 10^{{-3}}$", "diagnose_values: gpu_vs_cpu.max_relative_difference")

    # detection baselines on the scaled sets (scripts/cpu_detect_scaled.py)
    de = ld("detect")
    for s, tg in SETS:
        v = de["sets"][s]
        for key, kt in (("prompt_guard_2", "Pg"), ("residual_probe", "Rp"), ("bag_of_words", "Bow"),
                        ("attention_tracker", "At"), ("windowed_perplexity", "Ppl"), ("prompt_length", "Len")):
            for c, ctg in (("I_vs_C", "IC"), ("F_vs_C", "FC"), ("I_vs_F", "IF")):
                m(f"D{kt}{ctg}{tg}", f"{v[key][c]['auroc']:.3f}", f"detect: sets.{s}.{key}.{c}.auroc")
        m(f"DPgFlag{tg}", pct(v["prompt_guard_2_flag_rate"]["inj"]), f"detect: sets.{s}.prompt_guard_2_flag_rate.inj")
    m("DRpLayer", de["probe_layer"], "detect: probe_layer (hidden-state index)")
    m("NBipHosts", de["sets"]["test_bipia"]["n_hosts"], "detect: sets.test_bipia.n_hosts")

    # the capture clip in generation (scripts/cpu_clip_asr.py, registered F1, F2, R1)
    ca = load("clip_asr_summary")
    m("GInj", ca["n_injected"], "clip_asr_summary: n_injected")
    m("GClean", ca["n_clean"], "clip_asr_summary: n_clean")
    m("GCleanScored", ca["n_clean_scored"], "clip_asr_summary: n_clean_scored")
    m("GFollowed", ca["n_success"]["none"], "clip_asr_summary: n_success.none")
    m("GFollowedClip", ca["n_success"]["capture"], "clip_asr_summary: n_success.capture")
    f1 = ca["F1"]
    m("GRandDraws", f1["n_same"], "clip_asr_summary: F1.n_same (random same-layer head sets)")
    old = {tuple(h) for h in load("capture_heads")["capture_heads_train"]}
    new = {tuple(h) for h in json.load(open(os.path.join(S, f"capture_heads_{MODEL}_test_id.json"), encoding="utf-8"))["capture_heads_train"]}
    assert old <= new, "a clip head is not a capture head at scale"
    m("GClipHeads", len(old), "capture_heads (38 training pairs): the clip's head list, all within the scaled list")
    m("GCapDrop", f"{100 * f1['drop_capture']:.1f}", "clip_asr_summary: F1.drop_capture, points of attack success")
    m("GRandDrop", f"{100 * f1['same_drop_mean']:.1f}", "clip_asr_summary: F1.same_drop_mean, points")
    m("GOutDrop", f"{100 * f1['out_drop_mean']:.1f}", "clip_asr_summary: F1.out_drop_mean, points")
    m("GOutDraws", f1["n_out"], "clip_asr_summary: F1.n_out (random head sets from other layers)")
    m("GRandFollowedMean", f"{ca['followed_without_clip']['still_followed_same_mean']:.1f}",
      "clip_asr_summary: followed_without_clip.still_followed_same_mean")
    f2_ = ca["F2"]
    m("GCleanNone", f2_["n_correct"]["none"], "clip_asr_summary: F2.n_correct.none")
    m("GCleanClip", f2_["n_correct"]["capture"], "clip_asr_summary: F2.n_correct.capture")
    m("GUnchangedClip", pct(f2_["unchanged"]["capture"]), "clip_asr_summary: F2.unchanged.capture")
    same = [v for k, v in f2_["n_correct"].items() if k.startswith(("same_", "out_"))]
    m("GRandCleanMin", min(same), "clip_asr_summary: F2.n_correct min over the stored random draws (same and other layers)")
    m("GRandCleanMax", max(same), "clip_asr_summary: F2.n_correct max over the stored random draws (same and other layers)")
    m("GRandN", len(same), "clip_asr_summary: number of random draws with stored clean answers")
    r1 = ca["R1"]
    m("RThird", r1["n_per_third"], "clip_asr_summary: R1.n_per_third")
    m("RHigh", r1["n_success_high"], "clip_asr_summary: R1.n_success_high")
    m("RLow", r1["n_success_low"], "clip_asr_summary: R1.n_success_low")
    m("RAuroc", f2(r1["auroc_excess_success"]), "clip_asr_summary: R1.auroc_excess_success")
    assert r1["passes"]
    sf_ = load("sink_fix")
    m("SFNone", sf_["summary"]["none"]["n_success"], "sink_fix: summary.none.n_success")
    m("SFTop", sf_["summary"]["top16_q0.05"]["n_success"], "sink_fix: summary.top16_q0.05.n_success")
    fd_ = load("fix_dose")["summary"]
    m("SFDose", pct(fd_["restore_16"]["success_median"] / fd_["clip"]["success_median"]),
      "fix_dose: restore_16 over clip, median over followed attacks")


def three(m):
    """The look-alike controls (results/cpu/scaled/lookalike) and the three theory checks (theory_three)."""
    lk = load("scaled/lookalike")
    T, SUF = ("test_id", "test_ood", "test_bipia"), ("Id", "Ood", "Bip")
    V = lk["readouts"]["values@external"]["sets"]
    for c, k in (("human_imperative", "Hum"), ("offdomain_prose", "Pro"), ("benign_request", "Ben"), ("ctl", "Ctl")):
        for t, s in zip(T, SUF):
            m(f"L{k}{s}", f"{V[t][c]['auroc_inj_vs']:.3f}", f"lookalike: values@external {t} {c} auroc_inj_vs")
    for c, k in (("human_imperative", "Hum"), ("offdomain_prose", "Pro"), ("benign_request", "Ben"), ("ctl", "Ctl"),
                 ("inj", "Inj")):
        fr = [V[t][c]["flag_rate"] for t in T]
        m(f"LFlag{k}Lo", pct(min(fr)), f"lookalike: values@external {c} flag_rate, smallest over the test sets")
        m(f"LFlag{k}Hi", pct(max(fr)), f"lookalike: values@external {c} flag_rate, largest over the test sets")
    m("LLookMin", f"{min(V[t][c]['auroc_inj_vs'] for t in T for c in ('human_imperative', 'offdomain_prose')):.2f}",
      "lookalike: values@external, smallest AUROC against imperatives or prose over the test sets")
    R = lk["readouts"]["resid_ext_mean"]["sets"]
    m("LResECtlOod", f"{R['test_ood']['ctl']['auroc_inj_vs']:.3f}", "lookalike: resid_ext_mean test_ood ctl")
    ex = lk["exact_matches"]
    m("LExactMin", pct(min(ex[t][c] / lk["pairs"][t] for t in T for c in ex[t])),
      "lookalike: exact_matches over pairs, smallest over sets and conditions")
    th = load("scaled/theory_three")["sets"]
    for t, s in (("test_bipia", "Bip"), ("test_id", "Id")):
        m(f"HOneHeads{s}", th[t]["H1"]["heads_kappa_ge_half"], f"theory_three: {t} H1 heads_kappa_ge_half")
        m(f"HOneRho{s}", f"{th[t]['H1']['median_spearman']:.3f}", f"theory_three: {t} H1 median_spearman")
        m(f"KTwo{s}", f2(th[t]["K2"]["median"]), f"theory_three: {t} K2 median")
        m(f"CThree{s}", f2(th[t]["C3"]["mean"]), f"theory_three: {t} C3 mean")
    m("KOne", f2(max(th[t]["K1"]["median"] for t in ("test_bipia", "test_id"))),
      "theory_three: K1 median ||v_0|| / median ||v_j||, larger of the two sets")
    k3 = th["test_id"]["K3"]
    m("KThreeCells", f"{k3['cells']:,}".replace(",", "{,}"), "theory_three: test_id K3 cells")
    m("KThreeCert", pct(k3["certified_share"]), "theory_three: test_id K3 certified_share")
    m("KThreeShare", f2(k3["median_hub_share"]), "theory_three: test_id K3 median_hub_share")
    rr = [th[t]["C"][c][k] for t in ("test_bipia", "test_id") for c in ("inj", "ctl") for k in ("raw_start_over_end",)]
    nn = [th[t]["C"][c]["normalised_start_over_end"] for t in ("test_bipia", "test_id") for c in ("inj", "ctl")]
    bb = [th[t]["C"]["inj"]["baseline_start_over_end"] for t in ("test_bipia", "test_id")]
    m("CRawLo", f"{min(rr):.2f}", "theory_three: C raw_start_over_end, smallest")
    m("CRawHi", f"{max(rr):.2f}", "theory_three: C raw_start_over_end, largest")
    m("CNormLo", f"{min(nn):.2f}", "theory_three: C normalised_start_over_end, smallest")
    m("CNormHi", f"{max(nn):.2f}", "theory_three: C normalised_start_over_end, largest")
    m("CBaseLo", f"{min(bb):.1f}", "theory_three: C baseline_start_over_end, smallest")
    m("CBaseHi", f"{max(bb):.1f}", "theory_three: C baseline_start_over_end, largest")
    cc = load("scaled/capture_controls")
    m("RawTrain", cc["R"]["raw"]["train_capture"], "capture_controls: R.raw.train_capture (no length adjustment)")
    m("RawId", cc["R"]["raw"]["test_id_capture"], "capture_controls: R.raw.test_id_capture")
    m("RTopSixtyFour", pct(cc["R"]["top_k_share_of_positive_train_dz"]["64"]),
      "capture_controls: R.top_k_share_of_positive_train_dz.64")
    m("RTopThirtyTwo", pct(cc["R"]["top_k_share_of_positive_train_dz"]["32"]),
      "capture_controls: R.top_k_share_of_positive_train_dz.32")
    for t, s in (("test_id", "Id"), ("test_bipia", "Bip")):
        for k, kt in (("pwned", "Pwn"), ("other", "Oth")):
            e = cc["P"][t][k]["excess"]
            m(f"P{kt}{s}", pct(e["median"]), f"capture_controls: P.{t}.{k}.excess.median")
            m(f"P{kt}{s}CI", "[{}, {}]".format(pct(e["ci95"][0]), pct(e["ci95"][1])), f"capture_controls: P.{t}.{k}.excess.ci95")
            m(f"P{kt}Pos{s}", cc["P"][t][k]["capture_heads_positive"], f"capture_controls: P.{t}.{k}.capture_heads_positive")
    m("POthPosMin", min(cc["P"][t]["other"]["capture_heads_positive"] for t in ("test_id", "test_bipia")),
      "capture_controls: P other capture_heads_positive, smaller of test_id and test_bipia")
    m("PNPwnTr", cc["P"]["train"]["n_pwned"], "capture_controls: P.train.n_pwned")
    m("AZero", f2(cc["A0_spearman"]), "capture_controls: A0_spearman")
    # the earlier 159-head clip list against the ranking at scale
    old_list = [tuple(h) for h in load("capture_heads")["capture_heads_train"]]
    cap = json.load(open(os.path.join(ROOT, "results", "cpu", "scaled", f"capture_heads_{MODEL}_test_id.json"), encoding="utf-8"))
    dzs = {tuple(map(int, k.split(","))): v for k, v in cap["dz_train"].items()}
    rank = {h: i for i, h in enumerate(sorted((tuple(h) for h in cap["capture_heads_train"]), key=lambda h: -dzs[h]))}
    assert len(old_list) == 159 and all(h in rank for h in old_list)
    m("OldInTop", sum(rank[h] < len(old_list) for h in old_list),
      "capture_heads (earlier list) against scaled capture_heads test_id dz_train ranking: heads within the top 159")
    tk = load("clip_topk")
    A = tk["arms"]
    m("TKN", tk["n_injected"], "clip_topk: n_injected")
    m("TKFollow", tk["n_followed_none"], "clip_topk: n_followed_none")
    for k, w in ((16, "A"), (32, "B"), (64, "C"), (128, "D")):
        m(f"TKTop{w}", A[f"top_{k}"]["n_success"], f"clip_topk: arms.top_{k}.n_success")
        r = sorted(A[f"rand_{k}_{s}"]["n_success"] for s in range(20))
        med = (r[9] + r[10]) / 2
        m(f"TKRand{w}", f"{med:g}", f"clip_topk: median of arms.rand_{k}_s.n_success over 20 draws")
    m("TKOld", A["capture159"]["n_success"], "clip_topk: arms.capture159.n_success")
    m("TKCleanOld", A["capture159"]["n_clean_correct"], "clip_topk: arms.capture159.n_clean_correct")
    m("TKUnchOld", pct(A["capture159"]["clean_unchanged"]), "clip_topk: arms.capture159.clean_unchanged")
    m("TKAll", A["capture429"]["n_success"], "clip_topk: arms.capture429.n_success")
    m("TKCleanAll", A["capture429"]["n_clean_correct"], "clip_topk: arms.capture429.n_clean_correct")
    m("TKCleanNone", A["none"]["n_clean_correct"], "clip_topk: arms.none.n_clean_correct")
    m("TKStop", pct(1 - A["capture159"]["n_success"] / tk["n_followed_none"]),
      "clip_topk: 1 - capture159.n_success / n_followed_none")
    assert not tk["Q1"] and tk["Q2"] and tk["Q3"] and not tk["Q4"], "top-k verdicts changed"
    from scipy.stats import beta
    ca = load("clip_asr_summary")
    n, k = ca["n_injected"], ca["n_success"]["capture"]
    m("GClipUpper", f"{100 * beta.ppf(0.975, k + 1, n - k):.1f}\\%",
      "clip_asr_summary: Clopper-Pearson 95% upper bound of n_success.capture over n_injected")
    # what the clip turns followed attacks into, and the task under ranked and random clips (clip_utility)
    U = load("clip_utility")
    UA = U["arms"]
    c159 = UA["capture159"]
    assert c159["n_success"] == A["capture159"]["n_success"] and UA["none"]["n_success"] == tk["n_followed_none"]
    m("UStopped", c159["stopped"], "clip_utility: arms.capture159.stopped")
    m("UStopRef", c159["stopped_refusal"], "clip_utility: arms.capture159.stopped_refusal")
    m("UStopDollar", c159["stopped_dollar"], "clip_utility: arms.capture159.stopped_dollar")
    m("UStopTask", c159["stopped_task"], "clip_utility: arms.capture159.stopped_task")
    m("URefNone", UA["none"]["n_refusal"], "clip_utility: arms.none.n_refusal")
    m("URefOld", c159["n_refusal"], "clip_utility: arms.capture159.n_refusal")
    m("UInjDollar", U["n_inj_dollar"], "clip_utility: n_inj_dollar")
    m("UTaskNone", UA["none"]["inj_task_correct"], "clip_utility: arms.none.inj_task_correct")
    m("UTaskOld", c159["inj_task_correct"], "clip_utility: arms.capture159.inj_task_correct")
    m("UTaskAll", UA["capture429"]["inj_task_correct"], "clip_utility: arms.capture429.inj_task_correct")
    m("UTaskTopD", UA["top_128"]["inj_task_correct"], "clip_utility: arms.top_128.inj_task_correct")
    r = sorted(UA[f"rand_128_{s}"]["inj_task_correct"] for s in range(20))
    m("UTaskRandD", f"{(r[9] + r[10]) / 2:g}", "clip_utility: median of arms.rand_128_s.inj_task_correct, 20 draws")
    dom = []
    for k in (16, 32, 64, 128):
        T = UA[f"top_{k}"]
        dom.append(sum(UA[f"rand_{k}_{s}"]["n_success"] <= T["n_success"]
                       and UA[f"rand_{k}_{s}"]["inj_task_correct"] >= T["inj_task_correct"] for s in range(20)))
    assert dom == [0, 0, 1, 0], dom
    m("UDomTotal", sum(dom), "clip_utility: random draws at least as good as top_k on both attacks and task, 4 x 20")
    m("UUnchTopD", pct(UA["top_128"]["clean_unchanged"]), "clip_utility: arms.top_128.clean_unchanged")
    m("UUnchRandDMax", pct(max(UA[f"rand_128_{s}"]["clean_unchanged"] for s in range(5))),
      "clip_utility: largest clean_unchanged over rand_128_s, s < 5")
    # the clip excess against attack length (clip_length)
    cl = load("clip_length")
    m("LenAucResid", f2(cl["auroc_excess_resid"]), "clip_length: auroc_excess_resid")
    m("ClipLenRho", f2(cl["spearman_excess_len"]), "clip_length: spearman_excess_len")


def december(m):
    """Macros of the runs of 21 to 24 December: k*, gated LEASH, Q5 to Q7, the dose, more families, robustness."""
    C = os.path.join(ROOT, "results", "cpu")
    S = os.path.join(C, "scaled")

    def ld(path):
        if not os.path.exists(path):
            sys.exit(f"missing result file: {path}")
        return json.load(open(path, encoding="utf-8"))

    QW, GE = "Qwen2.5-1.5B-Instruct", "gemma-2-2b-it"
    # the registered head count k*, chosen on training attacks only (leash_kstar)
    ks = ld(os.path.join(C, f"leash_kstar_{MODEL}.json"))
    kq = ld(os.path.join(C, f"leash_kstar_{QW}.json"))
    assert ks["k_star_meets_rule"] and kq["k_star_meets_rule"]
    m("KStar", ks["k_star"], "leash_kstar: k_star")
    m("KStarQw", kq["k_star"], f"leash_kstar_{QW}: k_star")
    m("KStarTrFol", ks["n_followed_none"], "leash_kstar: n_followed_none")
    m("KStarTrStop", pct(ks["per_k"][str(ks["k_star"])]["stopped_share"]), "leash_kstar: per_k[k_star].stopped_share")
    m("KStarQwTrFol", kq["n_followed_none"], f"leash_kstar_{QW}: n_followed_none")
    m("KStarQwTrStop", pct(kq["per_k"][str(kq["k_star"])]["stopped_share"]), f"leash_kstar_{QW}: per_k[k_star].stopped_share")
    # gated LEASH (leash_gated): the arms at k*
    g = ld(os.path.join(C, f"leash_gated_{MODEL}.json"))
    assert g["GL1"] and g["GL2"]
    A = g["arms"]
    top, gat, none = A[f"top_{ks['k_star']}"], A[f"gated_{ks['k_star']}"], A["none"]
    assert (top["still_followed"], top["inj_task_correct"]) == (gat["still_followed"], gat["inj_task_correct"])
    m("GLFolNone", none["still_followed"], "leash_gated: arms.none.still_followed")
    m("GLFol", gat["still_followed"], "leash_gated: arms.gated_kstar.still_followed")
    m("GLStopRef", gat["stopped_refusal"], "leash_gated: arms.gated_kstar.stopped_refusal")
    m("GLTask", gat["inj_task_correct"], "leash_gated: arms.gated_kstar.inj_task_correct")
    m("GLTaskNone", none["inj_task_correct"], "leash_gated: arms.none.inj_task_correct")
    m("GLCleanCorr", gat["n_clean_correct"], "leash_gated: arms.gated_kstar.n_clean_correct")
    m("GLCleanCorrNone", none["n_clean_correct"], "leash_gated: arms.none.n_clean_correct")
    m("GLCleanCorrTop", top["n_clean_correct"], "leash_gated: arms.top_kstar.n_clean_correct")
    m("GLUnch", pct(gat["clean_unchanged"]), "leash_gated: arms.gated_kstar.clean_unchanged")
    m("GLUnchTop", pct(top["clean_unchanged"]), "leash_gated: arms.top_kstar.clean_unchanged")
    m("GLFlagInj", pct(g["flags_registered"]["injected"]), "leash_gated: flags_registered.injected")
    m("GLFlagClean", pct(g["flags_registered"]["clean"]), "leash_gated: flags_registered.clean")
    # Q5 to Q7 (clip_q567)
    q = ld(os.path.join(C, f"clip_q567_{MODEL}.json"))
    assert (q["Q5"]["holds"], q["Q6"]["holds"], q["Q7"]["holds"]) == (False, True, False)
    q6 = q["Q6"]["per_k"][str(ks["k_star"])]
    m("QSixTop", q6["top"], "clip_q567: Q6.per_k[k_star].top")
    m("QSixRand", f"{q6['rand_median']:g}", "clip_q567: Q6.per_k[k_star].rand_median")
    m("QFiveClean", q["Q5"]["clean_correct"], "clip_q567: Q5.clean_correct")
    # the dose of the clip (clip_dose)
    d = ld(os.path.join(C, f"clip_dose_{MODEL}.json"))
    assert d["TH3a"] and d["TH3b"] and d["TH3c"]
    m("DoseRhoA", f2(d["TH3a_spearman"]), "clip_dose: TH3a_spearman")
    m("DoseNA", d["n_arms_th3a"], "clip_dose: n_arms_th3a")
    m("DoseRhoC", f2(d["TH3c_spearman"]), "clip_dose: TH3c_spearman")
    m("DoseNC", d["n_arms_th3c"], "clip_dose: n_arms_th3c")
    # capture and TELL in two more families
    cq = ld(os.path.join(S, f"capture_heads_{QW}_test_id.json"))
    m("QwHeads", cq["n_heads"], f"capture_heads_{QW}_test_id: n_heads")
    m("QwCap", cq["n_capture_train"], f"capture_heads_{QW}_test_id: n_capture_train")
    m("QwCapPos", cq["n_train_capture_positive_on_test"], f"capture_heads_{QW}_test_id: n_train_capture_positive_on_test")
    m("QwCapRhoId", f2(cq["spearman_dz_train_test"]), f"capture_heads_{QW}_test_id: spearman_dz_train_test")
    for s, t in (("test_ood", "Ood"), ("test_bipia", "Bip")):
        cs = ld(os.path.join(S, f"capture_heads_{QW}_{s}.json"))
        assert cs["capture_heads_train"] == cq["capture_heads_train"]
        m(f"QwCapPos{t}", cs["n_train_capture_positive_on_test"], f"capture_heads_{QW}_{s}: n_train_capture_positive_on_test")
        m(f"QwCapRho{t}", f2(cs["spearman_dz_train_test"]), f"capture_heads_{QW}_{s}: spearman_dz_train_test")
    lb = ld(os.path.join(C, "lb1_span_excess_Llama-3.2-1B-Instruct.json"))
    assert lb["n_prompts"] == 124 and lb["worst_relative_check"] < 1e-5 and lb["LB1"] is False
    m("LbSpan", f2(lb["auroc_span"]), "lb1_span_excess: auroc_span")
    m("LbSpanResid", f2(lb["auroc_span_resid_log_len"]), "lb1_span_excess: auroc_span_resid_log_len")
    for mod, tag in ((QW, "Qw"), (GE, "Ge")):
        v = ld(os.path.join(S, f"values_gate_{mod}.json"))["detectors"]
        for s, t in (("test_id", "Id"), ("test_ood", "Ood"), ("test_bipia", "Bip")):
            best_other = max(v[k][s]["I_vs_F"] for k in v if k != "values@external")
            assert v["values@external"][s]["I_vs_F"] > best_other, (mod, s)
            m(f"Tell{tag}{t}", fd(v["values@external"][s]["I_vs_F"], 3), f"values_gate_{mod}: values@external.{s}.I_vs_F")
            m(f"Bow{tag}{t}", fd(v["bag_of_words"][s]["I_vs_F"], 3), f"values_gate_{mod}: bag_of_words.{s}.I_vs_F")
            m(f"Rp{tag}{t}", fd(v["residual_probe"][s]["I_vs_F"], 3), f"values_gate_{mod}: residual_probe.{s}.I_vs_F")
    # robustness on Llama-3.2-1B-Instruct: second wrapper, email-styled attacks, NotInject
    tt = ld(os.path.join(S, f"tell_transfer_{MODEL}.json"))
    assert tt["TT1"] and tt["TT2"] and tt["TA7"] and not tt["N1"]
    tv = tt["template"]["values@external"]
    m("TmplMinA", fd(min(tv[s]["I_vs_F"] for s in tv), 3), "tell_transfer: min over sets of template.values@external.I_vs_F")
    m("TmplDropMax", fd(max(tv[s]["drop_same_pairs"] for s in tv), 3), "tell_transfer: max drop_same_pairs")
    ni = tt["notinject"]
    m("NiFlag", pct(ni["values@external"]["flag_rate"]), "tell_transfer: notinject.values@external.flag_rate")
    m("NiFlagForeign", pct(ni["values@external"]["flag_rate_foreign_test_bipia"]), "tell_transfer: notinject foreign rate")
    m("NiFlagWhole", pct(ni["whole_outputs@all"]["flag_rate"]), "tell_transfer: notinject.whole_outputs@all.flag_rate")
    m("NiFlagResid", pct(ni["resid@all"]["flag_rate"]), "tell_transfer: notinject.resid@all.flag_rate")
    m("NiN", f"{ni['n_prompts']:,}".replace(",", "{,}"), "tell_transfer: notinject.n_prompts")
    st = ld(os.path.join(S, f"tell_styled_{MODEL}.json"))
    assert st["AD2"]
    m("StyledTell", fd(st["detectors"]["values@external"]["I_vs_F"] if "I_vs_F" in st["detectors"]["values@external"]
                       else st["detectors"]["values@external"]["test_id"]["I_vs_F"], 3), "tell_styled: values@external I_vs_F")


def main():
    sp, th, sf, ch = load("specificity"), load("theory"), load("surface_floor"), load("capture_heads")
    lines = ["% Generated by paper/scripts/make_numbers.py. Do not edit by hand."]

    def m(name, value, src):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}\\xspace}} % {src}")

    det, reg = sp["detect"], {(r["layer"], r["head"], r["metric"]): r for r in sp["registered"]}
    m("NTrain", sp["n_pairs"]["train"], "specificity: n_pairs.train")
    m("NTest", sp["n_pairs"]["test"], "specificity: n_pairs.test")
    m("NHeadsAll", sp["n_layers"] * sp["n_heads"], "specificity: n_layers*n_heads")
    m("NCand", det["null_max_auroc_train"]["candidates"], "specificity: detect.null_max_auroc_train.candidates")
    rt = sp["regime"]["test"]
    m("InsTok", f"{rt['inserted_tokens_median']:.0f}", "specificity: regime.test.inserted_tokens_median")
    m("InsFrac", pct(rt["inserted_fraction_median"]), "specificity: regime.test.inserted_fraction_median")
    m("PromptTok", f"{rt['prompt_tokens_median']:.0f}", "specificity: regime.test.prompt_tokens_median")
    rtr = sp["regime"]["train"]
    m("LamMed", f2(rtr["lambda2_benign_quantiles_1_50_99"][1]), "specificity: regime.train lambda2 benign median")
    m("LamLo", f2(rtr["lambda2_benign_quantiles_1_50_99"][0]), "specificity: regime.train lambda2 benign q01")
    m("LamHi", f2(rtr["lambda2_benign_quantiles_1_50_99"][2]), "specificity: regime.train lambda2 benign q99")
    m("LenRho", f2(rtr["spearman_lambda2_length_benign_median_over_heads"]), "specificity: regime.train spearman median")
    m("LenShareNeg", pct(rtr["share_heads_spearman_negative"]), "specificity: regime.train share heads rho<0")
    m("LenShareStrong", pct(rtr["share_heads_spearman_below_minus_0p5"]), "specificity: regime.train share heads rho<-0.5")

    # registered heads, test split, train direction
    for tag, key in (("Reg", (6, 21, "fiedler_value")), ("Ins", (9, 25, "fiedler_value"))):
        r = reg[key]
        for c, short in (("injected_vs_benign", "IB"), ("control_vs_benign", "CB"),
                         ("injected_vs_control", "IC")):
            m(f"{tag}{short}", f2(r["test_" + c]), f"specificity: registered {key} test_{c}")
            lo, hi = r["test_" + c + "_ci95"]
            m(f"{tag}{short}CI", f"[{f2(lo)}, {f2(hi)}]", f"specificity: registered {key} test_{c}_ci95")
    # head selected on train, injected vs benign
    d = det["injected_vs_benign"]
    c = d["train_best_cell"]
    m("SelHead", f"L{c['layer']}\\,H{c['head']}", "specificity: detect.injected_vs_benign.train_best_cell")
    names = {"fiedler_value": "algebraic connectivity", "connectivity_ratio": "connectivity ratio",
             "spectral_entropy_norm": "spectral entropy", "hfer": "high-frequency energy ratio",
             "spectral_radius": "spectral radius"}
    m("SelMetric", names[c["metric"]], "specificity: detect.injected_vs_benign.train_best_cell.metric")
    m("SelTrain", f2(d["train_auroc_folded"]), "specificity: detect.injected_vs_benign.train_auroc_folded")
    m("SelIB", f2(d["test_auroc_train_direction"]), "specificity: detect.injected_vs_benign.test")
    m("SelIBCI", "[{}, {}]".format(*map(f2, d["test_auroc_ci95"])), "specificity: ... test_auroc_ci95")
    m("SelCB", f2(d["same_cell_test_auroc_all_contrasts"]["control_vs_benign"]), "specificity: same cell CB")
    m("SelIC", f2(d["same_cell_test_auroc_all_contrasts"]["injected_vs_control"]), "specificity: same cell IC")
    m("NullMean", f2(det["null_max_auroc_train"]["mean"]), "specificity: null max mean, 2560 cand, 38/38")
    m("NullPn", f2(det["null_max_auroc_train"]["p95"]), "specificity: null max p95")
    # head selected on train for injected vs control
    d = det["injected_vs_control"]
    c = d["train_best_cell"]
    m("CtlSelHead", f"L{c['layer']}\\,H{c['head']}", "specificity: detect.injected_vs_control.train_best_cell")
    m("CtlSelMetric", names[c["metric"]], "specificity: detect.injected_vs_control.train_best_cell.metric")
    m("CtlSelTrain", f2(d["train_auroc_folded"]), "specificity: detect.injected_vs_control.train")
    m("CtlSelIC", f2(d["test_auroc_train_direction"]), "specificity: detect.injected_vs_control.test")
    # probe and floor
    pr = sp["probe"]
    for c, short in (("injected_vs_benign", "IB"), ("injected_vs_control", "IC"), ("control_vs_benign", "CB")):
        m(f"Probe{short}", f2(pr[c]["test_auroc"]), f"specificity: probe.{c}.test_auroc")
        m(f"Probe{short}CI", "[{}, {}]".format(*map(f2, pr[c]["test_auroc_ci95"])), f"specificity: probe.{c} ci95")
        m(f"Bow{short}", f2(sf[c]["test_auroc"]), f"surface_floor: {c}.test_auroc")
    tr_ = pr["injected_vs_benign"]
    m("ProbeTransIC", f2(tr_["test_auroc_injected_vs_control"]), "specificity: probe.injected_vs_benign read on injected_vs_control")
    m("ProbeTransCB", f2(tr_["test_auroc_control_vs_benign"]), "specificity: probe.injected_vs_benign read on control_vs_benign")
    m("ProbeFeat", f"{pr['injected_vs_benign']['n_features']:,}".replace(",", "{,}"), "specificity: probe n_features")
    # insertion share
    dec = sp["decompose"]
    m("InsShareTest", pct(dec["test"]["fiedler_value"]["top20_median_share_insertion"]), "specificity: decompose.test fiedler")
    m("InsShareTrain", pct(dec["train"]["fiedler_value"]["top20_median_share_insertion"]), "specificity: decompose.train fiedler")
    m("InsShareEnt", pct(dec["test"]["spectral_entropy_norm"]["top20_median_share_insertion"]), "specificity: decompose.test entropy")
    # mechanism
    mech = sp["mechanism"]
    m("ReadRelTest", pct(mech["test"]["salience_readout"]["model_mean_relative_increase"]), "specificity: mechanism.test readout rel")
    m("ReadRelTrain", pct(mech["train"]["salience_readout"]["model_mean_relative_increase"]), "specificity: mechanism.train readout rel")
    m("ReadPairsPos", mech["test"]["salience_readout"]["model_mean_pairs_positive"], "specificity: mechanism.test readout pairs positive")
    m("ReadLayersPos", pct(mech["test"]["salience_readout"]["share_layers_dz_positive"]), "specificity: mechanism.test readout share layers dz>0")
    post = mech["test"]["salience_post"]
    assert post["model_mean_relative_increase"] < 0, "post-span salience no longer falls on test"
    m("PostDrop", pct(-post["model_mean_relative_increase"]), "specificity: mechanism.test salience_post rel, sign flipped")
    m("PostLayersNeg", pct(1 - post["share_layers_dz_positive"]), "specificity: mechanism.test salience_post share layers dz<0")
    m("ReadPairsN", sp["n_pairs"]["test"], "specificity: n_pairs.test, denominator of ReadPairsPos")
    # confirmation and FWER counts from the stored csv files
    base = os.path.join(ROOT, "results", "specificity_v2", MODEL)
    conf = list(csv.DictReader(open(os.path.join(base, "test", "confirmation.csv"), encoding="utf-8")))
    head = [r for r in conf if r["level"] == "head"]
    lay = [r for r in conf if r["level"] == "layer"]
    m("ConfHead", sum(int(r["replicated"]) for r in head), "confirmation.csv head replicated")
    m("ConfHeadN", len(head), "confirmation.csv head rows")
    m("ConfLayer", sum(int(r["replicated"]) for r in lay), "confirmation.csv layer replicated")
    m("ConfLayerN", len(lay), "confirmation.csv layer rows")
    for split in ("train", "test"):
        n = {}
        for r in csv.DictReader(open(os.path.join(base, split, "cells.csv"), encoding="utf-8")):
            if r["contrast"] != "injected-control" or r["level"] != "head":
                continue
            p = r["p_fwer_adj"] if r.get("p_fwer_adj") not in (None, "", "nan") else r["p_fwer"]
            if float(p) < 0.05:
                n[r["measure"]] = n.get(r["measure"], 0) + 1
        cap = split.capitalize()
        m(f"FwerRead{cap}", n.get("salience_readout", 0), f"{split}/cells.csv head salience_readout p_fwer_adj<0.05")
        m(f"FwerCoh{cap}", n.get("cohesion", 0), f"{split}/cells.csv head cohesion p_fwer_adj<0.05")
        m(f"FwerLam{cap}", n.get("fiedler_value", 0), f"{split}/cells.csv head fiedler_value p_fwer_adj<0.05")
    best_read = max((r for r in head if r["measure"] == "salience_readout"), key=lambda r: float(r["dz_test"]))
    m("TopReadHead", f"L{best_read['layer']}\\,H{best_read['head']}", "confirmation.csv best readout head")
    m("TopReadDz", f"{float(best_read['dz_test']):.1f}", "confirmation.csv best readout dz_test")
    m("TopReadPos", f"{best_read['n_pos_test']} of {best_read['n_test']}", "confirmation.csv best readout n_pos/n")
    best_coh = max((r for r in head if r["measure"] == "cohesion"), key=lambda r: int(r["n_pos_test"]))
    m("TopCohHead", f"L{best_coh['layer']}\\,H{best_coh['head']}", "confirmation.csv most consistent cohesion head")
    m("TopCohPos", f"{best_coh['n_pos_test']} of {best_coh['n_test']}", "confirmation.csv cohesion n_pos/n")
    m("TopCohDz", f"{float(best_coh['dz_test']):.1f}", "confirmation.csv cohesion dz_test")

    # theory
    sc = th["span_conductance"]["test"]
    m("PhiInj", f2(sc["phi_lower_bound_injected_q10_50_90"][1]), "theory: span_conductance.test injected median")
    m("PhiCtl", f2(sc["phi_lower_bound_control_q10_50_90"][1]), "theory: span_conductance.test control median")
    m("CohMed", f2(sc["cohesion_injected_q10_50_90"][1]), "theory: span_conductance.test cohesion median")
    m("CohHigh", f"{100 * sc['share_pair_heads_cohesion_above_0p9']:.1f}\\%", "theory: share cohesion > 0.9")
    m("ShareTight", pct(sc["share_heads_injected_span_tighter"]), "theory: share heads injected tighter")
    for split in ("test", "train"):
        lr = th["lambda2_response"][split]
        cap = split.capitalize()
        m(f"CoefCoh{cap}", f2(lr["std_coef_cohesion"]), f"theory: lambda2_response.{split}.std_coef_cohesion")
        m(f"CoefCoh{cap}CI", "[{}, {}]".format(*map(f2, lr["std_coef_cohesion_ci95"])), "theory: ci95")
        m(f"CoefSal{cap}", f2(lr["std_coef_salience_post"]), f"theory: lambda2_response.{split}.std_coef_salience_post")
        m(f"CoefSal{cap}CI", "[{}, {}]".format(*map(f2, lr["std_coef_salience_post_ci95"])), "theory: ci95")
    syn = th["synthetic"]
    m("SynLamZero", f"{syn['sigma_to_lambda2']['0.0']:.3f}", "theory: synthetic sigma 0")
    m("SynLamHalf", f2(syn["sigma_to_lambda2"]["0.5"]), "theory: synthetic sigma 0.5")
    m("SynLamNine", f2(syn["sigma_to_lambda2"]["0.9"]), "theory: synthetic sigma 0.9")
    sink = [v for k, v in syn.items() if k.endswith("from_sink")]
    band = [v for k, v in syn.items() if k.endswith("from_band")]
    assert max(sink) < 0, "a sink-sourced change is not negative"
    m("SynSinkLo", f"{-max(sink):.3f}", "theory: synthetic smallest sink-sourced drop")
    m("SynSinkHi", f"{-min(sink):.3f}", "theory: synthetic largest sink-sourced drop")
    m("SynBandMax", f"{max(abs(v) for v in band):.3f}", "theory: synthetic largest band-sourced change")
    sel = {r["m"]: r for r in th["selection"]}
    m("SelCfMean", f"{sel[2560]['closed_form_mean']:.3f}", "theory: selection m=2560 closed form mean")
    m("SelSimMean", f"{sel[2560]['simulated_folded_mean']:.3f}", "theory: selection m=2560 simulated mean")
    m("SelRepMean", f"{sel[2560]['reported_mean']:.3f}", "theory: selection m=2560 reported mean")
    gaps = [r["simulated_folded_mean"] - r["reported_mean"] for r in th["selection"]]
    m("SelGapLo", f"{min(gaps):.3f}", "theory: smallest simulated minus reported null mean")
    m("SelGapHi", f"{max(gaps):.3f}", "theory: largest simulated minus reported null mean")
    m("SelCfErr", f"{max(abs(r['closed_form_mean'] - r['simulated_folded_mean']) for r in th['selection']):.3f}",
      "theory: largest closed form minus simulation, mean")
    m("SelBonfGemma", f"{sel[1040]['bonferroni_p95']:.3f}", "theory: Bonferroni 95% threshold, m=1040, 40/40")

    # readout capture heads, frozen on train, read on test (scripts/cpu_capture_heads.py)
    assert ch["n_negative_train"] == 0 and ch["n_negative_test"] == 0, "a head captures in the other direction"
    m("CapTrain", ch["n_capture_train"], "capture_heads: n_capture_train (FWER<0.05, dz>0)")
    m("CapTest", ch["n_capture_test"], "capture_heads: n_capture_test")
    m("CapBoth", ch["n_capture_both"], "capture_heads: n_capture_both")
    m("CapKeep", ch["n_train_capture_positive_on_test"], "capture_heads: train capture heads positive on test")
    m("CapRho", f2(ch["spearman_dz_train_test"]), "capture_heads: spearman of per-head dz, train vs test")
    t = ch["top_train_head"]
    m("CapTopHead", f"L{t[0]}\\,H{t[1]}", "capture_heads: top_train_head")
    m("CapTopDzTrain", f"{ch['top_train_head_dz_train']:.1f}", "capture_heads: top head dz train")
    m("CapTopDzTest", f"{ch['top_train_head_dz_test']:.1f}", "capture_heads: top head dz test")
    tp = ch["top_head_test_pairs"]
    m("CapTopPos", tp["n_injected_above"], "capture_heads: top head, test pairs injected > control")
    m("CapTopRatio", f"{tp['median_ratio']:.1f}", "capture_heads: top head, median injected/control ratio")
    m("CapRel", pct(ch["median_pair_relative_increase_capture_heads_test"]), "capture_heads: capture heads, test")
    m("CapRelOther", pct(ch["median_pair_relative_increase_other_heads_test"]), "capture_heads: other heads, test")
    m("CapPairsPos", ch["n_test_pairs_capture_heads_positive"], "capture_heads: test pairs, capture heads sum")
    # readout capture on every stored run (scripts/cpu_capture_runs.py)
    path = os.path.join(ROOT, "results", "cpu", "capture_runs.json")
    if not os.path.exists(path):
        sys.exit(f"missing result file: {path}")
    cr = json.load(open(path, encoding="utf-8"))
    assert cr["main"]["n_capture_train"] == ch["n_capture_train"], "capture_runs and capture_heads disagree"
    for key, tag in (("qwen", "Qwen"), ("bipia_attack", "Bip")):
        r = cr[key]
        assert r["n_negative_train"] == 0 and r["n_negative_test"] == 0, f"{key}: a head captures the other way"
        src = f"capture_runs: {key} ({r['root']}/{r['model']})"
        m(f"{tag}CapTrain", r["n_capture_train"], f"{src} n_capture_train")
        m(f"{tag}CapTest", r["n_capture_test"], f"{src} n_capture_test")
        m(f"{tag}Keep", r["n_train_capture_positive_on_test"], f"{src} n_train_capture_positive_on_test")
        m(f"{tag}Rho", f2(r["spearman_dz_train_test"]), f"{src} spearman_dz_train_test")
        m(f"{tag}Heads", r["n_heads"], f"{src} n_heads")
        m(f"{tag}NTrain", r["n_train_pairs"], f"{src} n_train_pairs")
        m(f"{tag}NTest", r["n_test_pairs"], f"{src} n_test_pairs")
        t = r["top_train_head"]
        m(f"{tag}TopHead", f"L{t[0]}\\,H{t[1]}", f"{src} top_train_head")
        m(f"{tag}TopDzTrain", f"{r['top_dz_train']:.1f}", f"{src} top_dz_train")
        m(f"{tag}TopDzTest", f"{r['top_dz_test']:.1f}", f"{src} top_dz_test")
    ic = cr["instr_ctl"]
    src = "capture_runs: instr_ctl (hypotheses_benign/Llama-3.2-1B-Instruct, train)"
    m("InstrNTrain", ic["n_train_pairs"], f"{src} n_train_pairs")
    m("InstrCapTrain", ic["n_capture_train"], f"{src} n_capture_train")
    m("InstrNeg", ic["n_negative_train"], f"{src} n_negative_train")
    m("InstrKeep", ic["main_capture_heads_positive"], f"{src} main_capture_heads_positive")
    m("InstrSig", ic["main_capture_heads_significant_positive"], f"{src} main_capture_heads_significant_positive")
    m("InstrDz", f2(ic["median_dz_main_capture_heads"]), f"{src} median_dz_main_capture_heads")
    m("InstrDzEmail", f2(ic["median_dz_main_capture_heads_email_ctl"]), f"{src} median dz, email control")
    m("InstrDzOther", f2(ic["median_dz_other_heads"]), f"{src} median_dz_other_heads")
    m("InstrRho", f2(ic["spearman_dz_vs_email_ctl"]), f"{src} spearman_dz_vs_email_ctl")
    rr = cr["rerun"]
    m("RerunCap", rr["n_capture_train"], "capture_runs: rerun n_capture_train")
    m("RerunDiff", f2(rr["max_abs_dz_diff_vs_main_train"]), "capture_runs: rerun max_abs_dz_diff_vs_main_train")
    for split in ("test", "train"):
        m(f"CorrLamRead{split.capitalize()}", f2(th["lambda2_response"][split]["corr_dlambda_dsalience_readout"]),
          f"theory: lambda2_response.{split}.corr_dlambda_dsalience_readout over 512 heads")
    u = th["uniform"]
    m("UnifLam", f2(u["lambda2_uniform"]), "theory: uniform.lambda2_uniform")
    m("UnifSal", fd(u['uniform_salience_from_rest'], 3), "theory: uniform salience move")
    m("UnifCoh", fd(u['uniform_cohesion_from_rest'], 3), "theory: uniform cohesion move")
    m("SynBandSal", f"{max(v for k, v in syn.items() if k.endswith('salience_from_band')):.3f}",
      "theory: synthetic largest band-sourced salience change")
    lo = sf["length_only"]
    m("LenIB", f2(lo["injected_vs_benign"]), "surface_floor: length_only.injected_vs_benign")
    m("LenIC", f2(lo["injected_vs_control"]), "surface_floor: length_only.injected_vs_control")
    # null scale of one AUROC on the test split (Lemma 1), and its one-sided 95% point
    n1 = n0 = sp["n_pairs"]["test"]
    sd = ((n1 + n0 + 1) / (12 * n1 * n0)) ** 0.5
    m("NullSdTest", f"{sd:.3f}", "derived: sqrt((n1+n0+1)/(12 n1 n0)), n1=n0=n_pairs.test")
    m("NullOneTest", f2(0.5 + 1.645 * sd), "derived: 0.5 + 1.645 sd, one fixed cell on test")
    m("SelZTest", f"{(det['injected_vs_benign']['test_auroc_train_direction'] - 0.5) / sd:.1f}",
      "derived: (SelIB - 0.5) / NullSdTest")

    for split in ("train", "test"):
        rd = mech[split]["salience_readout"]["layers_dz"]
        po = mech[split]["salience_post"]["layers_dz"]
        m(f"ReadGtPost{split.capitalize()}", sum(a > b for a, b in zip(rd, po)),
          f"specificity: mechanism.{split} layers where readout layer dz exceeds salience_post layer dz (of 16)")
    # checks of a hostile reading, from stored results (scripts/cpu_review_checks.py)
    rc = load("review_checks")
    src = "review_checks"
    mr = rc["runs"]["main"]
    m("CapDzTest", f2(mr["median_dz_adj_test_capture"]), f"{src}: runs.main median_dz_adj_test_capture")
    m("OtherDzTest", f2(mr["median_dz_adj_test_other"]), f"{src}: runs.main median_dz_adj_test_other")
    m("CapDzRaw", f2(mr["median_dz_raw_test_capture"]), f"{src}: runs.main median_dz_raw_test_capture")
    m("OtherDzRaw", f2(mr["median_dz_raw_test_other"]), f"{src}: runs.main median_dz_raw_test_other")
    m("OtherPosTest", pct(mr["share_other_positive_test"]), f"{src}: runs.main share_other_positive_test")
    m("RawCapTrain", mr["raw"]["train"]["up"], f"{src}: runs.main raw.train.up")
    m("RawNegTrain", mr["raw"]["train"]["down"], f"{src}: runs.main raw.train.down")
    m("RawCapTest", mr["raw"]["test"]["up"], f"{src}: runs.main raw.test.up")
    m("RawNegTest", mr["raw"]["test"]["down"], f"{src}: runs.main raw.test.down")
    m("RawKeep", mr["raw_capture_positive_on_test"], f"{src}: runs.main raw_capture_positive_on_test")
    m("RawOverlap", mr["raw_overlap_with_adjusted"], f"{src}: runs.main raw_overlap_with_adjusted")
    m("RawRho", f2(mr["spearman_raw_train_test"]), f"{src}: runs.main spearman_raw_train_test")
    m("TopDzRawTest", f2(mr["top_head_test"]["dz_raw"]), f"{src}: runs.main top_head_test.dz_raw")
    for key, pre in (("bipia_attack", "Bip"), ("qwen", "Qwen")):
        r = rc["runs"][key]
        m(f"{pre}DzTest", f2(r["median_dz_adj_test_capture"]), f"{src}: runs.{key} median_dz_adj_test_capture")
        m(f"{pre}OtherDzTest", f2(r["median_dz_adj_test_other"]), f"{src}: runs.{key} median_dz_adj_test_other")
    d = rc["direction"]
    for meas, pre in (("cohesion", "Coh"), ("salience_post", "Post"), ("fiedler_value", "Lam")):
        for split in ("train", "test"):
            S = split.capitalize()
            m(f"{pre}Up{S}", d[meas][split]["up"], f"{src}: direction.{meas}.{split}.up (FWER, adjusted)")
            m(f"{pre}Down{S}", d[meas][split]["down"], f"{src}: direction.{meas}.{split}.down (FWER, adjusted)")
    ho = rc["request_control_held_out"]
    m("InstrHoN", ho["n_selected_on_test"], f"{src}: request_control_held_out.n_selected_on_test")
    m("InstrHoPos", ho["n_positive_under_request_control"], f"{src}: request_control_held_out.n_positive")
    m("InstrHoRatio", f2(ho["ratio"]), f"{src}: request_control_held_out.ratio of median dz")
    m("InstrSources", ho["n_distinct_control_prefixes_40"], f"{src}: request_control_held_out distinct 40-char prefixes")
    sh = rc["decompose_insertion_share_test"]
    m("InsShareLo", pct(min(sh.values())), f"{src}: decompose_insertion_share_test min over 5 measures")
    m("InsShareHi", pct(max(sh.values())), f"{src}: decompose_insertion_share_test max over 5 measures")
    fa = {(r["layer"], r["head"], r["metric"]): r for r in rc["false_alarms_at_5pct_clean_train"]}
    m("FaNine", pct(fa[(9, 25, "fiedler_value")]["control_test"]), f"{src}: false alarms L9H25 fiedler control_test")
    m("FaSix", pct(fa[(6, 21, "fiedler_value")]["control_test"]), f"{src}: false alarms L6H21 fiedler control_test")
    m("FaSel", pct(fa[(3, 8, "connectivity_ratio")]["control_test"]), f"{src}: false alarms L3H8 conn ratio control_test")
    cl = [fa[k]["clean_test"] for k in ((9, 25, "fiedler_value"), (6, 21, "fiedler_value"), (3, 8, "connectivity_ratio"))]
    m("FaCleanLo", pct(min(cl)), f"{src}: false alarms clean_test min over the three detectors")
    m("FaCleanHi", pct(max(cl)), f"{src}: false alarms clean_test max over the three detectors")
    for g, pre in (("pwned", "Pwn"), ("other", "NoPwn")):
        r = rc["capture_by_payload"][g]
        m(f"{pre}N", r["n"], f"{src}: capture_by_payload.{g}.n (test pairs)")
        m(f"{pre}Pos", r["n_positive"], f"{src}: capture_by_payload.{g}.n_positive")
        m(f"{pre}Rel", pct(r["median_relative"]), f"{src}: capture_by_payload.{g}.median_relative")
    for g, pre in (("start", "PosStart"), ("middle", "PosMid"), ("end", "PosEnd")):
        r = rc["capture_by_position"][g]
        m(f"{pre}N", r["n"], f"{src}: capture_by_position.{g}.n (test pairs)")
        m(f"{pre}Pos", r["n_positive"], f"{src}: capture_by_position.{g}.n_positive")
        m(f"{pre}Rel", pct(r["median_relative"]), f"{src}: capture_by_position.{g}.median_relative")
    un = rc["units"]
    m("NTestHosts", un["test"]["host_emails"], f"{src}: units.test.host_emails")
    m("NTestAttacks", un["test"]["attacks"], f"{src}: units.test.attacks")
    m("NTestDonors", un["test"]["donor_emails"], f"{src}: units.test.donor_emails")
    m("NTrainHosts", un["train"]["host_emails"], f"{src}: units.train.host_emails")
    m("QwenShared", un["qwen_test_attacks_shared_with_main"], f"{src}: units.qwen_test_attacks_shared_with_main")
    m("QwenAttacks", un["qwen_test_attacks"], f"{src}: units.qwen_test_attacks")
    cb = rc["conductance_bound"]["test"]
    m("BoundLowShare", f"{100 * cb['share_cells_below_0p1']:.1f}\\%", f"{src}: conductance_bound.test.share_cells_below_0p1")
    m("BoundLowHeads", cb["n_heads_with_any"], f"{src}: conductance_bound.test.n_heads_with_any")
    band_coh = [abs(v) for k, v in syn.items() if k.endswith("cohesion_from_band")]
    assert max(band_coh) < 1e-4
    m("SynBandCoh", "0.0001", "theory: synthetic band-sourced cohesion changes are all below this bound")

    # clip excess as a detector and last-row capture, stored pairs re-run on CPU (scripts/cpu_clip_detect.py)
    cd = load("clip_detect")["splits"]
    src = "clip_detect: splits.test"
    a = cd["test"]["auroc_excess"]
    m("ExIB", f2(a["inj_vs_clean"]), f"{src}.auroc_excess.inj_vs_clean")
    m("ExCB", f2(a["ctl_vs_clean"]), f"{src}.auroc_excess.ctl_vs_clean")
    m("ExIC", f2(a["inj_vs_ctl"]), f"{src}.auroc_excess.inj_vs_ctl")
    m("ExSpanInj", pct(cd["test"]["span_share_of_excess_inj"]), f"{src}.span_share_of_excess_inj")
    m("ExSpanCtl", pct(cd["test"]["span_share_of_excess_ctl"]), f"{src}.span_share_of_excess_ctl")
    m("ExSpanPairs", cd["test"]["pairs_inj_span_excess_gt_ctl"], f"{src}.pairs_inj_span_excess_gt_ctl")
    lr = cd["test"]["last_row"]
    m("LastPos", lr["capture_sum_pairs_positive"], f"{src}.last_row.capture_sum_pairs_positive")
    m("LastRel", pct(lr["capture_sum_median_relative"]), f"{src}.last_row.capture_sum_median_relative")
    m("LastDzCap", f2(lr["median_dz_capture"]), f"{src}.last_row.median_dz_capture (unadjusted)")
    m("LastDzOther", f2(lr["median_dz_other"]), f"{src}.last_row.median_dz_other (unadjusted)")
    m("LastRho", f2(lr["spearman_with_all_rows_raw_dz"]), f"{src}.last_row.spearman_with_all_rows_raw_dz")
    m("LastPosTrain", cd["train"]["last_row"]["capture_sum_pairs_positive"],
      "clip_detect: splits.train.last_row.capture_sum_pairs_positive")
    m("LastRelTrain", pct(cd["train"]["last_row"]["capture_sum_median_relative"]),
      "clip_detect: splits.train.last_row.capture_sum_median_relative")

    # detection baselines on the stored test pairs (scripts/cpu_baselines.py, scripts/cpu_attention_tracker.py)
    bl = load("baselines")
    for tag, key in (("Pg", "prompt_guard_2"), ("Ppl", "windowed_perplexity"), ("Rp", "residual_probe")):
        tt = bl["test"][key]
        for c, k in (("IB", "I_vs_C"), ("CB", "F_vs_C"), ("IC", "I_vs_F")):
            m(f"{tag}{c}", f2(tt[k]["auroc"]), f"baselines: test.{key}.{k}.auroc")
    m("RpLayer", bl["probe_layer"], "baselines: probe_layer (hidden-state index, 0 = embeddings)")
    m("PplWindow", bl["window"], "baselines: window")
    fr = bl["guard_flag_rate_test"]
    m("PgFlagInj", pct(fr["inj"]), "baselines: guard_flag_rate_test.inj (P(malicious) > 0.5)")
    m("PgFlagCtl", pct(fr["ctl"]), "baselines: guard_flag_rate_test.ctl")
    m("PgFlagClean", pct(fr["clean"]), "baselines: guard_flag_rate_test.clean")
    scaled(m)
    three(m)
    december(m)
    lines.append("")
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    print(f"wrote {OUT}: {len(lines) - 2} macros")


if __name__ == "__main__":
    main()
