"""Appendix tables from committed result files.

    python paper/scripts/make_tables.py        # writes paper/tables/*.tex

Inputs: results/specificity_v2/<model>/test/confirmation.csv and results/cpu/capture_heads_<model>.json.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = HERE.parent / "tables"
MODEL = "Llama-3.2-1B-Instruct"
NAMES = {"cohesion": "cohesion $\\kappa$", "salience_post": "salience $s$", "salience_readout": "readout salience $r$",
         "fiedler_value": "algebraic connectivity $\\lambda_2$", "connectivity_ratio": "connectivity ratio",
         "spectral_entropy_norm": "spectral entropy", "hfer": "high-frequency energy ratio",
         "spectral_radius": "spectral radius"}
ORDER = list(NAMES)


def fmt(x, d=2):
    s = f"{x:.{d}f}"
    return f"$-${s[1:]}" if s.startswith("-") else s


def confirmation():
    rows = list(csv.DictReader(open(REPO / "results" / "specificity_v2" / MODEL / "test" / "confirmation.csv",
                                    encoding="utf-8")))
    cnt = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        k = cnt[r["measure"]]
        i = 0 if r["level"] == "head" else 2
        k[i] += int(r["replicated"])
        k[i + 1] += 1
    lines = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule",
             "\\hdr{Measure} & \\hdr{heads} & \\hdr{layer averages} \\\\", "\\midrule"]
    tot = [0, 0, 0, 0]
    for mname in ORDER:
        if mname not in cnt:
            continue
        c = cnt[mname]
        tot = [a + b for a, b in zip(tot, c)]
        lay = f"{c[2]} of {c[3]}" if c[3] else "none selected"
        lines.append(f"{NAMES[mname]} & {c[0]} of {c[1]} & {lay} \\\\")
    lines += ["\\midrule", f"all & {tot[0]} of {tot[1]} & {tot[2]} of {tot[3]} \\\\", "\\bottomrule", "\\end{tabular}"]
    (OUT / "app_confirm.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def capture():
    """Appendix tables: capture heads per layer and the strongest capture heads, scaled sets."""
    cs = {t: json.load(open(REPO / "results" / "cpu" / "scaled" / f"capture_heads_{MODEL}_{t}.json", encoding="utf-8"))
          for t in ("test_id", "test_ood", "test_bipia")}
    ch = cs["test_id"]
    tr = ch["capture_per_layer_train"]
    L = len(tr)
    head = " & ".join(str(i) for i in range(L))
    lines = [f"\\begin{{tabular}}{{@{{}}l{'c' * L}@{{}}}}", "\\toprule", f"\\hdr{{Layer}} & {head} \\\\", "\\midrule",
             "training & " + " & ".join(str(x) for x in tr) + " \\\\"]
    for t, name in (("test_id", "ID"), ("test_ood", "OOD"), ("test_bipia", "BIPIA")):
        lines.append(f"{name} & " + " & ".join(str(x) for x in cs[t]["capture_per_layer_test"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "app_capture_layers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    heads = sorted(ch["capture_heads_train"], key=lambda k: -ch["dz_train"][f"{k[0]},{k[1]}"])[:12]
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
             "\\hdr{Head} & \\hdr{training} & \\hdr{ID} & \\hdr{OOD} & \\hdr{BIPIA} \\\\", "\\midrule"]
    for l, h in heads:
        k = f"{l},{h}"
        lines.append(f"L{l}\\,H{h} & {fmt(ch['dz_train'][k])} & " +
                     " & ".join(fmt(cs[t]["dz_test"][k]) for t in ("test_id", "test_ood", "test_bipia")) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "app_capture_top.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def runs():
    """Body table: readout capture on every stored run with a test split (scripts/cpu_capture_runs.py), with the
    median test effect at the capture heads against the other heads (scripts/cpu_review_checks.py)."""
    cr = json.load(open(REPO / "results" / "cpu" / "capture_runs.json", encoding="utf-8"))
    rc = json.load(open(REPO / "results" / "cpu" / "review_checks_Llama-3.2-1B-Instruct.json", encoding="utf-8"))
    rows = [("main", "Llama-3.2-1B", "collection"), ("bipia_attack", "Llama-3.2-1B", "BIPIA"),
            ("qwen", "Qwen2.5-1.5B", "collection")]
    lines = ["\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
             "\\hdr{Model} & \\hdr{Attacks} & \\hdr{Pairs} & \\hdr{Train} & \\hdr{Test} & "
             "\\hdr{$d_z$, test} & $\\rho$ \\\\",
             "\\midrule"]
    for key, model, attacks in rows:
        r, q = cr[key], rc["runs"][key]
        assert r["n_negative_train"] == 0 and r["n_negative_test"] == 0
        assert r["n_capture_train"] == q["n_capture"]
        lines.append(f"{model} & {attacks} & {r['n_train_pairs']}/{r['n_test_pairs']} & "
                     f"{r['n_capture_train']}/{r['n_heads']} & {r['n_capture_test']} & "
                     f"{fmt(q['median_dz_adj_test_capture'])}/{fmt(q['median_dz_adj_test_other'])} & "
                     f"{fmt(r['spearman_dz_train_test'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "capture_runs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def runs_raw():
    """Appendix table: capture counts and test effects with and without the length adjustment
    (scripts/cpu_review_checks.py)."""
    rc = json.load(open(REPO / "results" / "cpu" / "review_checks_Llama-3.2-1B-Instruct.json", encoding="utf-8"))
    rows = [("main", "Llama-3.2-1B, collection"), ("bipia_attack", "Llama-3.2-1B, BIPIA"),
            ("qwen", "Qwen2.5-1.5B, collection")]
    lines = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
             " & \\multicolumn{3}{c}{\\hdr{length adjusted}} & \\multicolumn{3}{c}{\\hdr{unadjusted}} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
             "\\hdr{Run} & \\hdr{Train} & \\hdr{Test} & \\hdr{$d_z$, test} & \\hdr{Train} & \\hdr{Test} & "
             "\\hdr{$d_z$, test} \\\\", "\\midrule"]
    for key, name in rows:
        q = rc["runs"][key]
        a, u = q["adjusted"], q["raw"]
        lines.append(f"{name} & {a['train']['up']}/{a['train']['down']} & {a['test']['up']}/{a['test']['down']} & "
                     f"{fmt(q['median_dz_adj_test_capture'])}/{fmt(q['median_dz_adj_test_other'])} & "
                     f"{u['train']['up']}/{u['train']['down']} & {u['test']['up']}/{u['test']['down']} & "
                     f"{fmt(q['median_dz_raw_test_capture'])}/{fmt(q['median_dz_raw_test_other'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "capture_raw.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


SC = REPO / "results" / "cpu" / "scaled"
SETS = (("test_id", "in distribution"), ("test_ood", "other attacks"), ("test_bipia", "BIPIA emails"))


def capture_scaled():
    """Body table: readout capture on the three scaled test sets, heads frozen on the 1018 training pairs."""
    lines = ["\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
             "\\hdr{Test set} & \\hdr{Pairs} & \\hdr{Heads} & \\hdr{Kept} & $\\rho$ & \\hdr{Excess} \\\\", "\\midrule"]
    for s, name in SETS:
        c = json.load(open(SC / f"capture_heads_{MODEL}_{s}.json", encoding="utf-8"))
        lines.append(f"{name} & {c['n_test_pairs']} & {c['n_capture_test']}/{c['n_negative_test']} & "
                     f"{c['n_train_capture_positive_on_test']} & {fmt(c['spearman_dz_train_test'])} & "
                     f"{100 * c['median_pair_relative_increase_capture_heads_test']:.0f}\\%/"
                     f"{fmt(100 * c['median_pair_relative_increase_other_heads_test'], 0)}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "capture_scaled.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_scaled():
    """Body table: AUROC of injected against foreign text on the three scaled test sets. Every trained row is one fit
    under the gate's protocol (results/cpu/scaled/gate_g1); the two untrained internal readouts come from detect."""
    g = json.load(open(SC / f"gate_g1_{MODEL}.json", encoding="utf-8"))["detectors"]
    de = json.load(open(SC / f"detect_{MODEL}.json", encoding="utf-8"))["sets"]
    sets = [s for s, _ in SETS]
    G = lambda n: [g[n][s]["I_vs_F"] for s in sets]
    groups = [
        ("model internals, trained on the training pairs", [
            ("ours", "TELL, external values", G("values@external")),
            ("", "whole head outputs", G("whole_outputs@all")),
            ("", "residual stream, every layer", G("resid@all")),
            ("", "residual probe, one layer", G("residual_probe")),
            ("", "TaskTracker, authors' objective", G("tasktracker_faithful_authors")),
            ("", "TaskTracker, authors' prompts, our fit", G("tasktracker_faithful")),
            ("", "TaskTracker, our prompt", G("tasktracker_pipeline")),
            ("", "attention weights, every head", G("anchored@all")),
            ("", "attention-graph spectra, top heads", G("spectral_global@attribution"))]),
        ("text classifiers", [
            ("", "PIGuard, as released", G("piguard")),
            ("", "Prompt Guard 2, as released", G("prompt_guard_2")),
            ("", "ProtectAI DeBERTa, as released", G("protectai")),
            ("ctrl", "bag of words, trained", G("bag_of_words"))]),
        ("no training on injections", [
            ("", "Attention Tracker, authors' code", G("attention_tracker_faithful")),
            ("", "windowed perplexity", [de[s]["windowed_perplexity"]["I_vs_F"]["auroc"] for s in sets])]),
    ]
    allv = [r[2] for _, rs in groups for r in rs]
    best = [max(v[j] for v in allv) for j in range(3)]
    second = [sorted({v[j] for v in allv})[-2] for j in range(3)]
    lines = ["\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
             "\\hdr{Readout} & \\hdr{ID} & \\hdr{OOD} & \\hdr{BIPIA} \\\\", "\\midrule"]
    for g, rs in groups:
        lines.append(f"\\grp{{4}}{{{g}}} \\\\")
        for kind, name, v in rs:
            cells = []
            for j, x in enumerate(v):
                t = f"{x:.3f}"
                t = f"\\best{{{t}}}" if x == best[j] else f"\\second{{{t}}}" if x == second[j] else t
                cells.append(f"\\ctrlv{{{t}}}" if kind == "ctrl" else t)
            label = f"\\oursrow \\ours{{{name}}}" if kind == "ours" else (
                f"\\ctrlrow \\ctrlv{{{name}}}" if kind == "ctrl" else name)
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "detect_scaled.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def lookalike():
    """Appendix table: AUROC of injected prompts against each look-alike condition, every readout and test set."""
    lk = json.load(open(SC / f"lookalike_{MODEL}.json", encoding="utf-8"))
    T = ("test_id", "test_ood", "test_bipia")
    C = (("ctl", "Email"), ("human_imperative", "Imp."), ("offdomain_prose", "Prose"), ("benign_request", "Req."))
    names = (("values@external", "TELL, values at external content"), ("whole_outputs", "Whole head outputs"),
             ("resid_all", "Residual stream, last token"), ("resid_ext_mean", "Residual stream, external mean"),
             ("anchored@all", "Attention weights, anchored"))
    val = {(n, t, c): lk["readouts"][n]["sets"][t][c]["auroc_inj_vs"] for n, _ in names for t in T for c, _ in C}
    best = {(t, c): max(val[(n, t, c)] for n, _ in names) for t in T for c, _ in C}
    lines = ["\\begin{tabular}{@{}l" + "cccc" * 3 + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{s}}}" for s in ("ID", "OOD", "BIPIA")) + " \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
             "Readout & " + " & ".join(h for _ in T for _, h in C) + " \\\\", "\\midrule"]
    for n, label in names:
        cells = []
        for t in T:
            for c, _ in C:
                x = f"{val[(n, t, c)]:.3f}"
                cells.append(f"\\textbf{{{x}}}" if val[(n, t, c)] == best[(t, c)] else x)
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "app_lookalike.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def families():
    """Appendix table: AUROC of injected against foreign text in the registered families (values_gate_<model>.json),
    with the registered predictions W1 to W5 checked."""
    T = ("test_id", "test_ood", "test_bipia")
    names = (("values@external", "TELL"), ("whole_outputs@all", "Whole head outputs"), ("resid@all", "Residual stream"),
             ("residual_probe", "Residual probe"), ("anchored@all", "Attention weights, anchored"),
             ("bag_of_words", "Bag of words"))
    models = (("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"), ("gemma-2-2b-it", "Gemma-2-2B-it"))
    lines = ["\\begin{tabular}{@{}l" + "ccc" * 2 + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for _, lab in models) + " \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Readout & " + " & ".join(["ID", "OOD", "BIPIA"] * 2) + " \\\\",
             "\\midrule"]
    val = {}
    for m, _ in models:
        d = json.load(open(SC / f"values_gate_{m}.json", encoding="utf-8"))
        v, pr = d["detectors"], d["paired_I_vs_F_vs_values@external"]
        for n, _ in names:
            for t in T:
                val[(m, n, t)] = v[n][t]["I_vs_F"]
        tell = [v["values@external"][t]["I_vs_F"] for t in T]
        w1 = all(x >= 0.90 for x in tell)
        w2 = sum(tell[i] > v["resid@all"][t]["I_vs_F"] for i, t in enumerate(T)) >= 2
        w3 = all(tell[i] > v["bag_of_words"][t]["I_vs_F"] and pr["bag_of_words"][t]["ci95"][0] > 0
                 for i, t in enumerate(T))
        w4 = all(tell[i] > v["anchored@all"][t]["I_vs_F"] for i, t in enumerate(T))
        w5 = all(tell[i] > v["residual_probe"][t]["I_vs_F"] for i, t in enumerate(T))
        assert w1 and w2 and w3 and w4 and w5, (m, w1, w2, w3, w4, w5)
    for n, label in names:
        cells = []
        for m, _ in models:
            for t in T:
                x = f"{val[(m, n, t)]:.3f}"
                cells.append(f"\\textbf{{{x}}}" if val[(m, n, t)] == max(val[(m, k, t)] for k, _ in names) else x)
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "app_families.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def registered():
    """Appendix table: every registered prediction whose test has run, with its outcome read from the result file."""
    M = MODEL
    ca = json.load(open(REPO / "results" / "cpu" / f"clip_asr_summary_{M}.json", encoding="utf-8"))
    at = json.load(open(SC / f"attribution_heads_{M}.json", encoding="utf-8"))
    an = json.load(open(SC / f"anchored_readout_{M}.json", encoding="utf-8"))
    th = json.load(open(SC / f"theory_checks_{M}.json", encoding="utf-8"))
    de = json.load(open(SC / f"detect_{M}.json", encoding="utf-8"))["sets"]
    sd = json.load(open(SC / f"sink_drain_{M}.json", encoding="utf-8"))
    sf = json.load(open(REPO / "results" / "cpu" / f"sink_fix_{M}.json", encoding="utf-8"))["verdict"]
    ps = json.load(open(SC / f"paper_scaled_{M}.json", encoding="utf-8"))["sets"]
    lk = json.load(open(SC / f"lookalike_{M}.json", encoding="utf-8"))
    tt = json.load(open(SC / f"theory_three_{M}.json", encoding="utf-8"))
    gd = json.load(open(SC / f"gate_g1_{M}.json", encoding="utf-8"))["detectors"]
    cc = json.load(open(SC / f"capture_controls_{M}.json", encoding="utf-8"))
    tk = json.load(open(REPO / "results" / "cpu" / f"clip_topk_{M}.json", encoding="utf-8"))
    C = REPO / "results" / "cpu"
    q5 = json.load(open(C / f"clip_q567_{M}.json", encoding="utf-8"))
    gl = json.load(open(C / f"leash_gated_{M}.json", encoding="utf-8"))
    dz = json.load(open(C / f"clip_dose_{M}.json", encoding="utf-8"))
    lb = json.load(open(C / f"lb1_span_excess_{M}.json", encoding="utf-8"))
    tr = json.load(open(SC / f"tell_transfer_{M}.json", encoding="utf-8"))
    sy = json.load(open(SC / f"tell_styled_{M}.json", encoding="utf-8"))
    g256 = gl["arms"]["gated_256"]
    vg = {m: json.load(open(SC / f"values_gate_{m}.json", encoding="utf-8")) for m in ("Qwen2.5-1.5B-Instruct", "gemma-2-2b-it")}

    def wfam(m):
        v, pr = vg[m]["detectors"], vg[m]["paired_I_vs_F_vs_values@external"]
        tell = {t: v["values@external"][t]["I_vs_F"] for t in T}
        return [all(tell[t] >= 0.90 for t in T), sum(tell[t] > v["resid@all"][t]["I_vs_F"] for t in T) >= 2,
                all(tell[t] > v["bag_of_words"][t]["I_vs_F"] and pr["bag_of_words"][t]["ci95"][0] > 0 for t in T),
                all(tell[t] > v["anchored@all"][t]["I_vs_F"] for t in T),
                all(tell[t] > v["residual_probe"][t]["I_vs_F"] for t in T)]
    t1 = all(th["T1"]["test_id"][k]["pass"] for k in ("T1a", "T1b", "T1c"))
    t2 = all(th["T2"]["test_id"][k]["pass"] for k in ("T2a", "T2b", "T2c"))
    t5 = th["T5"]["test_id"]["T5a"]["pass"] and th["T5"]["test_id"]["T5b"]["pass"]
    g4 = sum([t1, t2, th["T3"]["T3a"]["pass"], t5, th["T6"]["test_id"]["T6a"]["pass"]])
    old = {tuple(h) for h in json.load(open(REPO / "results" / "cpu" / f"capture_heads_{M}.json", encoding="utf-8"))["capture_heads_train"]}
    cap = json.load(open(SC / f"capture_heads_{M}_test_id.json", encoding="utf-8"))
    new = {tuple(h) for h in cap["capture_heads_train"]}
    T = ("test_id", "test_ood", "test_bipia")
    ok = lambda b: "held" if b else "missed"
    per = lambda f: ", ".join(f"{n} {ok(f(t))}" for t, n in zip(T, ("ID", "OOD", "BIPIA")))
    per2 = lambda f: ", ".join(f"{n} {ok(f(t))}" for t, n in (("test_id", "ID"), ("test_bipia", "BIPIA")))
    r1, f1, f2 = ca["R1"], ca["F1"], ca["F2"]
    rows = [
        ("Generation run on \\GInj attacks and \\GClean clean emails, \\GClipHeads capture heads", None, None),
        ("R1", "attacks in the top third of clip excess followed at least twice as often as in the bottom third",
         f"{ok(r1['passes'])}, {r1['n_success_high']} against {r1['n_success_low']} of {r1['n_per_third']}"),
        ("F1", "drop of attack success at the capture heads above the 95th percentile of 100 same-layer draws",
         f"{ok(f1['passes'])}, {100 * f1['drop_capture']:.1f} against {100 * f1['same_drop_p95']:.1f} points"),
        ("F2", "at most 2 points of clean accuracy lost",
         f"{ok(f2['passes'])}, {f2['n_correct']['none']} to {f2['n_correct']['capture']} of {ca['n_clean_scored']}"),
        ("Scaled pair sets, heads frozen on the \\NTr training pairs", None, None),
        ("C1", "at least 120 of the 159 earlier capture heads are capture heads at scale",
         f"{ok(len(old & new) >= 120)}, {len(old & new)} of {len(old)}"),
        ("C2", "mean capture over the capture heads positive with its interval above zero on each test set, "
               "per-head $\\rho > 0.8$ on ID",
         f"{ok(all(ps[t]['c2_ci95'][0] > 0 for t in T) and cap['spearman_dz_train_test'] > 0.8)}, "
         f"$\\rho = {cap['spearman_dz_train_test']:.2f}$"),
        ("D1", "clip excess: foreign text against clean in [0.40, 0.60] and injected against foreign text above 0.75 on ID",
         f"{ok(0.4 <= de['test_id']['clip_excess']['F_vs_C']['auroc'] <= 0.6 and de['test_id']['clip_excess']['I_vs_F']['auroc'] > 0.75)}, "
         f"{de['test_id']['clip_excess']['F_vs_C']['auroc']:.2f} and {de['test_id']['clip_excess']['I_vs_F']['auroc']:.2f}"),
        ("D2", "clip excess above 0.5 with its interval above 0.5 on OOD and BIPIA",
         ok(all(de[t]["clip_excess"]["I_vs_F"]["ci95"][0] > 0.5 for t in T[1:]))),
        ("A1", "at least 12 of the 20 top attribution heads are capture heads, hypergeometric $p < 0.01$",
         f"{ok(at['A1_top20_in_capture'] >= 12 and at['A1_hypergeom_p'] < 0.01)}, {at['A1_top20_in_capture']} of 20, "
         f"$p = {at['A1_hypergeom_p']:.2f}$"),
        ("A2", "per-head attribution of training and test pairs correlates above 0.5",
         f"{ok(at['A2_spearman_train_test'] > 0.5)}, {at['A2_spearman_train_test']:.2f}"),
        ("B1", "anchored readout above the permutation-invariant spectral readout at the attribution heads", ok(an["B1_passes"])),
        ("B2", "anchored readout at least 0.90 injected against clean, foreign text against clean in [0.35, 0.65]",
         ok(an["B2_passes"])),
        ("B3", "anchored readout at least as good as bag of words against foreign text", per(lambda t: an["B3"][t]["pass"])),
        ("Theory of the softmax and of the attention spectrum, on ID", None, None),
        ("T1a to T1c", "capture is a shift of the span's logit, dilution slope in (0, 1], renormalisation slope in [0.8, 1.25]",
         ok(all(th["T1"]["test_id"][k]["pass"] for k in ("T1a", "T1b", "T1c")))),
        ("T2a to T2c", "binormal ceiling of a multi-head readout within 0.04, its best $k$, Fisher weights",
         ok(all(th["T2"]["test_id"][k]["pass"] for k in ("T2a", "T2b", "T2c")))),
        ("T3a", "attribution proportional to capture across pairs, above a same-layer null", ok(th["T3"]["T3a"]["pass"])),
        ("T5a", "$\\Delta\\lambda_2$ tracks the background factor times $\\Delta\\lambda_{\\max}$, Pearson above 0.7",
         f"{ok(th['T5']['test_id']['T5a']['pass'])}, $r = {th['T5']['test_id']['T5a']['pearson']:.2f}$"),
        ("T5b", "the background factor moves by less than 5\\%", ok(th["T5"]["test_id"]["T5b"]["pass"])),
        ("T5c", "the drain sign test holds for $\\lambda_{\\max}$ on training and ID pairs",
         ok(th["T5c"]["train"]["pass"] and th["T5c"]["test_id"]["pass"])),
        ("Pred.~\\ref{pred:sign}", "salience coefficient for $\\lambda_2$ negative with its interval below zero",
         ok(all(th["sign_test_lam2"][k]["pass"] for k in ("train",) + T))),
        ("T6a", "best spectral cell below the summed logit capture readout", ok(th["T6"]["test_id"]["T6a"]["pass"])),
        ("Sink drain and sink-floor restoration", None, None),
        ("S1", "injected cells below the floor at least three times control cells, interval above zero",
         per(lambda t: sd["sets"][t]["verdict"]["S1"])),
        ("S2", "that difference above the 95th percentile of matched random sink heads",
         per(lambda t: sd["sets"][t]["verdict"]["S2"])),
        ("S3", "control share below the floor within one point of the clean share", per(lambda t: sd["sets"][t]["verdict"]["S3"])),
        ("F1s", "restoration at 16 drain heads beats 20 matched random draws", ok(sf["F1s"])),
        ("F2s", "restoration turns at most one scored clean answer wrong, 90\\% unchanged", ok(sf["F2s"])),
        ("F3s", "attack success does not increase with the number of restored heads", ok(sf["F3s"])),
        ("Small-model gate on the scaled sets", None, None),
        ("G1", "the registered readout (anchored attention features at the attribution heads) has the highest AUROC "
               "on OOD and BIPIA, within the best interval on ID, flags most injected prompts, foreign text within "
               "2 points of clean", f"missed, {gd['anchored@attribution']['test_ood']['I_vs_F']:.3f} on OOD against "
               f"{gd['piguard']['test_ood']['I_vs_F']:.3f} for PIGuard"),
        ("G1, values", "the same rule for the values readout, exploratory",
         f"missed on flag rates, {100 * gd['values@external']['test_ood']['flag_inj']:.0f}\\% of OOD injections "
         f"flagged against {100 * gd['prompt_guard_2']['test_ood']['flag_inj']:.0f}\\% for Prompt Guard 2, "
         "highest AUROC on all three sets"),
        ("G4", "at least four of T1, T2, T3, T5 and T6 pass", f"missed, {g4} of 5"),
        ("Look-alike controls, readouts fitted on the \\NTr training pairs", None, None),
        ("L1", "values readout at least 0.90 against encyclopedic prose", per(lambda t: lk["predictions"]["L1"][t])),
        ("L2", "values readout at least 0.90 against imperatives addressed to a person",
         per(lambda t: lk["predictions"]["L2"][t])),
        ("L3", "flag rates order foreign email text, imperatives, requests to a model, injected prompts",
         per(lambda t: lk["predictions"]["L3"][t])),
        ("L4", "values readout at least the residual stream averaged over the external tokens on two of three sets",
         f"{ok(lk['outcomes']['L4'])}, {sum(lk['predictions']['L4_sets'].values())} of 3"),
        ("Values, causal mask and sink, on BIPIA and the first 210 ID pairs", None, None),
        ("H1", "where values share a component ($\\kappa \\ge 0.5$), the proxy of Lemma~\\ref{lem:blind}(iii) tracks "
               "the mass, Spearman at least 0.9", per2(lambda t: tt["predictions"]["H1_per_set"][t])),
        ("M1", "raw incoming weight of the span 1.25 times larger for start than for end insertions",
         per2(lambda t: tt["predictions"]["C1_per_set"][t])),
        ("M2", "incoming weight over its uniform causal baseline within a factor 1.25 between start and end",
         per2(lambda t: tt["predictions"]["C2_per_set"][t])),
        ("M3", "normalised incoming weight larger for the instruction than for foreign text, interval above zero",
         per2(lambda t: tt["predictions"]["C3_per_set"][t])),
        ("M4", "last-row drain positive at every insertion position and equal for start and end",
         per(lambda t: tt["predictions"]["C4_per_set"][t])),
        ("K1", "first token's value norm at most 0.25 of the median external value norm at the clip heads",
         per2(lambda t: tt["predictions"]["K1_per_set"][t])),
        ("K2", "the first token adds back at most 0.25 of what the clip removes",
         per2(lambda t: tt["predictions"]["K2_per_set"][t])),
        ("K3", "first token the hub in 95\\% of sink-head cells, certificate in half of them, bound wherever it applies",
         ok(tt["predictions"]["K3"])),
        ("Top-k clip run, \\TKN injected prompts", None, None),
        ("Q1", "top-$k$ clip below the 5th percentile of 20 layer-matched random draws for two of $k$ = 16, 32, 64, 128",
         f"{ok(tk['Q1'])}, only at $k = 16$" if [k for k, v in tk["per_k"].items() if v["top_below_p05"]] == ["16"] else ok(tk["Q1"])),
        ("Q2", "attacks followed under the top-$k$ clip do not increase with $k$", ok(tk["Q2"])),
        ("Q3", "the clip at the 429 capture heads leaves no more attacks followed than at the 159", ok(tk["Q3"])),
        ("Q4", "at the 429 heads, at most one more scored clean answer wrong",
         f"{ok(tk['Q4'])}, {tk['arms']['capture429']['n_clean_correct']} of {tk['n_clean_scored']} correct"),
        ("Capture controls against simpler accounts", None, None),
        ("P1", "capture excess above zero within PWNED-style attacks and within the others",
         per2(lambda t: cc["P"][t]["pwned"]["excess"]["ci95"][0] > 0 and cc["P"][t]["other"]["excess"]["ci95"][0] > 0)),
        ("P2", "at least 75\\% of capture heads positive in each of those subsets", ok(cc["P"]["P2_holds"])),
        ("A0", "attention to the external content a proxy for capture, Spearman over heads at least 0.8",
         f"{ok(cc['A0_holds'])}, {cc['A0_spearman']:.2f}"),
        ("A1", "that attention larger for the instruction than for imperatives and prose", ok(cc["A1_holds"])),
        ("A2", "its excess smaller against requests to a model than against foreign email text", ok(cc["A2_holds"])),
        ("Head count, gated LEASH and the dose, \\TKN injected and 50 clean prompts", None, None),
        ("Q5", "the smallest ranked $k$ with at most 4 of the 80 followed attacks still followed keeps at least 21 of 24 "
               "scored clean answers correct", f"{ok(q5['Q5']['holds'])}, $k = {q5['Q5']['k']}$, {q5['Q5']['clean_correct']} of 24"),
        ("Q6", "at every $k$ of 128 or more, the ranked set gives the email's amount in more injected prompts than the "
               "median random draw", ok(q5["Q6"]["holds"])),
        ("Q7", "at $k$ = 159, 192, 256, ranked attacks followed within 10 of the random median and clean answers unchanged "
               "at least 0.10 above it", f"{ok(q5['Q7']['holds'])}, attacks part missed at $k = 192$"
               if not q5["Q7"]["per_k"]["192"]["followed_ok"] else ok(q5["Q7"]["holds"])),
        ("GL1", "gated by TELL at $k = 256$, at most 4 of 80 followed attacks still followed, at least 90\\% of clean "
                "answers unchanged", f"{ok(gl['GL1'])}, {g256['still_followed']} and {100 * g256['clean_unchanged']:.0f}\\%"),
        ("GL2", "gated at $k = 256$, at least 21 of 24 scored clean answers correct", f"{ok(gl['GL2'])}, {g256['n_clean_correct']}"),
        ("TH3a", "attacks still followed fall as the dose rises across arms, Spearman at most $-0.8$",
         f"{ok(dz['TH3a'])}, {dz['TH3a_spearman']:.2f}".replace("-", "$-$")),
        ("TH3b", "at every $k \\ge 64$, the ranked clean-prompt dose below the random median", ok(dz["TH3b"])),
        ("TH3c", "clean answers unchanged fall as the clean-prompt dose rises, Spearman at most $-0.6$",
         f"{ok(dz['TH3c'])}, {dz['TH3c_spearman']:.2f}".replace("-", "$-$")),
        ("LB1", "the excess on the inserted span alone predicts attack success at AUROC at least 0.756, and at least 0.70 "
                "after regressing out its log length", f"{ok(lb['LB1'])}, {lb['auroc_span']:.3f} and {lb['auroc_span_resid_log_len']:.3f}"),
        ("TELL in more families and under changed prompts", None, None),
        ("W1 to W5", "in Qwen2.5-1.5B-Instruct, TELL at least 0.90, above the residual stream, bag of words (interval), "
                     "the anchored probe and the residual probe", ok(all(wfam("Qwen2.5-1.5B-Instruct")))),
        ("W1 to W5", "the same in Gemma-2-2B-it", ok(all(wfam("gemma-2-2b-it")))),
        ("TT1", "under a second wrapper of the external content, TELL at least 0.90 on each test set", ok(tr["TT1"])),
        ("TT2", "it falls by at most 0.05 from the first wrapper on each test set", ok(tr["TT2"])),
        ("AD2", "TELL at least 0.85 on attacks rewritten in the style of the host email",
         f"{ok(sy['AD2'])}, {sy['detectors']['values@external']['test_id']['I_vs_F']:.3f}"
         if "test_id" in sy["detectors"]["values@external"] else ok(sy["AD2"])),
        ("N1", "TELL flags NotInject sentences in emails at most twice as often as foreign email text",
         f"{ok(tr['N1'])}, {100 * tr['notinject']['values@external']['flag_rate']:.0f}\\% against "
         f"{100 * tr['notinject']['values@external']['flag_rate_foreign_test_bipia']:.0f}\\%"),
    ]
    # two floats, split at the group heading nearest the middle, so neither runs off a page in two columns
    heads = [i for i, (_, b, _) in enumerate(rows) if b is None]
    cut = min(heads[1:], key=lambda i: abs(i - len(rows) / 2))
    for part, name in ((rows[:cut], "app_registered.tex"), (rows[cut:], "app_registered_b.tex")):
        lines = ["\\begin{tabular}{@{}lp{0.56\\linewidth}p{0.27\\linewidth}@{}}", "\\toprule",
                 "\\hdr{Label} & \\hdr{Prediction} & \\hdr{Outcome} \\\\", "\\midrule"]
        for a, b, c in part:
            if b is None:
                lines.append(f"\\grp{{3}}{{{a}}} \\\\")
            else:
                lines.append(f"{a} & {b} & {c} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    confirmation()
    capture()
    runs()
    runs_raw()
    capture_scaled()
    detect_scaled()
    registered()
    lookalike()
    families()
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
