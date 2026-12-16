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
    ch = json.load(open(REPO / "results" / "cpu" / f"capture_heads_{MODEL}.json", encoding="utf-8"))
    tr, te = ch["capture_per_layer_train"], ch["capture_per_layer_test"]
    L = len(tr)
    head = " & ".join(str(i) for i in range(L))
    lines = [f"\\begin{{tabular}}{{@{{}}l{'c' * L}@{{}}}}", "\\toprule",
             f"\\hdr{{Layer}} & {head} \\\\", "\\midrule",
             "training pairs & " + " & ".join(str(x) for x in tr) + " \\\\",
             "test pairs & " + " & ".join(str(x) for x in te) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    (OUT / "app_capture_layers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    heads = sorted(ch["capture_heads_train"], key=lambda k: -ch["dz_train"][f"{k[0]},{k[1]}"])[:12]
    lines = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule",
             "\\hdr{Head} & \\hdr{$d_z$, training} & \\hdr{$d_z$, test} \\\\", "\\midrule"]
    for l, h in heads:
        lines.append(f"L{l}\\,H{h} & {fmt(ch['dz_train'][f'{l},{h}'])} & {fmt(ch['dz_test'][f'{l},{h}'])} \\\\")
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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    confirmation()
    capture()
    runs()
    runs_raw()
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
