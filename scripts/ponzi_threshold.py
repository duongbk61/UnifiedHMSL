import argparse
import csv
import os
import sys
from collections import defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np


APPENDIX_A_PONZI = {
    14: (23, 8, 15, 223), 21: (26, 7, 12, 224), 42: (25, 4, 13, 227),
    77: (24, 5, 14, 226), 100: (24, 6, 14, 225), 7: (26, 7, 12, 224),
    11: (26, 7, 12, 224), 33: (25, 7, 13, 224), 55: (26, 7, 12, 224),
    88: (27, 5, 11, 226),
}
RECALL_TARGETS = (0.70, 0.80, 0.90)
VAL_RECALL_POLICY = 0.80


def load(path):
    data = defaultdict(lambda: {"y": [], "p": []})
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["seed"]), row["split"].strip().lower())
            data[key]["y"].append(int(row["y_true"]))
            data[key]["p"].append(float(row["prob"]))
    return {k: (np.array(v["y"]), np.array(v["p"])) for k, v in data.items()}


def confusion(y, p, tau):
    pred = p >= tau
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return tp, fp, fn, tn


def f1(a, b, c):
    return 2 * a / (2 * a + b + c) if a else 0.0


def metrics(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1_pos = f1(tp, fp, fn)
    f1_neg = f1(tn, fn, fp)
    return {
        "Prec": 100 * prec, "Rec": 100 * rec, "F1": 100 * f1_pos,
        "Macro": 100 * (f1_pos + f1_neg) / 2,
        "Miss": 100 * fn / (tp + fn) if tp + fn else 0.0,
        "FAR": 100 * fp / (fp + tn) if fp + tn else 0.0,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def candidate_thresholds(p):
    s = np.unique(p)
    mids = (s[:-1] + s[1:]) / 2 if len(s) > 1 else np.array([])
    return np.concatenate([[s[0] - 1e-9], mids, [s[-1] + 1e-9]])


def pr_points(y, p):
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)

    p_sorted = p[order]
    last = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp)
    rec = tp / max(int(y.sum()), 1)
    return prec, rec


def average_precision(y, p):
    prec, rec = pr_points(y, p)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def best_f1_threshold(y, p):
    best_tau, best = 0.5, -1.0
    for tau in candidate_thresholds(p):
        tp, fp, fn, _ = confusion(y, p, tau)
        score = f1(tp, fp, fn)
        if score > best + 1e-12 or (abs(score - best) <= 1e-12 and tau > best_tau):
            best_tau, best = tau, score
    return float(best_tau)


def recall_threshold(y, p, target):
    best_tau = None
    for tau in candidate_thresholds(p):
        tp, _, fn, _ = confusion(y, p, tau)
        if tp + fn and tp / (tp + fn) >= target - 1e-12:
            best_tau = tau if best_tau is None else max(best_tau, tau)
    return float(best_tau if best_tau is not None else 0.0)


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def fmt(values, nd=2):
    m, s = mean_sd(values)
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def fmt_vi(values, nd=2):
    m, s = mean_sd(values)
    return f"{m:.{nd}f}$\\pm${s:.{nd}f}".replace(".", "{,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="analysis/out_ponzi")
    ap.add_argument("--no-appendix-check", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = load(args.csv)
    seeds = sorted({s for s, _ in data})
    missing = [s for s in seeds if (s, "val") not in data or (s, "test") not in data]
    if missing:
        raise SystemExit(f"Thiếu split val hoặc test cho seed: {missing}")

    lines = []
    log = lambda s="": (print(s), lines.append(s))


    log("== 0. Kiểm tra tại ngưỡng 0,5 so với Phụ lục A ==")
    for s in seeds:
        y, p = data[(s, "test")]
        cm = confusion(y, p, 0.5)
        ref = APPENDIX_A_PONZI.get(s)
        flag = "" if args.no_appendix_check or ref is None else ("  OK" if cm == ref else f"  KHÁC Phụ lục A {ref}")
        log(f"seed {s:>3}: (TP,FP,FN,TN) = {cm}{flag}")


    log("\n== 1. Average Precision (PR-AUC) trên test ==")
    ap_test = [average_precision(*data[(s, "test")]) * 100 for s in seeds]
    prev = [data[(s, "test")][0].mean() * 100 for s in seeds]
    log(f"AP = {fmt(ap_test)} %   (mức ngẫu nhiên = tỉ lệ dương = {np.mean(prev):.2f} %)")
    for s, a in zip(seeds, ap_test):
        log(f"  seed {s:>3}: AP = {a:.2f}")


    pct = int(VAL_RECALL_POLICY * 100)

    policies = [
        ("Mặc định τ = 0,5", r"Mặc định $\tau = 0{,}5$", lambda y, p: 0.5),
        ("τ cực đại F1 trên val", r"$\tau$ cực đại F1 trên validation", best_f1_threshold),
        (f"τ đạt Recall val ≥ {pct}%", rf"$\tau$ đạt Recall validation $\geq {pct}\%$",
         lambda y, p: recall_threshold(y, p, VAL_RECALL_POLICY)),
    ]
    log("\n== 2. Chính sách ngưỡng (chọn trên validation, đánh giá trên test) ==")
    table_rows = []
    for name, tex_name, choose in policies:
        taus, rows = [], []
        for s in seeds:
            tau = choose(*data[(s, "val")])
            taus.append(tau)
            rows.append(metrics(*confusion(*data[(s, "test")], tau)))
        cols = {k: [r[k] for r in rows] for k in rows[0]}
        log(f"\n[{name}]  τ = {fmt(taus, 3)}")
        for k in ("Prec", "Rec", "F1", "Macro", "Miss", "FAR"):
            log(f"  {k:<5} = {fmt(cols[k])} %")
        for k in ("TP", "FP", "FN", "TN"):
            log(f"  {k:<5} = {fmt(cols[k], 1)}")
        table_rows.append((tex_name, taus, cols))


    log("\n== 3. Điểm vận hành trên test (chỉ mô tả, ngưỡng đặt bằng chính nhãn test) ==")
    for target in RECALL_TARGETS:
        precs, fps = [], []
        for s in seeds:
            y, p = data[(s, "test")]
            tau = recall_threshold(y, p, target)
            m = metrics(*confusion(y, p, tau))
            precs.append(m["Prec"])
            fps.append(m["FP"])
        n_neg = int((data[(seeds[0], "test")][0] == 0).sum())
        log(f"Recall ≥ {int(target * 100)}%: Precision = {fmt(precs)} %, FP = {fmt(fps, 1)} / {n_neg}")


    grid = np.linspace(0, 1, 101)
    curves = []
    for s in seeds:
        prec, rec = pr_points(*data[(s, "test")])

        curves.append([prec[rec >= r].max() if np.any(rec >= r) else 0.0 for r in grid])
    curves = np.array(curves)
    pm, ps = curves.mean(0), curves.std(0, ddof=1) if len(seeds) > 1 else np.zeros(len(grid))
    with open(os.path.join(args.out, "pr_curve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recall", "precision_mean", "precision_std"])
        for r, m, sd in zip(grid, pm, ps):
            w.writerow([f"{r:.2f}", f"{m:.4f}", f"{sd:.4f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(grid, pm, color="#1f4e79", lw=1.8, label=f"UnifiedHMSL (AP = {np.mean(ap_test):.1f}%)")
    ax.fill_between(grid, np.clip(pm - ps, 0, 1), np.clip(pm + ps, 0, 1), color="#1f4e79", alpha=0.15, lw=0)
    ax.axhline(np.mean(prev) / 100, color="gray", ls="--", lw=1, label=f"Ngẫu nhiên ({np.mean(prev):.1f}%)")
    m05 = [metrics(*confusion(*data[(s, "test")], 0.5)) for s in seeds]
    ax.scatter([np.mean([m["Rec"] for m in m05]) / 100], [np.mean([m["Prec"] for m in m05]) / 100],
               color="#c00000", zorder=5, label="τ = 0,5")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"pr_curve.{ext}"), dpi=200)


    tex = [
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Chính sách ngưỡng & $\tau$ & Precision & Recall & Macro-F1 & FN / FP \\", r"\midrule",
    ]
    for name, taus, cols in table_rows:
        fnfp = f"{np.mean(cols['FN']):.1f} / {np.mean(cols['FP']):.1f}".replace(".", "{,}")
        tex.append(f"{name} & {fmt_vi(taus, 3)} & {fmt_vi(cols['Prec'])} & {fmt_vi(cols['Rec'])} & "
                   f"{fmt_vi(cols['Macro'])} & {fnfp} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(args.out, "table_threshold.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nĐã ghi kết quả vào {args.out}")


if __name__ == "__main__":
    main()
