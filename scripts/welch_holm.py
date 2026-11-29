import argparse
import csv
import math

TABLE_4_10 = {
    "UnifiedHMSL": ((84.21, 1.56), (98.07, 0.48)),
    "Single-task": ((83.32, 1.18), (97.88, 0.27)),
    "HGT": ((82.02, 0.85), (96.18, 0.57)),
    "Meta-IFD": ((79.76, 1.99), (97.30, 0.60)),
    "Mean fusion (MT-HGNN)": ((80.55, 1.92), (97.04, 0.39)),
    "Concatenation fusion": ((80.98, 1.89), (97.01, 1.25)),
    "Generative path only": ((81.60, 1.90), (97.20, 0.53)),
    "Raw-feature path only": ((79.50, 2.32), (96.80, 0.51)),
}


def t_sf(t, df, N=40000, U=300.0):
    pdf = lambda x: math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) \
        / math.sqrt(df * math.pi) * (1 + x * x / df) ** (-(df + 1) / 2)
    t = abs(t); h = (U - t) / N; s = pdf(t) + pdf(U)
    for i in range(1, N):
        s += pdf(t + i * h) * (4 if i % 2 else 2)
    return s * h / 3


def welch_df(s1, s2, n=10):
    a, b = s1 ** 2 / n, s2 ** 2 / n
    return (a + b) ** 2 / (a * a / (n - 1) + b * b / (n - 1))


def welch(m1, s1, m2, s2, n=10):
    a, b = s1 ** 2 / n, s2 ** 2 / n
    df = (a + b) ** 2 / (a * a / (n - 1) + b * b / (n - 1))
    return 2 * t_sf((m1 - m2) / math.sqrt(a + b), df)


def t_crit(df, alpha=0.05):
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 2 * t_sf(mid, df, N=4000) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run, m = [0.0] * len(pvals), 0.0, len(pvals)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def load_table(path):
    table = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["model"]] = ((float(row["ponzi_mean"]), float(row["ponzi_std"])),
                                   (float(row["phish_mean"]), float(row["phish_std"])))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="optional CSV: model,ponzi_mean,ponzi_std,phish_mean,phish_std (first row = reference)")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    table = load_table(args.csv) if args.csv else TABLE_4_10
    names = list(table)
    ref, others = names[0], names[1:]
    rows, pvals = [], []
    for name in others:
        for task in (0, 1):
            (m1, s1), (m2, s2) = table[ref][task], table[name][task]
            df = welch_df(s1, s2, args.n)
            se = math.sqrt(s1 ** 2 / args.n + s2 ** 2 / args.n)
            half = t_crit(df) * se
            rows.append((name, task, m1 - m2, m1 - m2 - half, m1 - m2 + half))
            pvals.append(welch(m1, s1, m2, s2, args.n))
    adj = holm(pvals)
    print(f"Reference: {ref}; {len(pvals)} comparisons, Holm-adjusted")
    print(f"{'Comparator':<26}{'Task':<8}{'Delta':>8}{'95% CI':>20}{'p_raw':>10}{'p_Holm':>10}")
    for (name, task, d, lo, hi), p, pa in zip(rows, pvals, adj):
        task_name = "Ponzi" if task == 0 else "Phish"
        p_str = "<0.001" if pa < 0.001 else f"{pa:.3f}"
        print(f"{name:<26}{task_name:<8}{d:>+8.2f}{f'[{lo:+.2f}; {hi:+.2f}]':>20}{p:>10.4f}{p_str:>10}")


if __name__ == "__main__":
    main()
