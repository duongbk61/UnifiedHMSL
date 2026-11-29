import argparse
import csv
import statistics
from collections import defaultdict


def metrics_one_run(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    prec_n = tn / (tn + fn) if tn + fn else 0.0
    rec_n = tn / (tn + fp) if tn + fp else 0.0
    f1_n = 2 * prec_n * rec_n / (prec_n + rec_n) if prec_n + rec_n else 0.0
    return {"Prec": 100 * prec, "Rec": 100 * rec,
            "F1": 100 * f1, "Macro": 100 * (f1 + f1_n) / 2}


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="runs_*.csv from run.py, or any CSV with columns task,seed,TP,FP,FN,TN")
    args = ap.parse_args()
    per_task = defaultdict(list)
    with open(args.csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cm = tuple(int(row[k]) for k in ("TP", "FP", "FN", "TN"))
            per_task[row["task"]].append((row["seed"], cm, metrics_one_run(*cm)))
    for task, runs in per_task.items():
        print(f"== {task} ==")
        for seed, cm, m in runs:
            print(f"seed {seed:>4} {cm}  " + "  ".join(f"{k} {v:.2f}" for k, v in m.items()))
        for key in ("Prec", "Rec", "F1", "Macro"):
            mu, sd = mean_sd([m[key] for _, _, m in runs])
            print(f"{key:<6} {mu:.2f} ± {sd:.2f}")
        for i, key in enumerate(("TP", "FP", "FN", "TN")):
            values = [cm[i] for _, cm, _ in runs]
            print(f"{key:<6} {statistics.mean(values):.1f} (min {min(values)}, max {max(values)})")


if __name__ == "__main__":
    main()
