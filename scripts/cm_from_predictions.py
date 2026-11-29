import argparse
import csv
import statistics
from collections import defaultdict

from metrics_from_cm import metrics_one_run


def confusion(path, split="test"):
    counts = defaultdict(lambda: [0, 0, 0, 0])
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if "split" in row and row["split"] != split:
                continue
            seed = row.get("seed", "0")
            y, p = int(row["y_true"]), int(row["y_pred"])
            if y == 1 and p == 1:
                counts[seed][0] += 1
            elif y == 0 and p == 1:
                counts[seed][1] += 1
            elif y == 1 and p == 0:
                counts[seed][2] += 1
            else:
                counts[seed][3] += 1
    return {seed: tuple(c) for seed, c in counts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="preds_*.csv from run.py --save_preds")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    per_seed = confusion(args.csv, args.split)
    macros = []
    for seed, cm in per_seed.items():
        m = metrics_one_run(*cm)
        macros.append(m["Macro"])
        print(f"seed {seed:>4} (TP, FP, FN, TN) = {cm}  Macro-F1 {m['Macro']:.2f}")
    if len(macros) > 1:
        print(f"Macro-F1 {statistics.mean(macros):.2f} ± {statistics.stdev(macros):.2f}")


if __name__ == "__main__":
    main()
