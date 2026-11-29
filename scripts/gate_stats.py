import argparse
import csv
from collections import defaultdict

import numpy as np

TASK_OF_TYPE = {"CA": "Ponzi", "EOA": "Phish"}


def load(path):
    data = defaultdict(lambda: defaultdict(list))
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if TASK_OF_TYPE.get(row["node_type"]) != row["task"]:
                continue
            key = (row["stage"], int(row["seed"]), row["node_type"])
            for name in ("alpha_gc", "alpha_cg", "alpha_tcg"):
                if row[name] != "":
                    data[key][name].append(float(row[name]))
            data[key]["y_true"].append(int(row["y_true"]))
    return {k: {n: np.array(v) for n, v in d.items()} for k, d in data.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="gates_*.csv from run.py --dump_gates")
    ap.add_argument("--flat", type=float, default=0.03)
    ap.add_argument("--fixed", type=float, default=0.004)
    args = ap.parse_args()
    data = load(args.csv)
    seeds = sorted({s for _, s, _ in data})
    print("Node set: labelled test targets of the task predicted on that node type "
          "(CA nodes of the Ponzi test split, EOA nodes of the phishing test split).")
    print("One CPA gate = one (seed, node type, direction) triple; its std is taken over that node set.\n")

    gates = []
    for seed in seeds:
        for nt in ("CA", "EOA"):
            d = data.get(("best", seed, nt), {})
            for name in ("alpha_gc", "alpha_cg"):
                if name in d:
                    gates.append((seed, nt, name, d[name].mean(), d[name].std(ddof=1)))
    if gates:
        print("== CPA gates (trained checkpoint) ==")
        for seed, nt, name, mu, sd in gates:
            print(f"seed {seed:>4} {nt:<4} {name}: mean {mu:.4f} std {sd:.4f}")
        n_flat = sum(sd < args.flat for *_, sd in gates)
        n_fixed = sum(sd <= args.fixed and abs(mu - 0.5) < 0.05 for *_, mu, sd in gates)
        print(f"{n_flat}/{len(gates)} gates with std < {args.flat}; "
              f"{n_fixed} with std <= {args.fixed} and mean within 0.05 of 0.5\n")

    if any("alpha_tcg" in d for d in data.values()):
        print("== TCG gate (alpha = weight of generative path) ==")
        for seed in seeds:
            for nt in ("CA", "EOA"):
                best = data.get(("best", seed, nt), {})
                init = data.get(("init", seed, nt), {})
                if "alpha_tcg" not in best:
                    continue
                a, y = best["alpha_tcg"], best["y_true"]
                line = (f"seed {seed:>4} {nt:<4} fraud {a[y == 1].mean():.2f} / legit {a[y == 0].mean():.2f}"
                        f"  std {a.std(ddof=1):.4f}")
                if "alpha_tcg" in init:
                    s0 = init["alpha_tcg"].std(ddof=1)
                    line += f"  init std {s0:.4f}  ratio {a.std(ddof=1) / s0:.2f}"
                print(line)


if __name__ == "__main__":
    main()
