import argparse
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


parser = argparse.ArgumentParser()
parser.add_argument("csv")
parser.add_argument("--out", default=None)
args = parser.parse_args()

df = pd.read_csv(args.csv)
rows = []
for (scenario, policy), g in df.groupby(["scenario", "policy"], sort=False):
    row = {"scenario": scenario, "policy": policy, "n": len(g)}
    for col in ("success", "crash", "miss", "timeout"):
        lo, hi = wilson(int(g[col].sum()), len(g))
        row[col] = f"{g[col].mean():.2f} [{lo:.2f},{hi:.2f}]"
    for col in ("return", "steps", "mean_speed", "v_gap", "v_speed", "v_pass", "min_headway"):
        s = g[col].dropna()
        row[col] = f"{s.mean():.2f}±{s.std():.2f}" if len(s) else "n/a"
    rows.append(row)

out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
print(out.to_string(index=False))
out.to_csv(args.out or args.csv.replace(".csv", "_summary.csv"), index=False)