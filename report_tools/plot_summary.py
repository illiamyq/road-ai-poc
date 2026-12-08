"""
python report_tools/plot_summary.py presentation/4_obecne_srodowisko/eval/summary.csv --out-dir presentation/4_obecne_srodowisko
"""
import argparse
import csv
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("summary")
parser.add_argument("--out-dir", default=".")
args = parser.parse_args()

NAMES = {
    "careful": "careful",
    "scripted": "scripted",
    "ppo_full_run200k": "PPO, stary ruch",
    "dqn_full_run200k": "DQN, stary ruch",
    "ppo_full_v1": "PPO v1",
    "dqn_full_v2_v2_100k": "DQN 20k",
    "dqn_full_v3_mix_r2_v4_100k": "DQN",
    "ppo_full_v3_mix_r2_v4_100k": "PPO",
}


def name(p):
    if p in NAMES:
        return NAMES[p]
    m = re.match(r"(dqn|ppo)_.*_r2(?:_s(\d+))?_", p)
    if m:
        return m[1].upper() + (f" (seed {m[2]})" if m[2] else "")
    return p


rows = list(csv.DictReader(open(args.summary, encoding="utf-8")))
val = {(r["policy"], r["traffic"]): r for r in rows}
pols = [r["policy"] for r in rows if r["traffic"] == "all"]
y = np.arange(len(pols))[::-1]
labels = [name(p) for p in pols]
os.makedirs(args.out_dir, exist_ok=True)


def finish(fig, ax, caption, out):
    ax.set_yticks(y, labels)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(caption, loc="left", fontsize=11, color="#333")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, out), dpi=150)
    print(f"saved {os.path.join(args.out_dir, out)}")


fig, ax = plt.subplots(figsize=(9, 0.7 * len(pols) + 1.6))
h = 0.38
for k, (lvl, label, color) in enumerate([("moderate", "ruch umiarkowany", "#7aa6d6"), ("heavy", "ruch duży", "#2f5d8a")]):
    v = [float(val[(p, lvl)]["success_%"]) if (p, lvl) in val else 0 for p in pols]
    bars = ax.barh(y + (0.5 - k) * h, v, h, color=color, label=label)
    for b, x in zip(bars, v):
        ax.text(x + 1, b.get_y() + b.get_height() / 2, f"{x:.0f}%", va="center", fontsize=9, color="#333")
for yy, p in zip(y, pols):
    ax.text(103, yy, f"{float(val[(p, 'all')]['success_%']):.0f}%", va="center", fontsize=10, fontweight="bold")
ax.set_xlim(0, 118)
ax.set_xticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)])
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=2)
finish(fig, ax, "100 przejazdów testowych na każdą politykę (50 w ruchu umiarkowanym, 50 w dużym)", "wyniki_sukces.png")

slow = [float(val[(p, "all")].get("slow_free_steps") or 0) for p in pols]
fig, ax = plt.subplots(figsize=(9, 0.6 * len(pols) + 1.6))
ax.barh(y, slow, 0.6, color="#c9733a")
for yy, x in zip(y, slow):
    ax.text(x + 0.1, yy, f"{x:.1f} s".replace(".", ","), va="center", fontsize=10, color="#333")
ax.set_xlim(0, max(max(slow) * 1.25, 1))
ax.set_xlabel("średnio sekund na przejazd")
finish(fig, ax, "wolniej niż 15 m/s", "wyniki_wolna_jazda.png")
