"""
python report_tools/plot_summary.py presentation/4_obecne_srodowisko/eval/summary.csv --out presentation/4_obecne_srodowisko/wyniki.png
"""
import argparse
import csv
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("summary")
parser.add_argument("--out", default="wyniki.png")
args = parser.parse_args()

NAMES = {
    "careful": "careful (ręczna, sprawdza luki)",
    "scripted": "scripted (ignoruje ruch)",
    "ppo_full_run200k": "PPO 200k, stary ruch",
    "dqn_full_run200k": "DQN 200k, stary ruch",
    "ppo_full_v1": "PPO v1, stary ruch (exploit)",
    "dqn_full_v2_v2_100k": "DQN 20k, nowy ruch, stara nagroda",
    "dqn_full_v3_mix_r2_v4_100k": "DQN 100k, nowy ruch + nowa nagroda",
    "ppo_full_v3_mix_r2_v4_100k": "PPO 140k, nowy ruch + nowa nagroda",
}


def name(p):
    if p in NAMES:
        return NAMES[p]
    m = re.match(r"(dqn|ppo)_.*_r2(?:_s(\d+))?_.*?(\d+k)", p)
    if m:
        return f"{m[1].upper()} {m[3]}, nowy ruch + nowa nagroda" + (f" (seed {m[2]})" if m[2] else "")
    return p


rows = list(csv.DictReader(open(args.summary, encoding="utf-8")))
pols = [r["policy"] for r in rows if r["traffic"] == "all"]
val = {(r["policy"], r["traffic"]): r for r in rows}
levels = [("moderate", "ruch umiarkowany", "#7aa6d6"), ("heavy", "ruch duży", "#2f5d8a")]
slow = [float(val[(p, "all")].get("slow_free_steps") or "nan") for p in pols]
show_slow = not all(np.isnan(slow))

fig, axes = plt.subplots(1, 2 if show_slow else 1, figsize=(13 if show_slow else 10, 0.6 * len(pols) + 1.4),
                         gridspec_kw={"width_ratios": [3, 1]} if show_slow else None, sharey=True, squeeze=False)
ax = axes[0, 0]
y = np.arange(len(pols))[::-1]
h = 0.38
for k, (lvl, label, color) in enumerate(levels):
    v = [float(val[(p, lvl)]["success_%"]) if (p, lvl) in val else 0 for p in pols]
    bars = ax.barh(y + (0.5 - k) * h, v, h, color=color, label=label)
    for b, x in zip(bars, v):
        ax.text(x + 1, b.get_y() + b.get_height() / 2, f"{x:.0f}", va="center", fontsize=8, color="#333")
ax.set_yticks(y, [f"{name(p)}  ({float(val[(p, 'all')]['success_%']):.0f}%)" for p in pols])
ax.set_xlim(0, 105)
ax.set_xlabel("sukces [%] (epizody testowe)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")

if show_slow:
    ax2 = axes[0, 1]
    ax2.barh(y, slow, 0.6, color="#c9733a")
    for yy, x in zip(y, slow):
        if not np.isnan(x):
            ax2.text(x + 0.2, yy, f"{x:.1f}", va="center", fontsize=8, color="#333")
    ax2.set_xlabel("kroki wolnej jazdy (< 15 m/s)\nna wolnej drodze, na epizod")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_xlim(0, max(np.nanmax(slow) * 1.25, 1))

fig.tight_layout()
fig.savefig(args.out, dpi=150)
print(f"saved {args.out}")
