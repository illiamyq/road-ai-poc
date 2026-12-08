"""
python report_tools/eval_mix.py --policy careful --episodes 100
python report_tools/eval_mix.py --summarize
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import argparse
import csv
import glob
import os
import re
import numpy as np
import policies
from evaluate import FIELDS, load_model, run_episode
from scenarios import SEEDS, make_scenario

LEVELS = {"full_v3": "moderate", "full_v3_heavy": "heavy"}

parser = argparse.ArgumentParser()
parser.add_argument("--policy", help="name from policies.POLICIES or an SB3 .zip")
parser.add_argument("--scenarios", nargs="+", default=list(LEVELS))
parser.add_argument("--episodes", type=int, default=50, help="total, split evenly across --scenarios")
parser.add_argument("--split", default="test", choices=list(SEEDS))
parser.add_argument("--ruleset", default="soft")
parser.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "presentation", "4_obecne_srodowisko", "eval"))
parser.add_argument("--summarize", action="store_true")
args = parser.parse_args()


def near50(env):
    base = env.unwrapped
    ex = base.vehicle.position[0]
    return sum(abs(v.position[0] - ex) < 50 for v in base.road.vehicles if v is not base.vehicle)


def evaluate():
    if args.policy.endswith(".zip"):
        policy, obs, label = load_model(args.policy)
    else:
        policy, obs, label = policies.POLICIES[args.policy](), None, args.policy
    per = args.episodes // len(args.scenarios)
    seeds = list(SEEDS[args.split])[:per]
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"episodes_{label}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["traffic"] + FIELDS + ["cars_within50"])
        w.writeheader()
        for sc in args.scenarios:
            env = make_scenario(sc, ruleset=args.ruleset, obs=obs)
            counts = []
            orig_step = env.step

            def step(action):
                r = orig_step(action)
                counts.append(near50(env))
                return r

            env.step = step
            for seed in seeds:
                counts.clear()
                row = {"traffic": LEVELS.get(sc, sc), "scenario": sc, "policy": label, "ruleset": args.ruleset,
                       "split": args.split}
                row.update(run_episode(env, policy, seed))
                row["cars_within50"] = round(float(np.mean(counts)), 2)
                w.writerow(row)
                f.flush()
                print(f"{label} {sc} seed={seed} {row['outcome']} steps={row['steps']}", flush=True)
            env.close()
    print(f"wrote {out}")


def summarize():
    rows = []
    for p in sorted(glob.glob(os.path.join(args.out_dir, "episodes_*.csv"))):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((r["policy"], r["traffic"]), []).append(r)
        groups.setdefault((r["policy"], "all"), []).append(r)
    out = []
    for (pol, traffic), g in groups.items():
        mean = lambda k: float(np.mean([float(r[k]) for r in g]))
        hw = [float(r["min_headway"]) for r in g if r["min_headway"] != ""]
        out.append({
            "policy": re.sub(r"_O2_shaped_v2_soft_s(\d+)", lambda m: "_r2" + ("" if m[1] == "0" else f"_s{m[1]}"), pol).replace("_O2_shaped_soft_s0", "").replace("_best", ""), "traffic": traffic, "episodes": len(g),
            "success_%": round(100 * mean("success"), 1), "crash_%": round(100 * mean("crash"), 1),
            "miss_%": round(100 * mean("miss"), 1), "timeout_%": round(100 * mean("timeout"), 1),
            "mean_return": round(mean("return"), 2), "mean_speed": round(mean("mean_speed"), 1),
            "mean_steps": round(mean("steps"), 1), "rule_violations": round(mean("v_gap") + mean("v_speed") + mean("v_pass"), 2),
            "median_min_headway_s": round(float(np.median(hw)), 2) if hw else "",
            "cars_within50": round(mean("cars_within50"), 2),
            "slow_free_steps": round(mean("slow_free"), 2) if all(r.get("slow_free") for r in g) else "",
        })
    order = {"all": 0, "moderate": 1, "heavy": 2}
    best = {o["policy"]: o["success_%"] for o in out if o["traffic"] == "all"}
    out.sort(key=lambda o: (-best[o["policy"]], o["policy"], order.get(o["traffic"], 9)))
    keys = list(out[0])
    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(o[k]) for k in keys) + " |" for o in out]
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    write_xlsx(out, keys)


PL_COLS = {
    "policy": "polityka", "traffic": "ruch", "episodes": "epizody", "success_%": "sukces %", "crash_%": "kolizja %",
    "miss_%": "pominięty zjazd %", "timeout_%": "limit czasu %", "mean_return": "śr. nagroda",
    "mean_speed": "śr. prędkość [m/s]", "mean_steps": "śr. liczba kroków", "rule_violations": "naruszenia przepisów / ep.",
    "median_min_headway_s": "mediana min. odstępu [s]", "cars_within50": "aut w promieniu 50 m",
    "slow_free_steps": "wolna jazda na wolnej drodze / ep.",
}
TRAFFIC_PL = {"all": "razem", "moderate": "umiarkowany", "heavy": "duży"}


def write_xlsx(out, keys):
    try:
        from openpyxl import Workbook
        from openpyxl.formatting.rule import ColorScaleRule
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "results"
    ws.append([PL_COLS.get(k, k) for k in keys])
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for o in out:
        ws.append([TRAFFIC_PL.get(o[k], o[k]) if k == "traffic" else o[k] for k in keys])
        if o["traffic"] == "all":
            for c in ws[ws.max_row]:
                c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="EEF2F8")
    n = ws.max_row
    red, yellow, green = "F8696B", "FFEB84", "63BE7B"
    for col, lo, hi in (("D", red, green), ("E", green, red)):
        ws.conditional_formatting.add(f"{col}2:{col}{n}", ColorScaleRule(
            start_type="num", start_value=0, start_color=lo, mid_type="num", mid_value=50, mid_color=yellow,
            end_type="num", end_value=100, end_color=hi))
    ws.column_dimensions["A"].width = 24
    ws.freeze_panes = "C2"
    per = max(int(o["episodes"]) for o in out if o["traffic"] != "all")
    first = SEEDS["test"][0]
    ws.cell(n + 2, 1, f"seedy testowe {first}-{first + per - 1} na każdy poziom ruchu; pogrubione = oba poziomy razem")
    wb.save(os.path.join(args.out_dir, "summary.xlsx"))


summarize() if args.summarize else evaluate()
