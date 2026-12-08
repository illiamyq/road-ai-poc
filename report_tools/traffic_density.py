"""
python report_tools/traffic_density.py --scenario full --split test --episodes 20
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import argparse
import numpy as np
import policies
from scenarios import SCENARIOS, SEEDS, make_scenario

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", default="full", choices=list(SCENARIOS))
parser.add_argument("--ruleset", default="soft")
parser.add_argument("--split", default="test", choices=list(SEEDS))
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--policy", default="scripted")
args = parser.parse_args()

env = make_scenario(args.scenario, ruleset=args.ruleset)
policy = policies.POLICIES[args.policy]()
base = env.unwrapped
stats = []
for seed in list(SEEDS[args.split])[:args.episodes]:
    obs, _ = env.reset(seed=seed)
    done, n50, ahead, behind = False, [], [], []
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        done = terminated or truncated
        ex = base.vehicle.position[0]
        d = [v.position[0] - ex for v in base.road.vehicles if v is not base.vehicle]
        n50.append(sum(abs(x) < 50 for x in d))
        ahead.append(sum(0 < x < 100 for x in d))
        behind.append(sum(-100 < x < 0 for x in d))
    s = (np.mean(n50), np.mean(ahead), np.mean(behind), np.mean(np.array(n50) == 0))
    stats.append(s)
    print(f"seed {seed}: within50 {s[0]:.2f}  ahead100 {s[1]:.2f}  behind100 {s[2]:.2f}  empty50 {s[3]:.2f}  crashed {info['crashed']}")
a = np.array(stats)
print(f"MEAN within50 {a[:, 0].mean():.2f} (min {a[:, 0].min():.2f}, max {a[:, 0].max():.2f})  "
      f"ahead100 {a[:, 1].mean():.2f}  behind100 {a[:, 2].mean():.2f}  empty50 {a[:, 3].mean():.2f}")
env.close()
