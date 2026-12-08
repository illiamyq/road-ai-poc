import argparse
import csv
import json
import os
import numpy as np
import policies
from scenarios import SEEDS, make_scenario

FIELDS = [
    "scenario", "policy", "ruleset", "split", "seed", "outcome", "success", "crash", "miss",
    "timeout", "return", "steps", "sim_time", "mean_speed", "v_gap", "v_speed", "v_pass", "min_headway", "slow_free",
]


def headway(env):
    base = env.unwrapped
    ego = base.vehicle
    front, _ = base.road.neighbour_vehicles(ego)
    if front is None:
        return np.inf
    return (front.position[0] - ego.position[0]) / max(ego.speed, 1.0)


def outcome(info):
    if info["crashed"]:
        return "crash"
    if info["success"]:
        return "success"
    if info["missed"]:
        return "miss"
    return "timeout"


def run_episode(env, policy, seed):
    obs, info = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    speeds, viol, hw, slow = [], {"gap": 0, "speed": 0, "pass": 0}, np.inf, 0
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs, env))
        total += reward
        steps += 1
        speeds.append(env.unwrapped.vehicle.speed)
        for k, v in info.get("violations", {}).items():
            viol[k] += int(v)
        hw = min(hw, headway(env))
        slow += int(getattr(env.unwrapped, "_slow_on_free_road", lambda: False)())
        done = terminated or truncated
    out = outcome(info)
    return {
        "seed": seed,
        "outcome": out,
        "success": int(out == "success"),
        "crash": int(out == "crash"),
        "miss": int(out == "miss"),
        "timeout": int(out == "timeout"),
        "return": total,
        "steps": steps,
        "sim_time": env.unwrapped.time,
        "mean_speed": float(np.mean(speeds)),
        "v_gap": viol["gap"],
        "v_speed": viol["speed"],
        "v_pass": viol["pass"],
        "min_headway": hw if np.isfinite(hw) else "",
        "slow_free": slow,
    }


def load_model(path):
    from stable_baselines3 import DQN, PPO

    run_dir = os.path.dirname(os.path.abspath(path))
    if os.path.basename(run_dir) == "best":
        run_dir = os.path.dirname(run_dir)
    config_path = os.path.join(run_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            args = json.load(f)["args"]
        algo = args["algo"]
        obs = args["obs"]
    else:
        name = os.path.basename(run_dir)
        parts = name.split("_")
        algo = parts[0] if parts else "dqn"
        obs = next((p for p in parts if p in ("LIB", "O0", "O1", "O2")), "O2")
    model = {"dqn": DQN, "ppo": PPO}[algo].load(path, device="cpu")
    which = "best" if os.path.basename(os.path.dirname(os.path.abspath(path))) == "best" else "final"
    label = f"{os.path.basename(run_dir)}_{which}"
    return policies.sb3_policy(model), obs, label


def evaluate(policy_name, scenario, split, episodes, ruleset, rows, writer):
    if policy_name.endswith(".zip"):
        policy, obs, policy_name = load_model(policy_name)
    else:
        policy, obs = policies.POLICIES[policy_name](), None
    env = make_scenario(scenario, ruleset=ruleset, obs=obs)
    seeds = list(SEEDS[split])[:episodes]
    for seed in seeds:
        row = {"scenario": scenario, "policy": policy_name, "ruleset": ruleset, "split": split}
        row.update(run_episode(env, policy, seed))
        rows.append(row)
        writer.writerow(row)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=["full", "full_dense"])
    # wyjdzie name z pretrained policies e.g (runs/<run>/best/best_model.zip)
    parser.add_argument("--policies", nargs="+", default=["random", "idle", "scripted"])
    parser.add_argument("--split", default="test", choices=list(SEEDS))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--ruleset", default="basic")
    parser.add_argument("--out", default="results/baselines.csv")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for scenario in args.scenarios:
            for name in args.policies:
                evaluate(name, scenario, args.split, args.episodes, args.ruleset, rows, writer)
                f.flush()
                sub = [r for r in rows if r["scenario"] == scenario and r["policy"] == rows[-1]["policy"]]
                rate = sum(r["success"] for r in sub) / len(sub)
                print(f"{scenario} {name} episodes={len(sub)} success={rate:.2f}")
    print(f"wrote {args.out}")