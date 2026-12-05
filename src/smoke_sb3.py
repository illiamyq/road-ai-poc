import argparse
import os
import time
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_checker import check_env
from evaluate import run_episode
from policies import sb3_policy
from scenarios import make_scenario

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", default="full")
parser.add_argument("--obs", default="O2")
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--eval-episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

print(f"stable_baselines3={stable_baselines3.__version__} torch={torch.__version__} cuda={torch.cuda.is_available()}")

env = make_scenario(args.scenario, obs=args.obs)
check_env(env, warn=True)
print(f"check_env passed obs_space={env.observation_space.shape} actions={env.action_space.n}")

env.reset(seed=0)
start = time.perf_counter()
n = 0
for _ in range(2000):
    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    n += 1
    if terminated or truncated:
        env.reset()
print(f"raw env: {n / (time.perf_counter() - start):.0f} steps/s")
env.close()

MAKERS = {
    "DQN": lambda e: DQN(
        "MlpPolicy", e, buffer_size=50_000, learning_starts=500, seed=args.seed,
        device="cpu", tensorboard_log="runs/smoke",
    ),
    "PPO": lambda e: PPO(
        "MlpPolicy", e, n_steps=512, seed=args.seed, device="cpu", tensorboard_log="runs/smoke",
    ),
}

os.makedirs("models", exist_ok=True)
for name, make_model in MAKERS.items():
    train_env = make_scenario(args.scenario, split="train", obs=args.obs)
    model = make_model(train_env)
    start = time.perf_counter()
    model.learn(total_timesteps=args.steps, tb_log_name=name)
    elapsed = time.perf_counter() - start
    print(f"{name}: {args.steps / elapsed:.0f} steps/s including training, {elapsed:.1f} s")

    eval_env = make_scenario(args.scenario, obs=args.obs)
    rows = [
        run_episode(eval_env, sb3_policy(model), seed)
        for seed in range(30000, 30000 + args.eval_episodes)
    ]
    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    print(f"{name} eval on test seeds: {counts} mean_return={np.mean([r['return'] for r in rows]):.2f}")

    path = f"models/smoke_{name.lower()}"
    model.save(path)
    loaded = type(model).load(path, device="cpu")
    obs, _ = eval_env.reset(seed=30000)
    a1 = int(model.predict(obs, deterministic=True)[0])
    a2 = int(loaded.predict(obs, deterministic=True)[0])
    print(f"{name} save/load predictions equal: {a1 == a2}")
    train_env.close()
    eval_env.close()