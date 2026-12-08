import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from observations import OBS_VARIANTS
from rules import RULESETS
from scenarios import SCENARIOS, make_scenario
from wrappers import IsSuccess

REWARD_PROFILES = {
    "default": {},
    # crash mysle trzeba przetestowac duzo gorszy wynik niz dla surviving?
    "shaped": {
        "collision_reward": -5.0,
        "goal_reward": 5.0,
        "goal_once": True,
        "miss_reward": -3.0,
        "high_speed_reward": 0.1,
        "reward_speed_range": [15, 30],
    },
    "shaped_v2": {
        "collision_reward": -5.0,
        "goal_reward": 5.0,
        "goal_once": True,
        "miss_reward": -3.0,
        "timeout_reward": -1.0,
        "high_speed_reward": 0.2,
        "reward_speed_range": [15, 25],
        "slow_reward": -0.1,
        "slow_speed": 15.0,
        "slow_free_gap": 40.0,
    },
}
UPDATE_RATIO = 0.25
ALGOS = {"dqn": DQN, "ppo": PPO}
GAMMA = 0.95  # 1  decyzja w sekunde 1/20 horyzont
NET = [256, 256]


def hyperparams(algo, n_envs):
    if algo == "dqn":
        return {
            "learning_rate": 5e-4,
            "buffer_size": 100_000,
            "learning_starts": 2000,
            "batch_size": 64,
            "gamma": GAMMA,
            "train_freq": 1,
            "gradient_steps": max(1, round(UPDATE_RATIO * n_envs)),
            "target_update_interval": 1000,
            "exploration_fraction": 0.3,
            "exploration_final_eps": 0.05,
            "policy_kwargs": {"net_arch": NET},
        }
    return {
        "learning_rate": 3e-4,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": GAMMA,
        "ent_coef": 0.01,
        "policy_kwargs": {"net_arch": NET},
    }


def env_factory(scenario, ruleset, overrides, obs, split, order_seed):
    def make():
        env = make_scenario(
            scenario, ruleset=ruleset, split=split, config=dict(overrides), order_seed=order_seed, obs=obs
        )
        return Monitor(IsSuccess(env))

    return make


def git(*cmd):
    try:
        return subprocess.run(["git", *cmd], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", required=True, choices=list(ALGOS))
    parser.add_argument("--scenario", default="full", choices=list(SCENARIOS))
    parser.add_argument("--obs", default="O2", choices=list(OBS_VARIANTS))
    parser.add_argument("--reward", default="shaped", choices=list(REWARD_PROFILES))
    parser.add_argument("--ruleset", default="soft", choices=list(RULESETS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--tag", default="")
    parser.add_argument("--resume", default=None, help="Wznów trening z modelu .zip")
    args = parser.parse_args()

    name = f"{args.algo}_{args.scenario}_{args.obs}_{args.reward}_{args.ruleset}_s{args.seed}"
    if args.tag:
        name += f"_{args.tag}"
    run_dir = os.path.join("runs", name)
    if os.path.exists(run_dir):
        sys.exit(f"{run_dir} already exists")
    os.makedirs(run_dir)

    torch.set_num_threads(1)
    overrides = dict(REWARD_PROFILES[args.reward])
    hp = hyperparams(args.algo, args.n_envs)
    venv = SubprocVecEnv(
        [
            env_factory(args.scenario, args.ruleset, overrides, args.obs, "train", args.seed * 100 + i)
            for i in range(args.n_envs)
        ]
    )
    eval_env = env_factory(args.scenario, args.ruleset, overrides, args.obs, "val", 0)()

    status = git("status", "--porcelain")
    config = {
        "run": name,
        "args": vars(args),
        "resume_from": args.resume,
        "hyperparams": hp,
        "obs_dim": int(venv.observation_space.shape[0]),
        "torch_threads": 1,
        "versions": {
            "python": platform.python_version(),
            "stable-baselines3": version("stable-baselines3"),
            "torch": version("torch"),
            "gymnasium": version("gymnasium"),
            "highway-env": version("highway-env"),
            "numpy": version("numpy"),
        },
        "git": {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)},
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    if args.resume:
        model = ALGOS[args.algo].load(
            args.resume,
            env=venv,
            device="cpu",
        )
    else:
        model = ALGOS[args.algo](
            "MlpPolicy", venv, seed=args.seed, device="cpu",
            tensorboard_log=os.path.join(run_dir, "tb"), **hp
        )
    callback = EvalCallback(
        eval_env,
        n_eval_episodes=args.eval_episodes,
        eval_freq=max(args.eval_every // args.n_envs, 1) if args.steps >= args.eval_every else 1,
        log_path=os.path.join(run_dir, "eval"),
        best_model_save_path=os.path.join(run_dir, "best"),
        deterministic=True,
        verbose=1,
    )

    start = time.perf_counter()
    model.learn(
        total_timesteps=args.steps,
        callback=callback,
        tb_log_name="train",
        reset_num_timesteps=not bool(args.resume),
    )
    elapsed = time.perf_counter() - start
    model.save(os.path.join(run_dir, "final"))

    data = np.load(os.path.join(run_dir, "eval", "evaluations.npz"))
    evals = []
    for i, t in enumerate(data["timesteps"]):
        row = {
            "timesteps": int(t),
            "mean_return": float(data["results"][i].mean()),
            "mean_length": float(data["ep_lengths"][i].mean()),
        }
        if "successes" in data.files:
            row["success_rate"] = float(np.mean(data["successes"][i]))
        evals.append(row)
        print("eval " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    result = {"elapsed_s": elapsed, "steps_per_s": args.steps / elapsed, "evals": evals}
    n_updates = getattr(model, "_n_updates", None)
    if args.algo == "dqn" and n_updates is not None:
        result["n_updates"] = int(n_updates)
        result["updates_per_transition"] = n_updates / max(args.steps - hp["learning_starts"], 1)
    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"done {name}: {elapsed:.0f} s, {args.steps / elapsed:.0f} steps/s, run dir {run_dir}")
    if "updates_per_transition" in result:
        print(f"n_updates={result['n_updates']} updates_per_transition={result['updates_per_transition']:.2f}")

    venv.close()
    eval_env.close()


if __name__ == "__main__":
    main()