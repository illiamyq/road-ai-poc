import gymnasium as gym
import numpy as np
import custom_env
from observations import OBS_VARIANTS, ObsVariant
from rules import make_env

SCENARIOS = {
    # inflow_rate: bots per second. w env chyba? mozna startowac dodawac w inflow ich wylacznie na start
    "full": {"vehicles_count": 10, "ramp_vehicles": 1, "inflow_rate": 0.5},
    "full_dense": {"vehicles_count": 20, "ramp_vehicles": 2, "inflow_rate": 1.0},
    # stare wersje
    "full_static": {"vehicles_count": 10, "ramp_vehicles": 1},
    "full_dense_static": {"vehicles_count": 20, "ramp_vehicles": 2},
}

SEEDS = {
    "train": range(0, 10000),
    "val": range(20000, 20020),
    "test": range(30000, 30100),
}


class SeedSplit(gym.Wrapper):
    def __init__(self, env, split, order_seed=0):
        super().__init__(env)
        self.split = split
        self.pool = list(SEEDS[split])
        self.rng = np.random.default_rng(order_seed)
        self.i = 0

    def reset(self, *, seed=None, options=None):
        if seed is None:
            if self.split == "train":
                seed = self.pool[int(self.rng.integers(len(self.pool)))]
            else:
                seed = self.pool[self.i % len(self.pool)]
                self.i += 1
        obs, info = self.env.reset(seed=seed, options=options)
        info["seed"] = seed
        return obs, info


def make_scenario(name, ruleset="basic", split=None, config=None, order_seed=0, obs=None, **kwargs):
    cfg = {**SCENARIOS[name], **(config or {})}
    goal = False
    if obs is not None:
        variant = OBS_VARIANTS[obs]
        cfg["observation"] = dict(variant["obs"])
        goal = variant["goal"]
    env = make_env(ruleset, env_id="custom-v0", config=cfg, **kwargs)
    if obs is not None:
        env = ObsVariant(env, goal)
    return env if split is None else SeedSplit(env, split, order_seed)