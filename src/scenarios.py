import gymnasium as gym
import numpy as np
import custom_env
from observations import OBS_VARIANTS, ObsVariant
from rules import make_env
from road_layout import merge_layout, exit_layout, merge_exit_layout

TRAFFIC = {
    "moderate": {"vehicles_count": 8, "ramp_vehicles": 1, "density_target": 6},
    "heavy": {"vehicles_count": 14, "ramp_vehicles": 2, "density_target": 10},
}
V2 = {"spawn_mode": "window", "bot_speed_range": [15, 28], "conflict_prob": 0.6, **TRAFFIC["moderate"]}

SCENARIOS = {
    "merge_light": {
        "layout": merge_layout(before=150.0, converge=80.0, parallel=120.0, tail=200.0),
        "vehicles_count": 5,
        "ramp_vehicles": 1,
        "inflow_rate": 0.0,
        "ego_speed": 20.0,
    },
    "merge_dense": {
        "layout": merge_layout(before=150.0, converge=40.0, parallel=80.0, tail=200.0),
        "vehicles_count": 15,
        "ramp_vehicles": 2,
        "inflow_rate": 0.5,
        "ego_speed": 20.0,
    },
    "exit_light": {
        "layout": exit_layout(approach=500.0, exit_length=150.0, tail=200.0),
        "vehicles_count": 5,
        "ramp_vehicles": 0,
        "inflow_rate": 0.0,
    },
    "exit_dense": {
        "layout": exit_layout(approach=400.0, exit_length=60.0, tail=150.0),
        "vehicles_count": 20,
        "ramp_vehicles": 0,
        "inflow_rate": 0.5,
    },
    "jam": {
        "layout": merge_exit_layout(
            before=150.0,
            converge=80.0,
            parallel=80.0,
            cruise=400.0,
            exit_length=150.0,
            tail=200.0,
        ),
        "vehicles_count": 30,
        "ramp_vehicles": 3,
        "inflow_rate": 1.0,
        "ego_speed": 10.0,
        "other_speed": 10.0,
        "duration": 120,
    },
    # inflow_rate: bots per second. w env chyba? mozna startowac dodawac w inflow ich wylacznie na start
    "full": {"vehicles_count": 10, "ramp_vehicles": 1, "inflow_rate": 0.5},
    "full_dense": {"vehicles_count": 20, "ramp_vehicles": 2, "inflow_rate": 1.0},
    "full_v2": {**V2},
    "full_v3": {**V2, "sync_to_ego": True},
    "full_v3_heavy": {**V2, "sync_to_ego": True, **TRAFFIC["heavy"]},
    "full_v3_mix": {**V2, "sync_to_ego": True, "traffic_mix": {"moderate": 0.5, "heavy": 0.5}},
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


class TrafficMix(gym.Wrapper):
    def __init__(self, env, mix):
        super().__init__(env)
        self.levels, p = list(mix), np.array(list(mix.values()), dtype=float)
        self.p = p / p.sum()
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        level = self.levels[int(rng.choice(len(self.levels), p=self.p))]
        self.env.unwrapped.config.update(TRAFFIC[level])
        obs, info = self.env.reset(seed=seed, options=options)
        info["traffic"] = level
        return obs, info


def make_scenario(name, ruleset="basic", split=None, config=None, order_seed=0, obs=None, **kwargs):
    cfg = {**SCENARIOS[name], **(config or {})}
    mix = cfg.pop("traffic_mix", None)
    goal = False
    if obs is not None:
        variant = OBS_VARIANTS[obs]
        cfg["observation"] = dict(variant["obs"])
        goal = variant["goal"]
    env = make_env(ruleset, env_id="custom-v0", config=cfg, **kwargs)
    if obs is not None:
        env = ObsVariant(env, goal)
    if mix:
        env = TrafficMix(env, mix)
    return env if split is None else SeedSplit(env, split, order_seed)