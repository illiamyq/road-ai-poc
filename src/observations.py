import gymnasium as gym
import numpy as np

RANGE = {"x": [-200.0, 200.0], "y": [-20.0, 20.0], "vx": [-80.0, 80.0], "vy": [-80.0, 80.0]}


def kin(**kwargs):
    return {"type": "Kinematics", "features_range": {k: list(v) for k, v in RANGE.items()}, **kwargs}


OBS_VARIANTS = {
    "LIB": {"obs": {"type": "Kinematics"}, "goal": False},
    "O0": {"obs": kin(), "goal": False},
    "O1": {"obs": kin(see_behind=True), "goal": False},
    "O2": {"obs": kin(see_behind=True), "goal": True},
}

GOAL_DIM = 3


def goal_features(base):
    info = base.layout_info
    ex = info.exit
    if ex is None:
        return np.zeros(GOAL_DIM, dtype=np.float32)
    start = next(s[2] for s in info.corridor if s[0] == ex["from"])
    end = ex["end_x"]
    x = float(base.vehicle.position[0])
    return np.array([(start - x) / info.x, (end - x) / info.x, float(start <= x <= end)], dtype=np.float32)


class ObsVariant(gym.ObservationWrapper):
    def __init__(self, env, goal=False):
        super().__init__(env)
        self.goal = goal
        n = int(np.prod(env.observation_space.shape)) + (GOAL_DIM if goal else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)

    def observation(self, obs):
        flat = np.asarray(obs, dtype=np.float32).ravel()
        if self.goal:
            flat = np.concatenate([flat, goal_features(self.env.unwrapped)])
        return flat