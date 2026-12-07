import numpy as np


def random_policy(seed=0):
    rng = np.random.default_rng(seed)

    def act(obs, env):
        return int(rng.integers(env.action_space.n))

    return act


def idle_policy():
    def act(obs, env):
        return env.unwrapped.action_type.actions_indexes["IDLE"]

    return act


def scripted_policy():
    def act(obs, env):
        base = env.unwrapped
        actions = base.action_type.actions_indexes
        layout = base.layout_info
        idx = base.vehicle.target_lane_index
        lanes = base.config["lanes_count"]
        if layout.merge and idx == layout.merge:
            return actions["LANE_LEFT"]
        if (
            layout.exit
            and idx[:2] == (layout.exit["from"], layout.exit["to"])
            and idx[2] < lanes
        ):
            return actions["LANE_RIGHT"]
        return actions["IDLE"]

    return act


def sb3_policy(model, deterministic=True):
    def act(obs, env):
        action, _ = model.predict(obs, deterministic=deterministic)
        return int(action)

    return act


POLICIES = {
    "random": random_policy,
    "idle": idle_policy,
    "scripted": scripted_policy,
}