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


def careful_policy():
    def gaps(base, lane_index):
        ego = base.vehicle
        front, rear = base.road.neighbour_vehicles(ego, lane_index)
        lane = base.road.network.get_lane(lane_index)
        s = lane.local_coordinates(ego.position)[0]
        fg = lane.local_coordinates(front.position)[0] - s if front is not None else 1e9
        rg = s - lane.local_coordinates(rear.position)[0] if rear is not None else 1e9
        return front, fg, rear, rg

    def safe(base, lane_index):
        ego = base.vehicle
        front, fg, rear, rg = gaps(base, lane_index)
        f_ok = fg > max(12.0, 0.6 * ego.speed + 3.0 * max(0.0, ego.speed - getattr(front, "speed", 0.0)))
        r_ok = rg > 10.0 + 2.5 * max(0.0, getattr(rear, "speed", 0.0) - ego.speed)
        return f_ok and r_ok, fg, rg

    def act(obs, env):
        base = env.unwrapped
        a = base.action_type.actions_indexes
        layout, ego = base.layout_info, base.vehicle
        idx, lanes = ego.target_lane_index, base.config["lanes_count"]
        want = None
        if layout.merge and idx == layout.merge:
            want = (idx[0], idx[1], idx[2] - 1), "LANE_LEFT"
        elif layout.exit and idx[:2] == (layout.exit["from"], layout.exit["to"]) and idx[2] == lanes - 1:
            want = (idx[0], idx[1], idx[2] + 1), "LANE_RIGHT"
        elif layout.exit and ego.position[0] > 450 and idx[2] < lanes - 1 and idx[:2] != (layout.exit["from"], layout.exit["to"]):
            want = (idx[0], idx[1], idx[2] + 1), "LANE_RIGHT"
        if want is not None and want[0][2] >= len(base.road.network.graph[want[0][0]][want[0][1]]):
            want = None
        front, own_fg, _, _ = gaps(base, idx)
        if type(front).__name__ == "Obstacle" and own_fg > 15.0:
            front, own_fg = None, 1e9
        ok, fg, rg = safe(base, want[0]) if want is not None else (False, 0.0, 0.0)
        if ok and own_fg > 6.0:
            return a[want[1]]
        closing = max(0.0, ego.speed - getattr(front, "speed", ego.speed))
        if own_fg < 0.8 * ego.speed + 2.0 * closing:
            return a["SLOWER"]
        if want is not None:
            if rg < fg and rg < 15.0 and own_fg > 2.0 * ego.speed:
                return a["FASTER"]
            return a["SLOWER"]
        fg = own_fg
        if fg < 1.2 * ego.speed:
            return a["SLOWER"]
        if fg > 2.5 * ego.speed and ego.speed < 24.0:
            return a["FASTER"]
        return a["IDLE"]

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
    "careful": careful_policy,
}