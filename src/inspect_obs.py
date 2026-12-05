import numpy as np
from scenarios import make_scenario


def place(base, x, lane_id):
    seg = next(s for s in base.layout_info.corridor if s[2] <= x < s[3])
    index = (seg[0], seg[1], lane_id)
    lane = base.road.network.get_lane(index)
    ego = base.vehicle
    ego.lane_index = index
    ego.lane = lane
    ego.position = lane.position(x - seg[2], 0.0)
    ego.heading = lane.heading_at(x - seg[2])


def show(label, env, base):
    raw = base.observation_type.observe()
    seen = raw[1:, 0] > 0
    fr = base.observation_type.features_range
    print(
        f"{label} ego_x={base.vehicle.position[0]:.0f} ego_y={base.vehicle.position[1]:.1f} "
        f"obs_ego_xy={np.round(raw[0, 1:3], 3).tolist()} y_range={fr['y'][1]} "
        f"others_dy={np.round(raw[1:, 2][seen], 2).tolist()} "
        f"goal={np.round(env.observation(raw)[raw.size:], 3).tolist()}"
    )


for variant in ("LIB", "O0", "O2"):
    env = make_scenario("full", obs=variant)
    base = env.unwrapped
    env.reset(seed=0)
    show(f"{variant} reset", env, base)
    for lane in (0, 1, 2):
        place(base, 500.0, lane)
        show(f"{variant} lane{lane}", env, base)
    env.close()