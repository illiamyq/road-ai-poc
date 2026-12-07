import hashlib
import sys
import numpy as np
from scenarios import SCENARIOS, SEEDS, make_scenario

IDLE_STEPS = 20


def signature(env):
    rows = [
        [v.position[0], v.position[1], v.speed, v.heading, getattr(v, "target_speed", 0.0)]
        for v in env.unwrapped.road.vehicles
    ]
    return hashlib.sha1(np.round(np.array(rows), 6).tobytes()).hexdigest()[:12]


def run(env, seed):
    env.reset(seed=seed)
    first = signature(env)
    idle = env.unwrapped.action_type.actions_indexes["IDLE"]
    steps, done = 0, False
    while not done and steps < IDLE_STEPS:
        _, _, terminated, truncated, _ = env.step(idle)
        steps += 1
        done = terminated or truncated
    return first, signature(env), steps


ok = True
splits = list(SEEDS.values())
for i, a in enumerate(splits):
    for b in splits[i + 1:]:
        if set(a) & set(b):
            print("FAIL splits overlap")
            ok = False

for name in SCENARIOS:
    env_a = make_scenario(name)
    env_b = make_scenario(name)
    base = env_a.unwrapped
    for seed in (0, 20000, 30000):
        r1 = run(env_a, seed)
        n_veh = len(base.road.vehicles)
        r2 = run(env_a, seed)
        r3 = run(env_b, seed)
        r4 = run(env_a, seed + 1)
        same = r1 == r2 == r3
        differs = r1[0] != r4[0]
        ok &= same and differs
        print(
            f"{name} seed={seed} vehicles={n_veh} init={r1[0]} after{r1[2]}={r1[1]} "
            f"reproducible={same} seed_sensitive={differs}"
        )
    layout = base.layout_info
    print(f"{name} layout: x_end={layout.x} merge={layout.merge} exit={layout.exit}")
    env_a.close()
    env_b.close()

for split in ("train", "val", "test"):
    e1 = make_scenario("full", split=split)
    e2 = make_scenario("full", split=split)
    s1 = [e1.reset()[1]["seed"] for _ in range(3)]
    s2 = [e2.reset()[1]["seed"] for _ in range(3)]
    inside = all(s in SEEDS[split] for s in s1)
    ok &= inside and s1 == s2
    print(f"split={split} seeds={s1} in_range={inside} reproducible={s1 == s2}")
    e1.close()
    e2.close()

from policies import scripted_policy

for name in ("merge_light", "merge_dense", "exit_light", "exit_dense"):
    env = make_scenario(name, ruleset="none")
    obs, info = env.reset(seed=30000)
    policy = scripted_policy()
    done = False
    steps = 0
    while not done and steps < 200:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        done = terminated or truncated
        steps += 1
    passed = bool(info.get("success"))
    ok &= passed
    print(f"{name} scripted baseline: success={passed} steps={steps}")
    env.close()

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)