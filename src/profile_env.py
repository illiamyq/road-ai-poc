import cProfile
import pstats
import time
from scenarios import make_scenario

CASES = {
    "full": {"ruleset": "basic", "obs": "O2", "config": None},
    "no_rules": {"ruleset": "none", "obs": "O2", "config": None},
    "native_obs": {"ruleset": "none", "obs": None, "config": None},
    "no_traffic": {"ruleset": "none", "obs": None, "config": {"vehicles_count": 0, "ramp_vehicles": 0}},
    "dense": {"ruleset": "basic", "obs": "O2", "config": {"vehicles_count": 20, "ramp_vehicles": 2}},
}


def bench(env, n=400):
    step_t = reset_t = 0.0
    steps = resets = 0
    t = time.perf_counter()
    env.reset(seed=0)
    reset_t += time.perf_counter() - t
    resets += 1
    while steps < n:
        t = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        step_t += time.perf_counter() - t
        steps += 1
        if terminated or truncated:
            t = time.perf_counter()
            env.reset(seed=resets)
            reset_t += time.perf_counter() - t
            resets += 1
    return steps, resets, step_t, reset_t


for name, case in CASES.items():
    env = make_scenario("full", ruleset=case["ruleset"], obs=case["obs"], config=case["config"])
    steps, resets, step_t, reset_t = bench(env)
    print(
        f"{name}: step={1000 * step_t / steps:.1f} ms reset={1000 * reset_t / resets:.0f} ms "
        f"episodes={resets} overall={steps / (step_t + reset_t):.0f} steps/s"
    )
    env.close()

env = make_scenario("full", obs="O2")
prof = cProfile.Profile()
prof.enable()
bench(env, 300)
prof.disable()
pstats.Stats(prof).strip_dirs().sort_stats("cumulative").print_stats(18)