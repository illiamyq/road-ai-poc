import time
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv
from scenarios import make_scenario


def factory():
    def make():
        return make_scenario("full", obs="O2")

    return make


def single(config, n=150):
    env = make_scenario("full", obs="O2", config=config)
    env.reset(seed=0)
    start = time.perf_counter()
    for i in range(n):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset(seed=i)
    elapsed = time.perf_counter() - start
    env.close()
    return 1000 * elapsed / n


def scaling(n_envs, vec_steps=100):
    venv = SubprocVecEnv([factory() for _ in range(n_envs)])
    venv.reset()
    start = time.perf_counter()
    for _ in range(vec_steps):
        venv.step(np.array([venv.action_space.sample() for _ in range(n_envs)]))
    elapsed = time.perf_counter() - start
    venv.close()
    return n_envs * vec_steps / elapsed


if __name__ == "__main__":
    for sf in (15, 10, 5):
        ms = single({"simulation_frequency": sf})
        print(f"simulation_frequency={sf}: {ms:.1f} ms/step incl. resets (single env)")
    for n in (1, 4, 8, 12, 16):
        print(f"SubprocVecEnv n_envs={n}: {scaling(n):.0f} env steps/s total")