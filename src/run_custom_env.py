import argparse
import os
import gymnasium as gym
import highway_env
import custom_env
from PIL import Image, ImageDraw
from scenarios import SCENARIOS, make_scenario

gym.register_envs(highway_env)

parser = argparse.ArgumentParser()
parser.add_argument("--ruleset", default="basic")
parser.add_argument("--policy", default="baseline", choices=["baseline", "random"])
parser.add_argument("--mode", default="gif", choices=["human", "gif", "none"])
parser.add_argument("--gif-mode", default="combined", choices=["combined", "separate"])
parser.add_argument("--gif-episodes", type=int, default=10)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--frame-skip", type=int, default=5)
parser.add_argument("--pause", type=int, default=2)
parser.add_argument("--seed", type=int, default=555)
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--out-dir", default="outputs")
parser.add_argument("--scenario", default="full", choices=list(SCENARIOS))
parser.add_argument("--vehicles", type=int, default=None, help="override the scenario's vehicles_count")
parser.add_argument("--ramp-vehicles", type=int, default=None, help="override the scenario's ramp_vehicles")
parser.add_argument("--model", default=None, help="trained model, e.g. runs/<run>/best/best_model.zip")
args = parser.parse_args()

RULESET = args.ruleset
POLICY = args.policy
MODE = args.mode
GIF_MODE = args.gif_mode
GIF_EPISODES = args.gif_episodes
FPS = args.fps
FRAME_SKIP = args.frame_skip
PAUSE = args.pause
SEED = args.seed
EPISODES = args.episodes
OUT_DIR = args.out_dir
render_mode = {"human": "human", "gif": "rgb_array", "none": None}[MODE]
traffic = {}
if args.vehicles is not None:
    traffic["vehicles_count"] = args.vehicles
if args.ramp_vehicles is not None:
    traffic["ramp_vehicles"] = args.ramp_vehicles
model_policy, obs_variant = None, None
if args.model:
    from evaluate import load_model

    model_policy, obs_variant, POLICY = load_model(args.model)
env = make_scenario(args.scenario, ruleset=RULESET, config=traffic, obs=obs_variant, render_mode=render_mode)
TAG = f"{args.scenario}_{POLICY}_seed{SEED}"
base = env.unwrapped
frames = []
label = ""
tick = 0
recording = False


def keep(frame):
    global tick
    if tick % FRAME_SKIP == 0:
        image = Image.fromarray(frame)
        ImageDraw.Draw(image).text((6, 4), label, fill=(255, 255, 255))
        frames.append(image)
    tick += 1


def capture():
    if recording and base.viewer is not None and base.enable_auto_render:
        keep(base.render())


def add_pause(text):
    last = frames[-1].copy()
    ImageDraw.Draw(last).text((6, 20), text, fill=(255, 255, 0))
    frames.extend(last.copy() for _ in range(PAUSE))


def save_gif(path):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0)
    print(f"saved {path}: {len(frames)} frames")


def outcome(info):
    if info["crashed"]:
        return "CRASHED"
    if info["success"]:
        return "SUCCESS"
    if info["missed"]:
        return "MISSED EXIT"
    return "TIMEOUT"


def act():
    if model_policy is not None:
        return model_policy(obs, env)
    if POLICY == "random":
        return env.action_space.sample()
    actions = base.action_type.actions_indexes
    layout = base.layout_info
    idx = base.vehicle.target_lane_index
    lanes = base.config["lanes_count"]
    if layout.merge and idx == layout.merge:
        return actions["LANE_LEFT"]
    if (
        layout.exit
        and idx[:2] == (layout.exit["from"], layout.exit["to"])
        and idx[2] < base.config["lanes_count"]
    ):
        return actions["LANE_RIGHT"]
    return actions["IDLE"]


if MODE == "gif":
    os.makedirs(OUT_DIR, exist_ok=True)
    base._automatic_rendering = capture

counts = {}
for episode in range(EPISODES):
    recording = MODE == "gif" and episode < GIF_EPISODES
    label = f"episode {episode}  seed {SEED + episode}"
    tick = 0
    obs, info = env.reset(seed=SEED + episode)
    base.enable_auto_render = False
    if recording:
        keep(base.render())
    violations = {"gap": 0, "speed": 0, "pass": 0}
    total, steps, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(act())
        if recording:
            keep(base.render())
        total += reward
        steps += 1
        for k, v in info.get("violations", {}).items():
            violations[k] += int(v)
        done = terminated or truncated
    result = outcome(info)
    counts[result] = counts.get(result, 0) + 1
    print(f"episode={episode} steps={steps} return={total:.2f} result={result} violations={violations}")
    if recording:
        add_pause(result)
        if GIF_MODE == "separate":
            save_gif(f"{OUT_DIR}/{TAG}_episode{episode}.gif")
            frames.clear()

if MODE == "gif" and GIF_MODE == "combined" and frames:
    save_gif(f"{OUT_DIR}/{TAG}_combined.gif")

print(f"summary episodes={EPISODES} {counts}")
env.close()