"""
python report_tools/grid_gif.py --model runs/ppo_full_O2_shaped_soft_s0_run200k/best/best_model.zip \
    --split test --episodes 10 --cols 2
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import argparse
import os
import gymnasium as gym
import highway_env
import custom_env  # noqa: F401
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from evaluate import load_model, outcome
from scenarios import SCENARIOS, SEEDS, make_scenario

gym.register_envs(highway_env)

COLORS = {"success": (40, 200, 70), "crash": (230, 40, 40), "miss": (255, 150, 0), "timeout": (150, 150, 150)}
PL = {"success": "sukces", "crash": "kolizja", "miss": "pominięty zjazd", "timeout": "limit czasu"}
LEVEL = {"full_v3": "ruch umiarkowany", "full_v3_heavy": "ruch duży"}
try:
    FONT = ImageFont.truetype("arial.ttf", 12)
    FONT_B = ImageFont.truetype("arialbd.ttf", 13)
except OSError:
    FONT = FONT_B = ImageFont.load_default()
BAR = 18
BORDER = 4

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=None, help="SB3 .zip; or use --policy")
parser.add_argument("--policy", default="scripted", help="baseline from policies.POLICIES when --model is not given")
parser.add_argument("--scenario", nargs="+", default=["full"], choices=list(SCENARIOS),
                    help="several -> episodes split evenly across them (same seeds in each)")
parser.add_argument("--ruleset", default="soft")
parser.add_argument("--split", default="test", choices=list(SEEDS))
parser.add_argument("--start", type=int, default=0, help="index of the first seed within the split")
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--cols", type=int, default=2)
parser.add_argument("--frame-skip", type=int, default=5)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--hold", type=int, default=45, help="frames to hold the final grid")
parser.add_argument("--scale", type=float, default=1.0)
parser.add_argument("--out", default=None)
parser.add_argument("--title", default=None)
args = parser.parse_args()

if args.model:
    policy, obs_variant, label = load_model(args.model)
else:
    import policies
    policy, obs_variant, label = policies.POLICIES[args.policy](), None, args.policy
per = args.episodes // len(args.scenario)
seeds = list(SEEDS[args.split])[args.start:args.start + per]
env = base = None


def run(seed):
    frames, tick = [], 0
    state = {"step": 0}

    def keep(frame):
        nonlocal tick
        if tick % args.frame_skip == 0:
            frames.append((frame, state["step"], base.vehicle.speed))
        tick += 1

    base._automatic_rendering = lambda: keep(base.render()) if base.viewer is not None and base.enable_auto_render else None
    obs, info = env.reset(seed=seed)
    base.enable_auto_render = False
    keep(base.render())
    done, speeds = False, []
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs, env))
        state["step"] += 1
        speeds.append(base.vehicle.speed)
        keep(base.render())
        done = terminated or truncated
    out = outcome(info)
    print(f"seed={seed} steps={state['step']} outcome={out} mean_speed={np.mean(speeds):.1f}")
    return frames, out, state["step"], float(np.mean(speeds))


episodes = []
for sc in args.scenario:
    env = make_scenario(sc, ruleset=args.ruleset, obs=obs_variant, render_mode="rgb_array")
    base = env.unwrapped
    tag = LEVEL.get(sc, sc) + "," if len(args.scenario) > 1 else ""
    episodes += [(f"{tag} seed {seed}".strip(), *run(seed)) for seed in seeds]
    env.close()

h, w = episodes[0][1][0][0].shape[:2]
tw, th = int(w * args.scale), int(h * args.scale)
cell_w, cell_h = tw + 2 * BORDER, th + 2 * BORDER + BAR
rows = (len(episodes) + args.cols - 1) // args.cols
HEADER = 22
n_frames = max(len(e[1]) for e in episodes)
counts = {}
for e in episodes:
    counts[e[2]] = counts.get(e[2], 0) + 1
summary = "   ".join(f"{PL[k]}: {v}" for k, v in sorted(counts.items()))


def tile(seed, frames, out, steps, mean_speed, i):
    ended = i >= len(frames) - 1
    frame, step, speed = frames[min(i, len(frames) - 1)]
    img = Image.new("RGB", (cell_w, cell_h), COLORS[out] if ended else (30, 30, 30))
    img.paste(Image.fromarray(frame).resize((tw, th)), (BORDER, BORDER + BAR))
    d = ImageDraw.Draw(img)
    if ended:
        text = f"{seed}   {PL[out].upper()} (krok {steps})   śr. v {mean_speed:.1f} m/s"
        d.text((BORDER + 2, 2), text, fill=(0, 0, 0), font=FONT)
    else:
        d.text((BORDER + 2, 2), f"{seed}   krok {step}   v {speed:.1f} m/s", fill=(255, 255, 255), font=FONT)
    return img


gif = []
for i in range(n_frames + args.hold):
    canvas = Image.new("RGB", (cell_w * args.cols, HEADER + cell_h * rows), (15, 15, 15))
    ImageDraw.Draw(canvas).text((6, 4), f"{args.title or label}   |   {summary}", fill=(255, 255, 255), font=FONT_B)
    for k, e in enumerate(episodes):
        canvas.paste(tile(*e, i), ((k % args.cols) * cell_w, HEADER + (k // args.cols) * cell_h))
    gif.append(canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

out = args.out or f"outputs/{'+'.join(args.scenario)}_{label}_{args.split}{seeds[0]}-{seeds[-1]}_grid.gif"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
gif[0].save(out, save_all=True, append_images=gif[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
print(f"saved {out}: {len(gif)} frames, {os.path.getsize(out) / 1e6:.1f} MB  {summary}")
