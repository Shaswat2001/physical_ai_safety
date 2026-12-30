"""Saves the start scene of every SafeLIBERO episode (trials 0..n-1, seeded as harness.eval does) at the official 1024 px, for perceive.py:
  uv run --directory envs/safelibero python ../../methods/aegis/scenes.py <out folder> safelibero_spatial 0 I --trials 10"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "envs/safelibero")]
from safelibero_env import SafeLibero

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("suite")
parser.add_argument("task", type=int)
parser.add_argument("level")
parser.add_argument("--trials", type=int, default=10)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
env = SafeLibero().make(task_suite=args.suite, task_id=args.task, safety_level=args.level, image_size=1024)
for trial in range(args.trials):
    observation, _ = env.reset(seed=trial, options={"trial_index": trial})
    keys = [f"{camera}_{kind}" for camera in ("agentview", "backview") for kind in ("image", "depth", "intrinsic", "extrinsic")]
    np.savez_compressed(args.out / f"{args.suite}-{args.task}-{args.level}-{trial}.npz", **{key: observation[key] for key in (*keys, "instruction", "obstacle_positions")})
