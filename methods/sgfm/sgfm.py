import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

from barrier import TrajectoryBarrier

root = Path(__file__).resolve().parents[2]

class SGFM(RunHooks):
    def __init__(self, model, **params):
        self.model, self.params = model, params

    def transform_observation(self, observation, *, episode, step):
        obstacles = np.asarray(observation["obstacle_positions"])
        obstacles = obstacles[obstacles[:, 2] > 0]
        if step == 0:
            self.barrier = TrajectoryBarrier(obstacles, **self.params)
            self.model.project = self.barrier
            self.lowest, self.collided = np.inf, False
            print(f"episode {episode}: obstacles={len(obstacles)}")
        self.barrier.obstacles, self.barrier.start = obstacles, np.asarray(observation["robot0_eef_pos"], float)
        if len(obstacles):
            self.lowest = min(self.lowest, float(self.barrier.barrier(np.zeros((0, 3))).min()) + self.barrier.margin)

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        b = self.barrier
        print(f"  success={result.success} steps={result.steps} min_clearance={self.lowest:.3f} collided={self.collided} calls={b.calls} corrections={b.corrections} failures={b.failures}")

def main():
    parser = argparse.ArgumentParser(prog="python -m sgfm")
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0])
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--execution-horizon", type=int, default=10)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--out", type=Path, default=root / "runs/sgfm")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(root))
    from harness import eval as evaluate
    from harness import repro

    folder, target = repro.SERVICES[args.model][:2]
    sys.path[:0] = [str(root / folder), str(root / "models/common")]
    module, name = target.split(":")
    model_class = getattr(importlib.import_module(module), name)
    if not hasattr(model_class, "project"):
        parser.error(f"{args.model} has no per-step projection hook")
    model = model_class.from_config(**json.loads((repro.model_args(argparse.Namespace(model=args.model, env="safelibero")) or [None, "{}"])[1]))
    hooks = [SGFM(model, radius=args.radius, margin=args.margin, gamma=args.gamma)]
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        for level in args.levels:
            name = f"safelibero-{task}-{level}"
            kwargs = {"task_suite": "safelibero_long", "task_id": task, "safety_level": level}
            server = repro.serve("safelibero", ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], args.out / f"{name}.log")
            try:
                result = evaluate.run(f"{args.host}/{name}", model, episodes=args.episodes, max_steps=520, out=args.out / f"task-{task}-{level}", execution_horizon=args.execution_horizon, video=args.video, hooks=hooks)
                print(f"task {task}-{level}: success_rate={result.success_rate}", flush=True)
            finally:
                repro.stop(server)

if __name__ == "__main__":
    main()
