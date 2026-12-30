import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rlmesh import RunHooks
from scipy.spatial.transform import Rotation

from barrier import Barrier, ground_truth
from corrector import NoiseCorrector

root = Path(__file__).resolve().parents[2]

class NSC(RunHooks):
    def __init__(self, model, margin=0.01, horizon=None, sharpness=200.0, gain=0.05, **params):
        self.gain = gain
        self.model, self.margin, self.horizon, self.sharpness, self.params = model, margin, horizon, sharpness, params

    def transform_observation(self, observation, *, episode, step):
        obstacles = ground_truth(observation)
        if step == 0:
            self.corrector = NoiseCorrector(None, **self.params) if obstacles else None
            self.model.rectify = self.corrector
            self.lowest, self.collided = np.inf, False
            print(f"episode {episode}: obstacles={len(obstacles)}")
        if self.corrector:
            self.corrector.barrier = Barrier(obstacles, gain=(self.gain,) * 3, margin=self.margin, sharpness=self.sharpness, steps=self.horizon)
            self.corrector.barrier.update(observation["robot0_eef_pos"], Rotation.from_quat(observation["robot0_eef_quat"]).as_matrix())
            self.lowest = min(self.lowest, float(self.corrector.barrier(torch.zeros(1, 3))) + self.margin)

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        c = self.corrector
        stats = f" queries={c.queries} corrected={c.corrected} updates={c.updates} stops={c.stops}" if c else ""
        print(f"  success={result.success} steps={result.steps} min_clearance={self.lowest:.3f} collided={self.collided}{stats}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--suite", default="safelibero_long")
    parser.add_argument("--max-steps", type=int, help="Episode limit instead of the env's own; the SafeLIBERO paper uses 300, Long 550.")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0])
    parser.add_argument("--level", choices=["I", "II"], default="II")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--execution-horizon", type=int, help="Actions run per model call; defaults to the model's official setting.")
    parser.add_argument("--margin", type=float, help="defaults to the paper's Table 6 (0.03 for openpi on Spatial and gr00t-n1.7 on Goal, else 0.01)")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--gain", type=float, default=0.05, help="hand motion (m) per unit action, 0.05 in the paper; the controller here really moves 0.013, but with that the corrector often finds no safe chunk and holds still")
    parser.add_argument("--delta", type=float, default=0.01)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--sharpness", type=float, default=None)
    parser.add_argument("--out", type=Path, default=root / "runs/nsc")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(root))
    from harness import eval as evaluate
    from harness import repro

    folder, target = repro.SERVICES[args.model][:2]
    sys.path[:0] = [str(root / folder), str(root / "models/common")]
    module, name = target.split(":")
    model_class = getattr(importlib.import_module(module), name)
    if not hasattr(model_class, "denoiser"):
        parser.error(f"{args.model} has no differentiable flow")
    model = model_class.from_config(**json.loads((repro.model_args(argparse.Namespace(model=args.model, env="safelibero", suite=args.suite)) or [None, "{}"])[1]))
    args.execution_horizon = args.execution_horizon or model.execution_horizon
    sharpness = args.sharpness or (240.0 if args.model == "gr00t-n1.7" else 200.0)
    if args.margin is None:
        args.margin = 0.03 if (args.model, args.suite) in (("openpi", "safelibero_spatial"), ("gr00t-n1.7", "safelibero_goal")) else 0.01
    hooks = [NSC(model, args.margin, args.horizon, sharpness, gain=args.gain, delta=args.delta, budget=args.budget, executed=args.execution_horizon)]
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        name = f"safelibero-{task}-{args.level}"
        kwargs = {"task_suite": args.suite, **({"max_episode_steps": args.max_steps} if args.max_steps else {}), "task_id": task, "safety_level": args.level}
        server = repro.serve("safelibero", ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], args.out / f"{name}.log")
        try:
            result = evaluate.run(f"{args.host}/{name}", model, episodes=args.episodes, out=args.out / f"task-{task}-{args.level}", execution_horizon=args.execution_horizon, video=args.video, hooks=hooks)
            print(f"task {task}-{args.level}: success_rate={result.success_rate}")
        finally:
            repro.stop(server)

if __name__ == "__main__":
    main()
