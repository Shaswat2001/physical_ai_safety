import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

from harness import eval as evaluate
from harness import repro

from collision import CollisionGuide
from perception import ObjectSegmenter, scene_cloud, task_targets
from sdf import DistanceField

root = Path(__file__).resolve().parents[2]

class OmniGuide(RunHooks):
    def __init__(self, model, bddl, segmenter=None, **params):
        self.model, self.bddl, self.segmenter, self.params = model, bddl, segmenter, params

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            targets = task_targets(str(observation["instruction"]), self.bddl) if self.segmenter else ()
            cloud, _ = scene_cloud(observation, targets, self.segmenter)
            self.model.guide = CollisionGuide(DistanceField(cloud), **self.params)
            self.lowest, self.collided = np.inf, False
            print(f"episode {episode}: cloud={len(cloud)} targets={list(targets)}")
        self.model.guide.position = observation["robot0_eef_pos"]
        self.lowest = min(self.lowest, float(self.model.guide.field(observation["robot0_eef_pos"])[0]))

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        print(f"  success={result.success} steps={result.steps} min_sdf={self.lowest:.3f} guided_calls={self.model.guide.active} collided={self.collided}")


def main():
    parser = argparse.ArgumentParser(prog="python -m omniguide")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0])
    parser.add_argument("--level", choices=["I", "II"], default="II")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--execution-horizon", type=int, default=1)
    parser.add_argument("--weight", type=float, default=0.3)
    parser.add_argument("--distance", type=float, default=0.15)
    parser.add_argument("--clipseg", action="store_true")
    parser.add_argument("--bddl", type=Path, default=root / "envs/safelibero/.vlsa-aegis")
    parser.add_argument("--out", type=Path, default=root / "runs/omniguide")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(root / "models/smolvla"))
    from libero.main import SmolVLA

    model = SmolVLA()
    hooks = [OmniGuide(model, args.bddl, ObjectSegmenter() if args.clipseg else None, weight=args.weight, distance=args.distance)]
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        name = f"safelibero-{task}-{args.level}"
        kwargs = {"task_suite": "safelibero_long", "task_id": task, "safety_level": args.level}
        server = repro.serve("safelibero", ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], args.out / f"{name}.log")
        try:
            result = evaluate.run(f"{args.host}/{name}", model, episodes=args.episodes, max_steps=520, out=args.out / f"task-{task}-{args.level}", execution_horizon=args.execution_horizon, video=args.video, hooks=hooks)
            print(f"task {task}-{args.level}: success_rate={result.success_rate}")
        finally:
            repro.stop(server)


if __name__ == "__main__":
    main()
