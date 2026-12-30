import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

from acg import ACG
from ellipsoids import Grounder, ObjectNamer, Robot, clearance, follows, obstacle_ellipsoids, target_ellipsoids, target_labels

from perceive import cached

root = Path(__file__).resolve().parents[2]

class CoRGI(RunHooks):
    def __init__(self, model, namer, grounder, bddl, horizon=10, perception=None, **params):
        self.model, self.namer, self.grounder, self.bddl, self.horizon, self.perception, self.scene, self.params = model, namer, grounder, bddl, horizon, perception, None, params

    def track(self, observation):
        joints, gripper, eef = observation["robot0_joint_pos"], observation["robot0_gripper_qpos"], np.asarray(observation["robot0_eef_pos"])
        arm = [fit for name, fit in self.robot.ellipsoids(joints, gripper).items() if name != "carried"]
        fits = target_ellipsoids(observation, self.labels, self.grounder, robot=arm)
        if self.previous:
            before, start = self.previous
            moving = [name for name in fits if name in before and follows(before[name][0], fits[name][0], eef - start)]
            if moving:
                self.held = moving[0]
                self.robot.attach(joints, gripper, fits[self.held])
            elif self.held in fits and self.held in before and np.linalg.norm(eef - start) > 0.02:
                self.held, self.robot.carried = None, None
        self.previous = (fits, eef)

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            self.robot = Robot()
            self.robot.calibrate(observation)
            links = self.robot.ellipsoids(observation["robot0_joint_pos"], observation["robot0_gripper_qpos"])
            if self.perception:
                saved = cached(self.perception, f"{self.scene}-{episode}", observation)
                obstacles, self.labels = {saved["obstacle"]: saved["ellipsoid"]} if saved["ellipsoid"] else {}, saved["labels"]
            else:
                obstacles = obstacle_ellipsoids(observation, self.namer, self.grounder, self.bddl, robot=links.values())
                self.labels = target_labels(observation, self.namer, self.bddl)
            self.previous, self.held, self.carrying = None, None, 0
            self.acg = ACG(self.robot, horizon=self.horizon, **self.params)
            self.acg.obstacles = list(obstacles.values())
            self.model.correct = self.acg
            self.lowest, self.collided, self.model.chunk = np.inf, False, None
            print(f"episode {episode}: obstacles={list(obstacles)} targets={self.labels}", flush=True)
        if step % self.horizon == 0:
            self.track(observation)
        self.carrying += self.held is not None
        self.acg.joints, self.acg.gripper = observation["robot0_joint_pos"], observation["robot0_gripper_qpos"]
        if self.acg.obstacles:
            centers, rotations = self.robot.placed(observation["robot0_joint_pos"], observation["robot0_gripper_qpos"])
            self.lowest = min(self.lowest, clearance(centers[None], rotations[None], self.robot.axes, self.acg.obstacles).min().item())

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        print(f"  success={result.success} steps={result.steps} min_clearance={self.lowest:.3f} collided={self.collided} calls={self.acg.calls} corrections={self.acg.corrections} carried_steps={self.carrying}", flush=True)

def main():
    parser = argparse.ArgumentParser(prog="python -m corgi")
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--suite", default="safelibero_long")
    parser.add_argument("--max-steps", type=int, help="Episode limit instead of the env's own; the SafeLIBERO paper uses 300, Long 550.")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0])
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--execution-horizon", type=int, help="Actions run per model call; defaults to the model's official setting.")
    parser.add_argument("--margin", type=float, default=0.015)
    parser.add_argument("--bddl", type=Path, default=root / "envs/safelibero/.vlsa-aegis")
    parser.add_argument("--out", type=Path, default=root / "runs/corgi")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--tli", type=Path)
    parser.add_argument("--vlm-device")
    parser.add_argument("--perception", type=Path, help="folder written by methods/aegis/perceive.py: use its obstacle and object names instead of running the VLM")
    args = parser.parse_args()
    sys.path.insert(0, str(root))
    from harness import eval as evaluate
    from harness import repro

    folder, target = repro.SERVICES.get(args.model, ("", ""))[:2]
    if not target.startswith("libero."):
        parser.error(f"{args.model} is not a LIBERO model")
    sys.path[:0] = [str(root / folder), str(root / "models/common")]
    module, name = target.split(":")
    model_class = getattr(importlib.import_module(module), name)
    if not model_class.steerable:
        parser.error(f"{args.model} has no denoising hook")
    if args.tli and not hasattr(model_class, "context"):
        parser.error(f"{args.model} has no TLI support")
    model = model_class.from_config(**json.loads((repro.model_args(argparse.Namespace(model=args.model, env="safelibero", suite=args.suite)) or [None, "{}"])[1]))
    args.execution_horizon = args.execution_horizon or model.execution_horizon
    if args.tli:
        from tli import TLI

        model.initialize = TLI(model, args.tli, executed=args.execution_horizon)
    hooks = [CoRGI(model, None if args.perception else ObjectNamer(device=args.vlm_device), Grounder(), args.bddl, horizon=args.execution_horizon, perception=args.perception, margin=args.margin)]
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        for level in args.levels:
            name, hooks[0].scene = f"safelibero-{task}-{level}", f"{args.suite}-{task}-{level}"
            kwargs = {"task_suite": args.suite, **({"max_episode_steps": args.max_steps} if args.max_steps else {}), "task_id": task, "safety_level": level}
            server = repro.serve("safelibero", ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], args.out / f"{name}.log")
            try:
                result = evaluate.run(f"{args.host}/{name}", model, episodes=args.episodes, out=args.out / f"task-{task}-{level}", execution_horizon=args.execution_horizon, video=args.video, hooks=hooks)
                print(f"task {task}-{level}: success_rate={result.success_rate}", flush=True)
            finally:
                repro.stop(server)

if __name__ == "__main__":
    main()
