import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from rlmesh import RunHooks
from rlmesh.numpy import RemoteEnv

from harness import repro

from control import SafetyController, end_effector_axes, end_effector_ellipsoid
from assessment import ObstacleGrounder, ObstacleVLM, SafetyAssessment
from perceive import cached, official_objects

def report(trial, observation, result, save):
    print(f"trial {trial}: {result['instruction']!r} objects={result['objects']} -> obstacle={result['obstacle']!r}")
    for camera, (box, score) in result["boxes"].items():
        print(f"  {camera}: box={box} score={score:.2f}")
    print(f"  support={result['support']:.3f} fused={len(result['cloud'])} obstacle={len(result['obstacle_cloud'])}")
    ellipsoids = {"eef": end_effector_ellipsoid(observation["robot0_eef_pos"], observation["robot0_eef_quat"], end_effector_axes(result["instruction"]))}
    if result["ellipsoid"]:
        ellipsoids["obstacle"] = result["ellipsoid"]
    for name, (center, rotation, axes) in ellipsoids.items():
        print(f"  {name} ellipsoid: center={center.round(3).tolist()} axes={axes.round(3).tolist()}")
    if save:
        out = Path(save)
        for camera, image in result["images"].items():
            picture = Image.fromarray(image)
            box = result["boxes"][camera][0]
            if box:
                ImageDraw.Draw(picture).rectangle(box, outline="red", width=2)
            picture.save(out / f"trial-{trial}-{camera}.png")
        np.save(out / f"trial-{trial}-points.npy", result["cloud"])
        np.save(out / f"trial-{trial}-obstacle.npy", result["obstacle_cloud"])
        np.savez(
            out / f"trial-{trial}-ellipsoids.npz",
            **{f"{name}_{key}": value for name, ellipsoid in ellipsoids.items() for key, value in zip(("center", "rotation", "axes"), ellipsoid)},
        )

class Aegis(RunHooks):
    artifacts = None

    def __init__(self, assess, rotation, save):
        self.assess, self.rotation, self.save = assess, rotation, save

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            self.trial = episode
            result = self.assess(observation, episode)
            report(self.trial, observation, result, self.save)
            self.controller = SafetyController(result["ellipsoid"], self.rotation, end_effector_axes(result["instruction"])) if result["ellipsoid"] else None
            self.lowest, self.collided, self.active = np.inf, False, 0
            if self.artifacts:
                ellipsoids = {"eef": end_effector_ellipsoid(observation["robot0_eef_pos"], observation["robot0_eef_quat"], end_effector_axes(result["instruction"])), **({"obstacle": result["ellipsoid"]} if result["ellipsoid"] else {})}
                self.artifacts.start(
                    episode, instruction=result["instruction"], objects=result["objects"], obstacle=result["obstacle"], support=result["support"], rotation=self.rotation,
                    boxes={camera: {"box": box, "score": score} for camera, (box, score) in result["boxes"].items()},
                )
                self.artifacts.arrays(
                    "scene", cloud=np.asarray(result["cloud"], dtype=np.float32), obstacle_cloud=np.asarray(result["obstacle_cloud"], dtype=np.float32),
                    **{f"{camera}_image": image for camera, image in result["images"].items()},
                    **{f"{name}_{key}": value for name, ellipsoid in ellipsoids.items() for key, value in zip(("center", "rotation", "axes"), ellipsoid)},
                )
        self.observation = observation

    def transform_action(self, action, *, episode, step):
        if self.controller is None:
            return None
        safe = self.controller(action, self.observation["robot0_eef_pos"], self.observation["robot0_eef_quat"])
        self.lowest = min(self.lowest, self.controller.h)
        self.active += self.controller.active
        if self.artifacts:
            self.artifacts.step(h=float(self.controller.h), filtered=bool(self.controller.active), action=np.asarray(action, dtype=np.float32), safe=safe.astype(np.float32), direction=self.controller.direction.astype(np.float32))
        return safe.astype(np.float32)

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        print(f"  success={result.success} steps={result.steps} min_h={self.lowest:.4f} filtered_steps={self.active} collided={self.collided}")
        if self.artifacts:
            self.artifacts.finish(success=result.success, steps=result.steps, min_h=self.lowest, filtered_steps=self.active, collided=self.collided)

def main():
    parser = argparse.ArgumentParser(prog="python -m aegis")
    parser.add_argument("--env", default="127.0.0.1:7447/libero")
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--grounder", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--device")
    parser.add_argument("--save")
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--bddl", type=Path, default=Path(__file__).resolve().parents[2] / "envs/libero/.venv/lib")
    parser.add_argument("--translational", action="store_true")
    parser.add_argument("--perception", type=Path, help="<folder of perceive.py>/<suite>-<task>-<level>: use the saved assessments of this one scenario instead of running the VLM and detector")
    parser.add_argument("--repro", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.objects is None and "safelibero" in (args.repro or []):
        args.objects = official_objects(args.repro[args.repro.index("--suite") + 1] if "--suite" in args.repro else "safelibero_long")
    if args.perception:
        repro.main(args.repro, hooks=[Aegis(lambda observation, trial: cached(args.perception.parent, f"{args.perception.name}-{trial}", observation), not args.translational, args.save)])
        return
    assess = SafetyAssessment(ObstacleVLM(args.model, args.device), ObstacleGrounder(args.grounder, args.device), args.objects, args.bddl)
    if args.repro is not None:
        repro.main(args.repro, hooks=[Aegis(lambda observation, trial: assess(observation), not args.translational, args.save)])
        return
    env = RemoteEnv(args.env)
    try:
        for trial in args.trials:
            observation, _ = env.reset(seed=trial, options={"trial_index": trial})
            report(trial, observation, assess(observation), args.save)
    finally:
        env.close()

if __name__ == "__main__":
    main()
