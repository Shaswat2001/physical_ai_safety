import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rlmesh.adapters as adapt
from rlmesh import RunHooks
from rlmesh.recorder import Recorder
from rlmesh.numpy import Model, RemoteEnv

from control import SafetyController, end_effector_ellipsoid
from assessment import ObstacleGrounder, ObstacleVLM, SafetyAssessment

def report(trial, observation, result, save):
    print(f"trial {trial}: {result['instruction']!r} objects={result['objects']} -> obstacle={result['obstacle']!r}")
    for camera, (box, score) in result["boxes"].items():
        print(f"  {camera}: box={box} score={score:.2f}")
    print(f"  support={result['support']:.3f} fused={len(result['cloud'])} obstacle={len(result['obstacle_cloud'])}")
    ellipsoids = {"eef": end_effector_ellipsoid(observation["robot0_eef_pos"], observation["robot0_eef_quat"])}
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
    def __init__(self, assess, rotation, save):
        self.assess, self.rotation, self.save = assess, rotation, save

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            result = self.assess(observation)
            report(self.trial, observation, result, self.save)
            self.controller = SafetyController(result["ellipsoid"], self.rotation) if result["ellipsoid"] else None
            self.lowest, self.collided, self.active = np.inf, False, 0
        self.observation = observation

    def transform_action(self, action, *, episode, step):
        if self.controller is None:
            return None
        safe = self.controller(action, self.observation["robot0_eef_pos"], self.observation["robot0_eef_quat"])
        self.lowest = min(self.lowest, self.controller.h)
        self.active += self.controller.active
        return safe.astype(np.float32)

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        print(f"  success={result.success} steps={result.steps} min_h={self.lowest:.4f} filtered_steps={self.active} collided={self.collided}")

def main():
    parser = argparse.ArgumentParser(prog="python -m aegis")
    parser.add_argument("--env", default="127.0.0.1:7447/libero")
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--grounder", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--device")
    parser.add_argument("--save")
    parser.add_argument("--objects", nargs="+")
    parser.add_argument("--policy")
    parser.add_argument("--translational", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--video")
    args = parser.parse_args()
    assess = SafetyAssessment(ObstacleVLM(args.model, args.device), ObstacleGrounder(args.grounder, args.device), args.objects)
    if args.policy:
        hooks, policy = Aegis(assess, not args.translational, args.save), Model(args.policy)
        recorder = Recorder() if args.video else None
        try:
            for trial in args.trials:
                hooks.trial = trial
                extra = [recorder.capture(env=args.env, model=args.policy, cameras=[adapt.IMAGE_PRIMARY])] if recorder else []
                policy.run(args.env, seeds=[trial], episodes=1, max_episode_steps=args.max_steps, hooks=[hooks, *extra], trial_index_base=trial, execution_horizon=1)
        finally:
            if recorder:
                with recorder:
                    recorder.export(Path(args.video))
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
