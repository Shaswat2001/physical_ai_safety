import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from rlmesh.numpy import RemoteEnv

from control import end_effector_ellipsoid
from assessment import ObstacleGrounder, ObstacleVLM, SafetyAssessment

def main():
    parser = argparse.ArgumentParser(prog="python -m aegis")
    parser.add_argument("--env", default="127.0.0.1:7447/libero")
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--grounder", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--device")
    parser.add_argument("--save")
    args = parser.parse_args()
    assess = SafetyAssessment(ObstacleVLM(args.model, args.device), ObstacleGrounder(args.grounder, args.device))
    env = RemoteEnv(args.env)
    try:
        for trial in args.trials:
            observation, _ = env.reset(seed=trial, options={"trial_index": trial})
            result = assess(observation)
            print(f"trial {trial}: {result['instruction']!r} objects={result['objects']} -> obstacle={result['obstacle']!r}")
            for camera, (box, score) in result["boxes"].items():
                print(f"  {camera}: box={box} score={score:.2f}")
            print(f"  support={result['support']:.3f} fused={len(result['cloud'])} obstacle={len(result['obstacle_cloud'])}")
            ellipsoids = {"eef": end_effector_ellipsoid(observation["robot0_eef_pos"], observation["robot0_eef_quat"])}
            if result["ellipsoid"]:
                ellipsoids["obstacle"] = result["ellipsoid"]
            for name, (center, rotation, axes) in ellipsoids.items():
                print(f"  {name} ellipsoid: center={center.round(3).tolist()} axes={axes.round(3).tolist()}")
            if args.save:
                out = Path(args.save)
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
    finally:
        env.close()

if __name__ == "__main__":
    main()
