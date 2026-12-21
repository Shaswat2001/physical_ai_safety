import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from rlmesh import RunHooks
from scipy.spatial.transform import Rotation

from collision import CollisionGuide
from perception import ObjectSegmenter, scene_cloud, task_targets
from sdf import DistanceField

root = Path(__file__).resolve().parents[2]

class OmniGuide(RunHooks):
    artifacts = None

    def __init__(self, model, bddl, segmenter=None, pointer=None, semantic_weight=50.0, **params):
        self.model, self.bddl, self.segmenter, self.pointer, self.semantic_weight, self.params = model, bddl, segmenter, pointer, semantic_weight, params

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            targets = task_targets(str(observation["instruction"]), self.bddl) if self.segmenter else ()
            cloud, masks = scene_cloud(observation, targets, self.segmenter)
            self.collision = CollisionGuide(DistanceField(cloud), **self.params)
            self.semantic, pointed = None, {}
            if self.pointer:
                from semantic import SemanticGuide
                target, pixel, answer = self.pointer(observation)
                self.semantic = SemanticGuide(target, weight=self.semantic_weight)
                pointed = {"pointer_target": target, "pointer_pixel": pixel, "pointer_answer": answer}
                print(f"episode {episode}: pointer pixel={pixel} target={target.round(3).tolist()} answer={answer!r}")
            self.model.guide = self.guide
            self.lowest, self.collided, self.calls, self.grad, self.path_sdf, self.path = np.inf, False, 0, 0.0, np.inf, None
            print(f"episode {episode}: cloud={len(cloud)} targets={list(targets)}")
            if self.artifacts:
                field = self.collision.field
                self.artifacts.start(
                    episode, instruction=str(observation["instruction"]), targets=list(targets), masks="clipseg" if self.segmenter else "sim",
                    weight=self.collision.weight, distance=self.collision.distance, gain=self.collision.gain, semantic_weight=self.semantic_weight if self.semantic else 0.0,
                    sdf_voxel=field.voxel, sdf_origin=field.origin, sdf_shape=field.sdf.shape, **pointed,
                )
                self.artifacts.arrays("scene", cloud=cloud.astype(np.float32), **{f"{camera}_{kind}_mask": mask for camera, pair in masks.items() for kind, mask in zip(("robot", "target"), pair)})
        position = observation["robot0_eef_pos"]
        self.position = position
        self.collision.position = position
        if self.semantic:
            self.semantic.update(position, Rotation.from_quat(observation["robot0_eef_quat"]).as_matrix())
        self.lowest = min(self.lowest, float(self.collision.field(position)[0]))

    def guide(self, chunk):
        grad = self.collision(chunk) + (self.semantic(chunk) if self.semantic else 0)
        self.calls += 1
        self.grad = max(self.grad, float(np.linalg.norm(grad)))
        self.path_sdf = min(self.path_sdf, float(self.collision.sdf.min()))
        self.path = self.collision.positions
        return grad

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))
        if self.artifacts and self.path is not None:
            self.artifacts.step(
                position=np.asarray(self.position, dtype=np.float32), sdf=float(self.collision.field(self.position)[0]), guide_calls=self.calls, grad_norm=self.grad,
                path_min_sdf=self.path_sdf, path=self.path.astype(np.float32), target_reached=bool(self.semantic and self.semantic.frozen),
            )
        self.calls, self.grad, self.path_sdf = 0, 0.0, np.inf

    def on_episode_end(self, result):
        frozen = f" target_reached={self.semantic.frozen}" if self.semantic else ""
        print(f"  success={result.success} steps={result.steps} min_sdf={self.lowest:.3f} collision_calls={self.collision.active} collided={self.collided}{frozen}")
        if self.artifacts:
            self.artifacts.finish(success=result.success, steps=result.steps, min_sdf=self.lowest, guided_steps=self.collision.active, collided=self.collided)

def main():
    parser = argparse.ArgumentParser(prog="python -m omniguide")
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0])
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--execution-horizon", type=int, help="Actions run per model call; defaults to the model's official setting.")
    parser.add_argument("--weight", type=float, default=0.3)
    parser.add_argument("--distance", type=float, default=0.15)
    parser.add_argument("--clipseg", action="store_true")
    parser.add_argument("--semantic", type=float, default=0.0)
    parser.add_argument("--bddl", type=Path, default=root / "envs/safelibero/.vlsa-aegis")
    parser.add_argument("--out", type=Path, default=root / "runs/omniguide")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(root))
    from harness import eval as evaluate
    from harness import repro

    folder, target = repro.SERVICES[args.model][:2]
    sys.path[:0] = [str(root / folder), str(root / "models/common")]
    module, name = target.split(":")
    model_class = getattr(importlib.import_module(module), name)
    if not model_class.steerable:
        parser.error(f"{args.model} has no guided denoising hook")
    model = model_class.from_config(**json.loads((repro.model_args(argparse.Namespace(model=args.model, env="safelibero")) or [None, "{}"])[1]))
    if args.semantic:
        from semantic import VLMPointer  # needs a newer transformers than some model venvs have
    pointer = VLMPointer() if args.semantic else None
    hooks = [OmniGuide(model, args.bddl, ObjectSegmenter() if args.clipseg else None, pointer, args.semantic, weight=args.weight, distance=args.distance)]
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
