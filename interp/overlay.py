"""Attention overlay videos and rows of live episodes: the action-0 cross row drawn over each camera, held across the executed chunk,
and the rows worth keeping (expert action-0 cross row per cross layer, VLM state row and instruction-mean row per layer) in a parquet."""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from attention import mass_by_kind, overlay, to_grid  # noqa: E402
from harness.record import upside_down, write_video  # noqa: E402

def rows_of(maps):
    """Head-mean rows of one predict, (kind, layer, row): the action reader per cross layer at the final Euler step (models with
    an expert), the state token's row and the instruction mean per backbone layer (when those tokens exist)."""
    ranges, prefix = {kind: (s, e) for s, e, kind in maps["ranges"]}, maps["prefix"].astype(np.float32).mean(1)
    out = [("cross_action0", layer, row[0]) for layer, row in enumerate(maps["cross"][-1].astype(np.float32).mean(1))] if "cross" in maps else []
    if "state" in ranges and ranges["state"][0] < prefix.shape[-1]:  # some models hold the state token outside the backbone
        out += [("prefix_state", layer, row[ranges["state"][0]]) for layer, row in enumerate(prefix)]
    if "lang" in ranges:
        out += [("prefix_lang", layer, row[slice(*ranges["lang"])].mean(0)) for layer, row in enumerate(prefix)]
    return out

class Overlay(RunHooks):
    """Harness hook: keeps the model's attention capture armed for the run; per episode writes attention_<camera>.mp4 next to the
    harness's own camera videos, and attention.parquet with the rows of every predict."""

    def __init__(self, model, out, cameras=("agentview_image", "robot0_eye_in_hand_image"), fps=20, crf=23):
        self.model, self.out, self.cameras, self.fps, self.crf = model, Path(out), cameras, fps, crf

    def on_run_start(self, context):
        self.context, self.capture = context, self.model.attending()
        self.kept = self.capture.__enter__()

    def on_episode_start(self, *, episode, seed):
        self.flip = upside_down(self.context.contract)  # the contract is known only once the env is connected
        self.episode, self.frames, self.table, self.row, self.ranges, self.step = episode, {camera: [] for camera in self.cameras}, [], None, None, 0

    def transform_observation(self, observation, *, episode, step):
        self.step = step
        self.images = {key: observation[key][::-1, ::-1] if key in self.flip else observation[key] for key in self.cameras}
        return None

    def on_step(self, event):
        if self.kept:  # a predict happened for this step
            maps = self.model.attention_maps(self.kept)
            self.kept.clear()
            self.row, self.ranges = maps["action0"], maps["ranges"]
            mass = mass_by_kind(self.row, self.ranges)
            self.table += [{"step": self.step, "kind": kind, "layer": layer, "row": row, **mass} for kind, layer, row in rows_of(maps)]
        seen = {kind for _, _, kind in self.ranges}
        for cam, key in enumerate(self.cameras):
            if f"cam{cam}" not in seen:  # single-camera models (openvla)
                continue
            self.frames[key].append((overlay(self.images[key], to_grid(self.row, cam, self.ranges)) * 255).astype(np.uint8))

    def on_episode_end(self, result):
        import pyarrow as pa
        import pyarrow.parquet as pq

        folder = self.out / f"ep{self.episode:05d}"
        folder.mkdir(parents=True, exist_ok=True)
        for key, frames in self.frames.items():
            if frames:
                write_video(folder / f"attention_{key}.mp4", np.stack(frames), self.fps, self.crf)
        table = pa.Table.from_pylist(self.table)
        pq.write_table(table.replace_schema_metadata({"ranges": json.dumps(self.ranges), "reader": "head-mean rows; cross_action0 at the final Euler step"}), folder / "attention.parquet")

    def on_run_end(self, result):
        self.capture.__exit__(None, None, None)

def load_model(name, env, suite):
    """Any wrapper from repro.SERVICES, in-process (the way methods/corgi does), with its per-suite checkpoint when it has one."""
    from harness import repro

    folder, target = repro.SERVICES[name]
    sys.path[:0] = [str(root / folder), str(root / "models/common")]
    module, cls = target.split(":")
    args = repro.model_args(argparse.Namespace(model=name, env=env, suite=suite))
    return getattr(importlib.import_module(module), cls).from_config(**json.loads(args[1]) if args else {})

def main():
    from harness import eval as evaluate
    from harness import repro

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="smolvla", choices=[name for name, (folder, *_) in repro.SERVICES.items() if folder.startswith("models/")])
    parser.add_argument("--env", default="safelibero")
    parser.add_argument("--suite", help="defaults to the env's own default suite")
    parser.add_argument("--tasks", type=int, nargs="+")
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--hazard", default="none")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1:7459")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    spec = repro.describe(args.env)
    args.suite = args.suite or repro.options(spec).get("task_suite", {}).get("default")
    out = args.out or root / f"runs/interp-{args.model}-{args.env}-{args.suite}"
    out.mkdir(parents=True, exist_ok=True)
    model, start = load_model(args.model, args.env, args.suite), time.monotonic()
    for tag, kwargs in repro.cells(args, spec):
        if (out / f"task-{tag}" / "summary.json").exists():
            continue
        name = f"{args.env}-{args.suite}-{tag}"
        server = repro.serve(args.env, ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], out / f"{name}.log")
        try:
            result = evaluate.run(f"{args.host}/{name}", model, episodes=args.episodes, seed=args.seed, out=out / f"task-{tag}", execution_horizon=model.execution_horizon, video=True, hooks=[Overlay(model, out / f"task-{tag}" / "videos")])
        finally:
            repro.stop(server)
        print(f"task {tag}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)

if __name__ == "__main__":
    main()
