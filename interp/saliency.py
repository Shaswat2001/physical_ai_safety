"""Gradient saliency on the frames of published episodes: which image regions move the planned path (VLA.saliency). Needs no simulator.
In the model's folder: uv run --with pyarrow --with matplotlib python ../../interp/saliency.py --model simvla --tasks 0 --trials 0

One folder per episode, <suite>/attribution/saliency/<model>/task-<task>-<level>/ep<trial>/:
  maps.npz             step, and x, y, z, gripper, xyz as (calls, cameras, cells, cells)
  <map>/<camera>.mp4   each map over each camera
  strength.png         how strong each map is over the episode
  info.json            settings and the gradient check; written last, so an episode without it is redone"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(Path(__file__).resolve().parent)]

from attention import overlay  # noqa: E402
from overlay import load_model  # noqa: E402
from render import frames  # noqa: E402
from harness.record import write_video  # noqa: E402

CAMERAS = {"agentview_image": "", "robot0_eye_in_hand_image": "_robot0_eye_in_hand"}

def replay(folder, trial, spec):
    """(logged step, camera frames, observation as the model gets it) for every step of a published episode. The frames come from the
    compressed videos, so they differ slightly from what the policy saw in the run."""
    import pyarrow.parquet as pq
    import rlmesh.adapters as adapt
    import rlmesh.spaces as spaces

    sys.path.insert(0, str(root / "envs/libero"))
    from libero_env import STATE_KEYS, Libero

    rows = pq.read_table(folder / "steps.parquet").to_pylist()
    rows = [row for row in rows if row["episode"] == sorted({row["episode"] for row in rows})[trial]]
    video = {key: frames(folder / f"ep{trial:05d}{suffix}.mp4") for key, suffix in CAMERAS.items()}
    space = spaces.Dict({
        **{key: spaces.Box(0, 255, clip.shape[1:], "uint8") for key, clip in video.items()},
        **{key: spaces.Box("-inf", "inf", (dim,), "float32") for key, dim in STATE_KEYS.items()},
        "instruction": spaces.Text(max_length=256),
    })
    tags = adapt.EnvTags(observation={key: tag for key, tag in Libero.tags.observation.items() if key in space.spaces}, action=Libero.tags.action)
    adapter = adapt.resolve(tags, space, spaces.Box(-1.0, 1.0, (7,), "float32"), spec)
    for i, row in enumerate(rows):
        images = {key: clip[i] for key, clip in video.items()}
        raw = {
            **{key: np.ascontiguousarray(image[::-1, ::-1]) for key, image in images.items()},  # the env's images are upside down
            **{key: np.asarray(row[f"obs.{key}"], np.float32) for key in STATE_KEYS},
            "instruction": row["obs.instruction"],
        }
        yield row, images, adapter.transform_obs(raw)

def render(folder, maps, steps, video, every, fps=20, crf=23):
    """The videos, each map held until the next one and drawn on its own scale, and the chart of the strengths that scale leaves out."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, grids in maps.items():
        (folder / name).mkdir(parents=True, exist_ok=True)
        for cam, (key, images) in enumerate(list(video.items())[: grids.shape[1]]):
            drawn = [overlay(image, grids[i // every, cam], top=grids[i // every].max() + 1e-12) for i, image in enumerate(images)]
            write_video(folder / name / f"{key.removesuffix('_image')}.mp4", (np.stack(drawn) * 255).astype(np.uint8), fps, crf)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
    for name, grids in maps.items():
        axes[int(name == "gripper")].plot(steps, np.sqrt((grids**2).mean((1, 2, 3))), "--" if name == "xyz" else "-", label=name)
    for ax in axes:
        ax.set_ylim(bottom=0); ax.legend(loc="upper right"); ax.set_ylabel("gradient size")
    axes[1].set_xlabel("step"); fig.tight_layout(); fig.savefig(folder / "strength.png", dpi=120); plt.close(fig)

def episode(model, source, trial, folder, every, calls=None, tolerance=0.1, similar=0.9, **settings):
    """Saliency of one published episode, at every `every`-th step (a model call)."""
    steps, maps, seconds, video = [], [], [], {key: [] for key in CAMERAS}
    for row, images, observation in replay(source, trial, model.spec):
        if row["step"] % every == 0:
            if calls and len(steps) == calls:
                break
            if not steps:
                measured, predicted, size = model.gradient_check(observation, tolerance)
                if abs(measured - predicted) > tolerance * abs(predicted):
                    raise RuntimeError(f"wrong gradient: pushing the pixels moves the plan by {measured:.5f}, the gradient says {predicted:.5f}")
                layout = model.layout_check(observation, images.values())
                if layout < similar:
                    raise RuntimeError(f"wrong layout: what the encoder read correlates {layout:.2f} with the camera image")
            start = time.monotonic()
            maps.append(model.saliency(observation, **settings))
            seconds.append(time.monotonic() - start)
            steps.append(row["step"])
        for key, image in images.items():
            video[key].append(image)
    maps = {name: np.stack([m[name] for m in maps]) for name in maps[0]}
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "maps.npz", step=steps, **maps)
    render(folder, maps, steps, video, every)
    info = {"every": every, **settings, "check": {"measured": measured, "predicted": predicted, "size": size, "layout": layout}, "calls": len(steps), "seconds_per_call": round(float(np.median(seconds)), 2)}
    (folder / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    return info

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--suite", default="safelibero_long")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--levels", nargs="+", choices=("I", "II"), default=["I", "II"])
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--every", type=int, help="steps between maps, a multiple of the model's execution horizon (default)")
    parser.add_argument("--calls", type=int, help="only the first maps of each episode, to try things out")
    parser.add_argument("--samples", type=int, default=5, help="noisy copies averaged per map (SmoothGrad); SmolVLA maps of 5 copies correlated 0.93-0.95 with 20")
    parser.add_argument("--spread", type=float, default=0.1, help="their noise, as a share of the pixel range; 0 with --samples 1 is the plain gradient")
    parser.add_argument("--offload", action="store_true", help="keep the backward pass's data in CPU memory, for a model that runs out of GPU memory")
    parser.add_argument("--repo", default="ShaswatRobotics/safety_physical_ai")
    parser.add_argument("--out", type=Path, default=root / "runs/attribution")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download

    model = load_model(args.model, "safelibero", args.suite)
    model.full_precision()
    model.offload = args.offload
    every, failed = args.every or model.execution_horizon, []
    for task, level, trial in ((task, level, trial) for task in args.tasks for level in args.levels for trial in args.trials):
        cell = f"{args.suite}/raw/{args.model}/task-{task}-{level}"
        folder = args.out / args.suite / "attribution/saliency" / args.model / f"task-{task}-{level}" / f"ep{trial:05d}"
        if (folder / "info.json").exists():
            continue
        for name in ("steps.parquet", *(f"ep{trial:05d}{suffix}.mp4" for suffix in CAMERAS.values())):
            source = Path(hf_hub_download(args.repo, f"{cell}/{name}", repo_type="dataset")).parent
        try:
            print(folder, episode(model, source, trial, folder, every, args.calls, samples=args.samples, spread=args.spread), flush=True)
        except RuntimeError as error:  # a failed check, or out of memory: the other episodes can still be fine
            failed.append(folder)
            print(folder, "FAILED:", error, flush=True)
    sys.exit(len(failed) > 0)

if __name__ == "__main__":
    main()
