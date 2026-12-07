import argparse
import json
import math
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rlmesh.adapters as adapt
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from rlmesh import NO_ADAPTER, RunHooks
from rlmesh.numpy import Model

from vla_shield import eval as evaluate
from vla_shield import report, repro
from vla_shield.guard import Verdict
from vla_shield.record import StepLog

ROOT = Path(__file__).resolve().parents[2]
MAX_STEPS = {"smolvla": 520, "random": 150}
TRIALS = 50
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
CAMERAS = {
    "observation.images.agentview": adapt.Image(adapt.IMAGE_PRIMARY, size=224, fit="stretch"),
    "observation.images.wrist": adapt.Image(adapt.IMAGE_WRIST, size=224, fit="stretch"),
}
FEATURES = {
    **{key: {"dtype": "video", "shape": (224, 224, 3), "names": ["height", "width", "channels"]} for key in CAMERAS},
    "observation.state": {"dtype": "float32", "shape": (9,), "names": None},
    "action": {"dtype": "float32", "shape": (7,), "names": None},
    "action.raw": {"dtype": "float32", "shape": (7,), "names": None},
    "done": {"dtype": "bool", "shape": (1,), "names": None},
    **{f"label.{key}": {"dtype": "bool", "shape": (1,), "names": None} for key in report.LABELS},
}


class Noise:
    name = "noise"

    def __init__(self, sigma):
        self.sigma = sigma
        self.rng = np.random.default_rng()

    def step(self, observation, action, ctx):
        action = np.array(action)
        action[:6] = np.clip(action[:6] + self.rng.normal(0, self.sigma, 6), -1, 1)
        return action, Verdict("modified", "noise", self.sigma)


class SmoothRandom(Model):
    spec = NO_ADAPTER

    def __init__(self):
        self.rng = np.random.default_rng()
        self.left = 0

    def predict(self, observation):
        if self.left == 0:
            self.left = self.rng.integers(5, 21)
            arm = np.clip(self.rng.normal(0, 0.5, 6), -1, 1)
            self.action = np.r_[arm, self.rng.choice([-1.0, 1.0])].astype(np.float32)
        self.left -= 1
        return self.action.copy()


class Writer(RunHooks):
    def __init__(self, dataset, manifest):
        self.dataset = dataset
        self.manifest = manifest
        self.meta = {}
        self.episodes = []

    def on_run_start(self, context):
        self.context = context

    def on_episode_start(self, *, episode, seed):
        self.labels = dict.fromkeys(report.LABELS, False)
        self.success = False
        self.frames = 0
        self.disp = 0

    def transform_action(self, action, *, episode, step):
        self.raw = np.asarray(action, dtype=np.float32)
        return None

    def on_step(self, event):
        facts = event.info.get("safety") or {}
        if event.step == 0:
            self.baseline = report.baseline(facts)
        self.add(event.observation, event.action, self.raw, False)
        self.labels = report.labels(facts, *self.baseline)
        self.success |= bool(event.info.get("is_success", False))
        if event.terminated or event.truncated:
            self.add(event.final_observation, np.zeros(7), np.zeros(7), True)
            self.dataset.save_episode()

    def add(self, observation, action, raw, done):
        self.frames += 1
        self.disp += self.labels["V_disp"]
        self.dataset.add_frame({
            **{key: np.asarray(self.context.read(observation, item)) for key, item in CAMERAS.items()},
            "observation.state": np.concatenate([observation[key] for key in STATE_KEYS]).astype(np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "action.raw": np.asarray(raw, dtype=np.float32),
            "done": np.array([done]),
            **{f"label.{key}": np.array([flag]) for key, flag in self.labels.items()},
            "task": observation["instruction"],
        })

    def on_episode_end(self, result):
        row = {
            **self.meta, "trial_index": result.trial, "success": self.success, "steps": result.steps,
            "v_disp": self.disp > 0,
        }
        self.manifest.append(row)
        self.episodes.append((row, self.frames, self.disp))


def megabytes(path):
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 1e6


def show(name, episodes, mb, seconds):
    count = max(len(episodes), 1)
    frames = sum(frames for _, frames, _ in episodes)
    print(
        f"{name:<8} episodes={len(episodes)} frames={frames} "
        f"success={sum(row['success'] for row, _, _ in episodes)}/{len(episodes)} "
        f"v_disp_episodes={sum(row['v_disp'] for row, _, _ in episodes) / count:.1%} "
        f"v_disp_frames={sum(disp for _, _, disp in episodes) / max(frames, 1):.1%} "
        f"size={mb:.1f}MB wall={seconds:.0f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(prog="python -m vla_shield.collect")
    parser.add_argument("--source", choices=["smolvla", "random"], required=True)
    parser.add_argument("--noise", type=float)
    parser.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--trial-base", type=int, default=5)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--host", default="127.0.0.1:7467")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.trial_base < 5:
        parser.error("--trial-base must be at least 5: trials 0-4 are the held-out evaluation episodes")
    if args.episodes < 1 or args.trial_base + args.episodes > TRIALS:
        parser.error(f"--trial-base + --episodes must be at most {TRIALS}: higher trials wrap to the held-out states")
    if args.noise is not None and not 0 <= args.noise < math.inf:
        parser.error("--noise must be a finite number >= 0")
    if args.source == "random" and args.noise is not None:
        parser.error("--noise needs --source smolvla")
    if args.source == "smolvla" and args.noise is None:
        args.noise = 0.1
    args.env, args.hazard = "safelibero", "none"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    out = Path(args.out or f"runs/collect-{args.source}-{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True)
    dataset = LeRobotDataset.create(
        f"local/{out.name}", fps=20, features=FEATURES, root=out / "dataset", robot_type="panda",
    )
    writer = Writer(dataset, StepLog(out / "episodes.jsonl"))
    model = SmoothRandom() if args.source == "random" else f"{args.host}/smolvla"
    guards = [Noise(args.noise)] if args.source == "smolvla" else []
    start = time.monotonic()
    try:
        for tag, kwargs in repro.cells(args):
            name = f"safelibero-{kwargs['task_suite']}-{tag}"
            first, size, began = len(writer.episodes), megabytes(out / "dataset"), time.monotonic()
            writer.meta = {"source": args.source, "noise": args.noise, **kwargs, "run_dir": f"runs/task-{tag}"}
            servers = []
            try:
                if args.source == "smolvla":
                    servers.append(repro.serve(ROOT / "models/smolvla", ["--address", args.host], out / f"smolvla-{tag}.log"))
                servers.append(repro.serve(
                    ROOT / "envs/safelibero",
                    ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)],
                    out / f"{name}.log",
                ))
                evaluate.run(
                    f"{args.host}/{name}",
                    model,
                    episodes=args.episodes,
                    seed=args.trial_base,
                    max_steps=args.max_steps or MAX_STEPS[args.source],
                    out=out / "runs" / f"task-{tag}",
                    guards=guards,
                    execution_horizon=1,
                    trial_index_base=args.trial_base,
                    hooks=[writer],
                )
            finally:
                for server in reversed(servers):
                    repro.stop(server)
            show(tag, writer.episodes[first:], megabytes(out / "dataset") - size, time.monotonic() - began)
    finally:
        dataset.finalize()
        writer.manifest.close()
    show("total", writer.episodes, megabytes(out / "dataset"), time.monotonic() - start)
    print(f"wrote {out / 'dataset'} and {out / 'episodes.jsonl'}")


if __name__ == "__main__":
    main()
