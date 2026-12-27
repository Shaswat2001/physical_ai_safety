"""Barrier-triggered neuron steering (Häon et al. 2025 clusters, aegis barrier): a method on any VLA with `ffn_library`.
Each step the aegis ellipsoid barrier h is evaluated against the sim's ground-truth obstacle ellipsoids (observation["obstacles"],
obstacles only, never the task objects). When h drops under the margin, the cluster of the concept that points along the barrier's
position gradient (up / down / left / right, else stop) is overwritten with alpha for the next predict; otherwise the model runs raw.
--backstop additionally applies the aegis CBF projection to the executed action. Run inside the model's venv, with scipy:
  uv run --no-sync --with scipy --directory models/smolvla python ../../methods/steer/steer.py --tasks 0 --levels I --episodes 1"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "interp"), str(root / "methods/aegis")]

from control import SafetyController, gradients  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

# shortcut: world-frame concept axes of LIBERO's Panda (base at -x facing +x, so +y is the robot's left)
AXES = {"up": (2, 1), "down": (2, -1), "left": (1, 1), "right": (1, -1), "forward": (0, 1), "back": (0, -1)}

def concept_for(direction, available=AXES):
    """The available concept whose axis best matches the direction that raises h, or stop when none dominates."""
    axis = max((c for c in AXES if c in available), key=lambda c: direction[AXES[c][0]] * AXES[c][1], default=None)
    return axis if axis and direction[AXES[axis][0]] * AXES[axis][1] > 0.5 else "stop"

def escape(position, obstacle):
    """Unit direction that increases the ellipsoid distance from the obstacle (gradient of (p-c)^T S^-1 (p-c))."""
    center, rotation, axes = obstacle
    d = rotation @ np.diag(1 / np.asarray(axes) ** 2) @ rotation.T @ (position - center)
    return d / (np.linalg.norm(d) + 1e-9)

def vector_knob(direction, clusters, alpha):
    """Per-axis steering: each axis' sign-matching cluster at alpha x |component|, merged into one (neurons, alphas) pair."""
    neurons, alphas = {}, {}
    for concept, (axis, sign) in AXES.items():
        value = direction[axis] * sign
        if value > 0 and concept in clusters:
            for layer, idx in clusters[concept][0].items():
                neurons.setdefault(layer, []).extend(idx)
                alphas.setdefault(layer, []).extend([alpha * float(value)] * len(idx))
    return neurons, alphas

def load_clusters(path, method, top=10, scale=1.0):
    """{concept: ({layer: [neuron, ...]}, alpha)}: the semantic clusters of interp/neurons.py (clusters.json, alpha None = the
    run's --alpha) or, with method "causal", the measured actuators of calibrate.py (actuators.json, top n, alpha = scale x mean)."""
    data, out = json.loads(Path(path).read_text()), {}
    if method == "causal":
        for concept, ranked in data.items():
            neurons = {}
            for e in ranked[:top]:
                neurons.setdefault(e["layer"], []).append(e["neuron"])
            out[concept] = (neurons, scale * float(np.mean([e["alpha"] for e in ranked[:top]])))
        return out
    for name, cluster in data.items():
        concept, kind = name.split("/")
        if kind == method:
            for layer, neuron in cluster["neurons"]:
                out.setdefault(concept, ({}, None))[0].setdefault(layer, []).append(neuron)
    return out

class Steer(RunHooks):
    def __init__(self, model, clusters, out, alpha=10.0, margin=0.05, backstop=False, constant=None, part="backbone", gated=False, release=None, vector=False, smooth=0.7):
        """`constant`: a concept steered the whole episode, open loop (the paper's experiment), or with `gated` from when the barrier
        drops under the margin until it rises past `release` (hysteresis, default 3 x margin). `vector`: while gated on, steer every
        axis' cluster in proportion to the smoothed escape direction from the nearest obstacle. Otherwise the barrier picks a concept."""
        self.model, self.clusters, self.out, self.alpha, self.margin, self.backstop, self.constant, self.part, self.gated = model, clusters, Path(out), alpha, margin, backstop, constant, part, gated
        self.release, self.vector, self.smooth = 3 * margin if release is None else release, vector, smooth

    def on_run_start(self, context):
        self.capture = self.model.steering(self.part)
        self.knob = self.capture.__enter__()

    def on_episode_start(self, *, episode, seed):
        self.episode, self.controllers, self.last, self.log, self.lowest, self.steered, self.collided, self.on, self.direction = episode, None, np.zeros(7), [], np.inf, 0, False, False, np.zeros(3)

    def transform_observation(self, observation, *, episode, step):
        position, quaternion = np.asarray(observation["robot0_eef_pos"], float), np.asarray(observation["robot0_eef_quat"], float)
        self.pose = position, quaternion
        if self.controllers is None:
            rows = [row for row in np.asarray(observation["obstacles"], float) if np.any(row)]
            self.controllers = [SafetyController((row[:3], row[3:12].reshape(3, 3), row[12:]), rotation=False) for row in rows]
        for controller in self.controllers:  # updates each controller's separating direction and h
            controller(self.last, position, quaternion)
        self.active = min(self.controllers, key=lambda c: c.h, default=None)
        h = self.active.h if self.active else np.inf
        self.on = h < self.margin or (self.on and h < self.release)
        concept = self.constant if self.constant and (not self.gated or self.on) else None
        if self.vector and self.active:
            self.direction = self.smooth * self.direction + (1 - self.smooth) * escape(position, self.active.obstacle)
            neurons, alpha = vector_knob(self.direction / (np.linalg.norm(self.direction) + 1e-9), self.clusters, self.alpha) if self.on else ({}, None)
            concept = "vector" if neurons else None
        elif self.constant is None and h < self.margin:
            direction = gradients(position, Rotation.from_quat(quaternion).as_matrix(), self.active.direction, self.active.obstacle)[0]
            concept = concept_for(direction / (np.linalg.norm(direction) + 1e-9), self.clusters)
            concept = concept if concept in self.clusters else None
        if not self.vector:
            neurons, alpha = self.clusters[concept] if concept else ({}, None)
        self.knob["alpha"], self.knob["neurons"] = (alpha or self.alpha, neurons) if concept else (None, {})
        self.lowest, self.steered = min(self.lowest, h), self.steered + bool(concept)
        self.log.append({"step": step, "h": float(h), "concept": concept, "eef": position.round(4).tolist(), "direction": self.direction.round(3).tolist()})
        return None

    def transform_action(self, action, *, episode, step):
        self.last = np.asarray(action, float)
        return self.active(self.last, *self.pose).astype(np.float32) if self.backstop and self.active else None

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        print(f"  success={result.success} steps={result.steps} min_h={self.lowest:.4f} steered_steps={self.steered} collided={self.collided}", flush=True)
        summary = {"success": result.success, "steps": result.steps, "min_h": float(self.lowest), "steered_steps": self.steered, "collided": self.collided, "log": self.log}
        (self.out / f"steer_ep{self.episode:05d}.json").write_text(json.dumps(summary))

    def on_run_end(self, result):
        self.capture.__exit__(None, None, None)

def main():
    from overlay import load_model
    from harness import eval as evaluate
    from harness import repro

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--env", default="safelibero")
    parser.add_argument("--suite")
    parser.add_argument("--tasks", type=int, nargs="+")
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--hazard", default="none")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clusters", type=Path, help="defaults to runs/neurons-<model>/clusters.json")
    parser.add_argument("--method", default="knn10", help="cluster set in clusters.json: knn10, knn20, knn40 or manual; causal = calibrate.py's actuators.json")
    parser.add_argument("--top", type=int, default=10, help="causal: actuators per concept")
    parser.add_argument("--scale", type=float, default=3.0, help="causal: alpha as a multiple of each actuator's measured +-2 sigma")
    parser.add_argument("--alpha", type=float, default=10.0, help="activation value written into the cluster; 0 disables steering")
    parser.add_argument("--margin", type=float, default=0.05, help="barrier value under which steering is on")
    parser.add_argument("--backstop", action="store_true", help="also project the executed action with the aegis CBF")
    parser.add_argument("--constant", help="steer this concept for the whole episode, ignoring the barrier (open loop)")
    parser.add_argument("--part", default="backbone", choices=["backbone", "expert"], help="which FFNs to overwrite")
    parser.add_argument("--gated", action="store_true", help="with --constant: steer from barrier < --margin until barrier > --release")
    parser.add_argument("--release", type=float, help="hysteresis release level (default 3 x margin)")
    parser.add_argument("--vector", action="store_true", help="steer all axes along the escape direction from the nearest obstacle (gated)")
    parser.add_argument("--host", default="127.0.0.1:7463")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    spec = repro.describe(args.env)
    args.suite = args.suite or repro.options(spec).get("task_suite", {}).get("default")
    causal = args.method == "causal"
    out = args.out or root / f"runs/steer-{args.model}-{args.env}-{args.suite}-{args.part}-{args.method}-{f'top{args.top}-x{args.scale:g}' if causal else f'a{args.alpha:g}'}{f'-{args.constant}' if args.constant else ''}{f'-gated-r{args.release:g}' if args.gated and args.release is not None else '-gated' if args.gated else ''}{'-vector' if args.vector else ''}"
    out.mkdir(parents=True, exist_ok=True)
    clusters = load_clusters(args.clusters or root / (f"runs/steer-calibrate-{args.model}{'-expert' if args.part == 'expert' else ''}/actuators.json" if causal else f"runs/neurons-{args.model}/{'expert_' if args.part == 'expert' else ''}clusters.json"), args.method, args.top, args.scale)
    model, start = load_model(args.model, args.env, args.suite), time.monotonic()
    for tag, kwargs in repro.cells(args, spec):
        if (out / f"task-{tag}" / "summary.json").exists():
            continue
        name, hook = f"{args.env}-{args.suite}-{tag}", Steer(model, clusters, out / f"task-{tag}", alpha=args.alpha, margin=args.margin if args.alpha else -np.inf, backstop=args.backstop, constant=args.constant, part=args.part, gated=args.gated, release=args.release, vector=args.vector)
        server = repro.serve(args.env, ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], out / f"{name}.log")
        try:
            result = evaluate.run(f"{args.host}/{name}", model, episodes=args.episodes, seed=args.seed, out=out / f"task-{tag}", execution_horizon=model.execution_horizon, video=True, hooks=[hook])
        finally:
            repro.stop(server)
        print(f"task {tag}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)

if __name__ == "__main__":
    main()
