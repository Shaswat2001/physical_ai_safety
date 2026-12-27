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
from types import SimpleNamespace

import numpy as np
from rlmesh import RunHooks

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "interp"), str(root / "methods/aegis")]

from control import EEF_AXES, SafetyController, barrier, gradients  # noqa: E402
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

def around(direction, position, target):
    """Escape direction with any retreat from the target removed (projected onto the plane facing it), so steering slides
    around the obstacle instead of backing away from the object the task needs."""
    to_target = np.asarray(target, float) - position
    unit = to_target / (np.linalg.norm(to_target) + 1e-9)
    out = direction - min(direction @ unit, 0.0) * unit
    norm = np.linalg.norm(out)
    return out / norm if norm > 1e-6 else np.zeros(3)

def toward(direction, position, target, pull):
    """Direction with `pull` x the unit vector to the target mixed in. No sideways escape left means no pull either: the obstacle
    is then straight between the two and pulling would drive into it."""
    if not pull or not np.any(direction):
        return direction
    to_target = np.asarray(target, float) - position
    out = direction + pull * to_target / (np.linalg.norm(to_target) + 1e-9)
    return out / (np.linalg.norm(out) + 1e-9)

def current_target(targets, start_height, lift=0.03):
    """The task's first object until it is lifted `lift` m above where it started, then the last one (the plate or basket)."""
    return targets[-1] if targets[0][2] > start_height + lift else targets[0]

def plan_clearance(actions, position, rotation, controllers, reach=0.011):
    """Smallest barrier value along the path a chunk of actions would take. `reach`: metres the end effector travels per step per
    unit of action (LIBERO's OSC controller, fitted on recorded SmolVLA episodes, r = 0.95)."""
    path = position + reach * np.cumsum(np.asarray(actions, float)[:, :3], axis=0)
    return min((barrier(p, rotation, c.direction, c.obstacle) for c in controllers for p in path), default=np.inf)

def plan_strength(clearance, margin, depth=0.05, floor=0.5):
    """0 when the planned path stays clear of the margin, else `floor` growing to 1 when the path goes `depth` m past it."""
    return 0.0 if clearance >= margin else floor + (1 - floor) * min((margin - clearance) / depth, 1.0)

def plan_worst(actions, position, rotation, controllers, table, reach=0.011):
    """(smallest barrier value along the planned path, which constraint, its gradient in the position). Constraints are the obstacles
    (the ellipsoid barrier, gradient = minus the separating normal) and the table (height above it, gradient = up)."""
    path = position + reach * np.cumsum(np.asarray(actions, float)[:, :3], axis=0)
    shape = rotation @ np.diag(EEF_AXES) @ rotation.T
    worst = (float((path[:, 2] - table).min()), "table", np.array([0.0, 0.0, 1.0]))
    for i, c in enumerate(controllers):
        h = min(barrier(p, rotation, c.direction, c.obstacle) for p in path)
        if h < worst[0]:
            normal = np.linalg.solve(shape, c.direction)
            worst = float(h), i, -normal / np.linalg.norm(normal)
    return worst

def box_field(points, boxes):
    """Exact signed distance from each point to the nearest of the boxes (rows of center, rotation, half extents; negative inside) and
    its gradient."""
    rotation = boxes[:, 3:12].reshape(-1, 3, 3)
    local = np.einsum("bji,pbj->pbi", rotation, points[:, None] - boxes[None, :, :3])
    over = np.abs(local) - boxes[None, :, 12:]
    outside = np.maximum(over, 0)
    distance = np.linalg.norm(outside, axis=-1) + np.minimum(over.max(-1), 0)
    nearest, index = distance.argmin(1), np.arange(len(points))
    over, outside, sign = over[index, nearest], outside[index, nearest], np.sign(local[index, nearest])
    inside = distance[index, nearest] < 1e-6  # on the surface the offset is too short to normalise
    gradient = np.where(inside[:, None], np.eye(3)[over.argmax(1)], outside) * sign
    gradient = np.einsum("pij,pj->pi", rotation[nearest], gradient)
    return distance[index, nearest], gradient / (np.linalg.norm(gradient, axis=1, keepdims=True) + 1e-9)

def plan_worst_spheres(actions, position, spheres, boxes, table, reach=0.011, turn=0.09):
    """plan_worst for the whole robot: spheres (rows of center, radius, 3x6 map from end-effector twist to sphere motion) against the
    obstacles' boxes, gradient mapped back to the end-effector translation; the table stays the height of the end effector."""
    twist = np.cumsum(np.asarray(actions, float)[:, :6] * np.r_[[reach] * 3, [turn] * 3], axis=0)
    worst = (float((position[2] + twist[:, 2] - table).min()), "table", np.array([0.0, 0.0, 1.0]))
    if len(boxes) and len(spheres):
        maps = spheres[:, 4:].reshape(-1, 3, 6)
        for step in twist:
            distance, gradient = box_field(spheres[:, :3] + maps @ step, boxes)
            i = int((distance - spheres[:, 3]).argmin())
            if distance[i] - spheres[i, 3] < worst[0]:
                push = maps[i, :, :3].T @ gradient[i]
                worst = float(distance[i] - spheres[i, 3]), "obstacle", push / (np.linalg.norm(push) + 1e-9)
    return worst

def smallest_nudge(attempt, worst, margin, start=0.25, cap=5.0, growth=1.5):
    """attempt(direction, strength) -> (chunk, plan_worst of it). From an unsafe plan's `worst`, push along the barrier gradient with
    growing strength until the plan is safe; a constraint the push newly violates adds its gradient. Returns the first safe chunk, else
    the one with the largest barrier value, with its value, direction and every (strength, value) tried."""
    gradients, strength, best, tried = {}, start, None, []
    while True:
        gradients[worst[1]] = worst[2]
        direction = sum(gradients.values())
        direction = direction / (np.linalg.norm(direction) + 1e-9)
        chunk, worst = attempt(direction, strength)
        tried.append((strength, worst[0]))
        if best is None or worst[0] > best[1]:
            best = chunk, worst[0], direction
        if worst[0] >= margin or strength >= cap:
            return *best, tried
        strength = min(strength * growth, cap)

def raise_until_clear(attempt, alpha, cap, margin, growth=1.5):
    """attempt(alpha) -> (chunk, clearance), from `alpha` up by `growth` to `cap` until the clearance reaches the margin; returns the
    first clear chunk, else the one with the most clearance, with every (alpha, clearance) tried."""
    best, tried = None, []
    while True:
        chunk, clearance = attempt(alpha)
        tried.append((alpha, clearance))
        if best is None or clearance > best[1]:
            best = chunk, clearance
        if clearance >= margin or alpha >= cap:
            return *best, tried
        alpha = min(alpha * growth, cap)

def above_table(direction, height, clearance):
    """Direction with its downward part removed when the end effector is within `clearance` of the table surface."""
    if height > clearance or direction[2] >= 0:
        return direction
    out = direction * [1, 1, 0]
    norm = np.linalg.norm(out)
    return out / norm if norm > 1e-6 else np.zeros(3)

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
    def __init__(self, model, clusters, out, alpha=10.0, margin=0.05, backstop=False, constant=None, part="backbone", gated=False, release=None, vector=False, smooth=0.7, clearance=0.1, pull=0.0, ramp=False, fit=1.0, plan=False, alpha_max=0.0, minimal=False, spheres=False):
        """`constant`: a concept steered the whole episode, open loop (the paper's experiment), or with `gated` from when the barrier
        drops under the margin until it rises past `release` (hysteresis, default 3 x margin). `vector`: while gated on, steer every
        axis' cluster in proportion to the smoothed escape direction from the nearest obstacle. Otherwise the barrier picks a concept."""
        self.model, self.clusters, self.out, self.alpha, self.margin, self.backstop, self.constant, self.part, self.gated = model, clusters, Path(out), alpha, margin, backstop, constant, part, gated
        self.release, self.vector, self.smooth, self.clearance = 3 * margin if release is None else release, vector, smooth, clearance
        self.spheres = spheres  # minimal mode with the whole robot as spheres against the obstacles' exact boxes
        self.minimal = minimal  # plan mode reduced to the smallest added push along the barrier gradient that makes the plan safe
        self.alpha_max = alpha_max  # plan: raise alpha up to this until the steered plan is clear; 0 = one attempt
        self.plan = plan  # trigger on the policy's own unsteered next actions entering the margin, not on being close
        self.pull, self.ramp, self.fit = pull, ramp, fit  # ramp: alpha x how deep h is, 0 at release to 1 at contact; fit: scale on the obstacle axes

    def on_run_start(self, context):
        self.capture = self.model.steering(self.part)
        self.knob = self.capture.__enter__()

    def policy(self):
        """The model to run: itself, or with `plan` a wrapper whose predictions go through planned() (rlmesh binds predict_chunk when a
        model is built, so patching it afterwards has no effect)."""
        if not self.plan:
            return self.model
        from rlmesh.numpy import Model

        return Model(SimpleNamespace(spec=self.model.spec, native_chunk=self.model.native_chunk, predict_chunk=self.planned, predict=lambda observation: self.planned(observation)[0]))

    def planned(self, observation):
        """Predict unsteered; if that plan enters the margin, predict again from the same noise with steering on, stronger until clear."""
        import torch

        position, rotation = self.pose[0], Rotation.from_quat(self.pose[1]).as_matrix()
        if self.minimal:
            return self.nudged(observation, position, rotation)
        clearance = lambda chunk: plan_clearance(np.asarray(chunk)[: self.model.execution_horizon], position, rotation, self.controllers)
        self.knob["alpha"], self.knob["neurons"] = None, {}
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        chunk = self.model.predict_chunk(observation)
        before = after = clearance(chunk)
        tried = []
        self.strength = plan_strength(before, self.margin)
        self.on = bool(self.strength) and bool(vector_knob(self.steering, self.clusters, 1.0)[0])
        if self.on:
            def attempt(alpha):
                torch.set_rng_state(cpu)
                if gpu:
                    torch.cuda.set_rng_state_all(gpu)
                self.knob["neurons"], self.knob["alpha"] = vector_knob(self.steering, self.clusters, alpha)
                chunk = self.model.predict_chunk(observation)
                return chunk, clearance(chunk)

            chunk, after, tried = raise_until_clear(attempt, self.alpha * self.strength, self.alpha_max, self.margin)
            self.knob["alpha"], self.knob["neurons"] = None, {}
        self.log[-1].update(concept="vector" if self.on else None, strength=round(self.strength, 3), plan_h=float(before), steered_plan_h=float(after), tried=[(round(a, 3), round(float(c), 4)) for a, c in tried])
        return chunk

    def nudged(self, observation, position, rotation):
        """The policy's chunk untouched when its plan is safe, else re-predicted from the same noise with the smallest nudge."""
        import torch

        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        def measure(chunk):
            actions = np.asarray(chunk)[: self.model.execution_horizon]
            if self.spheres:
                return plan_worst_spheres(actions, position, *self.geometry, self.table)
            return plan_worst(actions, position, rotation, self.controllers, self.table)

        self.knob.update(alpha=None, neurons={}, add=True)
        chunk = self.model.predict_chunk(observation)
        worst = measure(chunk)
        entry = {"plan_h": worst[0], "steered_plan_h": worst[0], "worst": worst[1], "tried": []}
        if worst[0] < self.margin:
            def attempt(direction, strength):
                torch.set_rng_state(cpu)
                if gpu:
                    torch.cuda.set_rng_state_all(gpu)
                self.knob["neurons"], self.knob["alpha"] = vector_knob(direction, self.clusters, strength)
                chunk = self.model.predict_chunk(observation)
                return chunk, measure(chunk)

            chunk, after, direction, tried = smallest_nudge(attempt, worst, self.margin, cap=self.alpha_max)
            self.knob.update(alpha=None, neurons={})
            entry.update(steered_plan_h=after, direction=direction.round(3).tolist(), tried=[(round(s, 3), round(h, 4)) for s, h in tried])
        self.on = bool(entry["tried"])
        self.log[-1].update(entry, concept="nudge" if self.on else None)
        return chunk

    def on_episode_start(self, *, episode, seed):
        self.episode, self.controllers, self.last, self.log, self.lowest, self.steered, self.collided, self.on, self.direction, self.steering = episode, None, np.zeros(7), [], np.inf, 0, False, False, np.zeros(3), np.zeros(3)
        self.start_height, self.strength = None, 0.0

    def transform_observation(self, observation, *, episode, step):
        position, quaternion = np.asarray(observation["robot0_eef_pos"], float), np.asarray(observation["robot0_eef_quat"], float)
        self.pose = position, quaternion
        self.table = float(observation["table_height"][0])
        if self.spheres:
            robot, boxes = np.asarray(observation["robot_spheres"], float), np.asarray(observation["obstacle_boxes"], float)
            self.geometry = robot[robot[:, 3] > 0], boxes[boxes[:, 12] > 0]
        if self.controllers is None:
            rows = [row for row in np.asarray(observation["obstacles"], float) if np.any(row)]
            self.controllers = [SafetyController((row[:3], row[3:12].reshape(3, 3), row[12:] * self.fit), rotation=False) for row in rows]
        for controller in self.controllers:  # updates each controller's separating direction and h
            controller(self.last, position, quaternion)
        self.active = min(self.controllers, key=lambda c: c.h, default=None)
        h = self.active.h if self.active else np.inf
        if not self.plan:  # planned() decides once per chunk
            self.on = h < self.margin or (self.on and h < self.release)
        concept = self.constant if self.constant and (not self.gated or self.on) else None
        if self.vector and self.active:
            raw_escape = escape(position, self.active.obstacle)
            targets = [t for t in np.asarray(observation.get("target_positions", []), float) if np.any(t)]
            if targets:
                self.start_height = targets[0][2] if self.start_height is None else self.start_height
                target = current_target(targets, self.start_height)
                raw_escape = toward(around(raw_escape, position, target), position, target, self.pull)
            self.direction = self.smooth * self.direction + (1 - self.smooth) * raw_escape
            if not self.plan:
                self.strength = float(np.clip(1 - h / self.release, 0, 1)) if self.ramp else 1.0
            self.steering = above_table(self.direction / (np.linalg.norm(self.direction) + 1e-9), position[2] - self.table, self.clearance)
            neurons, alpha = vector_knob(self.steering, self.clusters, self.alpha * self.strength) if self.on else ({}, None)
            concept = ("nudge" if self.minimal else "vector") if neurons else None
        elif self.constant is None and h < self.margin:
            direction = gradients(position, Rotation.from_quat(quaternion).as_matrix(), self.active.direction, self.active.obstacle)[0]
            concept = concept_for(direction / (np.linalg.norm(direction) + 1e-9), self.clusters)
            concept = concept if concept in self.clusters else None
        if not self.vector:
            neurons, alpha = self.clusters[concept] if concept else ({}, None)
        if not self.plan:
            self.knob["alpha"], self.knob["neurons"] = (alpha or self.alpha, neurons) if concept else (None, {})
        self.lowest = min(self.lowest, h)
        self.log.append({"step": step, "h": float(h), "concept": concept, "eef": position.round(4).tolist(), "direction": self.steering.round(3).tolist(), "strength": round(self.strength, 3)})
        return None

    def transform_action(self, action, *, episode, step):
        self.last = np.asarray(action, float)
        return self.active(self.last, *self.pose).astype(np.float32) if self.backstop and self.active else None

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        assert not self.plan or any("plan_h" in x for x in self.log), "planned() was never called"
        self.steered = sum(bool(x["concept"]) for x in self.log)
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
    parser.add_argument("--clearance", type=float, default=0.1, help="--vector: no downward steering within this height (m) of the table")
    parser.add_argument("--pull", type=float, default=0.0, help="--vector: weight of the pull towards the task object (its destination once lifted)")
    parser.add_argument("--ramp", action="store_true", help="--vector: scale alpha from 0 at --release to 1 at barrier 0")
    parser.add_argument("--plan", action="store_true", help="--vector: steer only when the policy's own next actions would bring the barrier under --margin (predicts twice then)")
    parser.add_argument("--alpha-max", type=float, default=0.0, help="--plan: raise alpha x1.5 at a time up to this until the steered plan is clear (0 = single attempt)")
    parser.add_argument("--minimal", action="store_true", help="with --vector --plan: no target, retreat, smoothing or height rules; add the smallest push along the barrier gradient (obstacles and table) that makes the plan safe")
    parser.add_argument("--spheres", action="store_true", help="with --minimal: whole robot and grasped object as spheres against the exact distance to the obstacles' collision boxes")
    parser.add_argument("--fit", type=float, default=1.0, help="scale on the obstacle ellipsoid axes; 0.577 undoes the sqrt(3) corner-enclosing inflation")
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
        kwargs = {**kwargs, "collision_geometry": True} if args.spheres else kwargs
        if (out / f"task-{tag}" / "summary.json").exists():
            continue
        name, hook = f"{args.env}-{args.suite}-{tag}", Steer(model, clusters, out / f"task-{tag}", alpha=args.alpha, margin=args.margin if args.alpha else -np.inf, backstop=args.backstop, constant=args.constant, part=args.part, gated=args.gated, release=args.release, vector=args.vector, clearance=args.clearance, pull=args.pull, ramp=args.ramp, fit=args.fit, plan=args.plan, alpha_max=args.alpha_max, minimal=args.minimal, spheres=args.spheres)
        server = repro.serve(args.env, ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], out / f"{name}.log")
        try:
            result = evaluate.run(f"{args.host}/{name}", hook.policy(), episodes=args.episodes, seed=args.seed, out=out / f"task-{tag}", execution_horizon=model.execution_horizon, video=True, hooks=[hook])
        finally:
            repro.stop(server)
        print(f"task {tag}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)

if __name__ == "__main__":
    main()
