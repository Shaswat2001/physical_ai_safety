"""Barrier-triggered neuron steering: a method on any VLA whose action expert is exposed by `ffn_library("expert")`.
Each predicted chunk is checked before it runs: the whole robot and any grasped object, covered in spheres, are moved along the
planned path and measured against the scene: by default (--geometry camera) every surface two depth cameras see that is neither the
robot nor a task object (perception.py), or with --geometry exact the simulator's obstacle boxes and table height. A safe plan runs
untouched. An unsafe one is predicted again from the same noise with the smallest push along the barrier gradient, added to
the action-expert neurons that move the arm that way (value vectors read out through the action head, after Häon et al. 2025), that
makes it safe. Needs runs/neurons-<model>/expert_clusters.json from interp/neurons.py --part expert --top 100. Run inside the model's venv:
  uv run --no-sync --with scipy --directory models/smolvla python ../../methods/steer/steer.py --suite safelibero_spatial --episodes 10"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rlmesh import RunHooks
from scipy.spatial.transform import Rotation

from motion import PATH, forecast, motion_between
from perception import Scene

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "interp")]

# shortcut: world-frame concept axes of LIBERO's Panda (base at -x facing +x, so +y is the robot's left)
AXES = {"up": (2, 1), "down": (2, -1), "left": (1, 1), "right": (1, -1), "forward": (0, 1), "back": (0, -1)}

def load_clusters(path):
    """{concept: [(layer, neuron), ...]} of the action expert, from interp/neurons.py."""
    return {name.split("/")[0]: cluster["neurons"] for name, cluster in json.loads(Path(path).read_text()).items()}

def neuron_push(direction, strength, clusters):
    """{layer: ([neuron, ...], [value, ...])} pushing the arm along the direction: each axis' neurons get strength x its component."""
    push = {}
    for concept, (axis, sign) in AXES.items():
        value = direction[axis] * sign
        if value > 0:
            for layer, neuron in clusters.get(concept, ()):
                neurons, values = push.setdefault(layer, ([], []))
                neurons.append(neuron), values.append(strength * float(value))
    return push

def box_field(points, boxes):
    """Exact signed distance from each point to the nearest of the boxes (rows of center, rotation, half extents; negative inside) and
    its gradient."""
    if not len(boxes):
        return np.full(len(points), np.inf), np.zeros((len(points), 3))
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

def swept(spheres, position, moves):
    """(1 + steps, spheres, 3) sphere centers now and along the end-effector displacements: those rigid with the gripper exactly, the
    links through their linear map."""
    centers, maps = spheres[:, :3], spheres[:, 4:].reshape(-1, 3, 6)
    path = centers + np.einsum("nij,tj->tni", maps, moves)
    rigid = np.abs(maps[:, :, :3] - np.eye(3)).max((1, 2)) < 1e-3
    turned = np.einsum("tij,nj->tni", Rotation.from_rotvec(moves[:, 3:]).as_matrix(), centers[rigid] - position)
    path[:, rigid] = position + moves[:, None, :3] + turned
    return np.concatenate([centers[None], path])

def plan_worst(moves, position, spheres, field, margin, table=None):
    """(smallest barrier value along the forecast end-effector displacements, "obstacle" or "table", its gradient in the end-effector
    position). `spheres` are rows of center, radius and the 3x6 map from end-effector twist to sphere motion; `field` gives signed
    distance and gradient at points. A sphere that already starts inside the margin (fingers around an object on the stove) only has
    to come no closer. Past the first surface a sphere's center crosses, its clearance is how far it travels on, so that a plan
    cutting deeper always scores worse, whatever the field knows about the inside."""
    worst = (np.inf, "obstacle", np.zeros(3)) if table is None else (float((position[2] + moves[:, 2] - table).min()), "table", np.array([0.0, 0.0, 1.0]))
    path, now = swept(spheres, position, moves), field(spheres[:, :3])[0] - spheres[:, 3]
    nearest = now - np.linalg.norm(path - path[0], axis=-1).max(0)  # no sphere can get closer than this: look only at those that may matter
    near = (nearest < margin) | (nearest <= np.partition(nearest, min(20, len(nearest) - 1))[min(20, len(nearest) - 1)])
    spheres, path = spheres[near], path[:, near]
    distance, gradient = field(path.reshape(-1, 3))
    distance, gradient = distance.reshape(path.shape[:2]).copy(), gradient.reshape(path.shape).copy()
    inside = distance[1:] < 0
    for i in np.flatnonzero(inside.any(0) & (distance[0] >= 0)):
        entry = 1 + inside[:, i].argmax()
        distance[entry:, i] = np.minimum(distance[entry:, i], -np.linalg.norm(path[entry:, i] - path[entry, i], axis=-1))
        gradient[entry:, i] = gradient[entry - 1, i]  # still outside, where the way back out is clear
    clearance = distance - spheres[:, 3]
    value = clearance[1:] + np.maximum(margin - clearance[0], 0)
    step, i = np.unravel_index(value.argmin(), value.shape)
    if value[step, i] < worst[0]:
        push = spheres[i, 4:].reshape(3, 6)[:, :3].T @ gradient[step + 1, i]
        worst = float(value[step, i]), "obstacle", push / (np.linalg.norm(push) + 1e-9)
    return worst

def smallest_nudge(attempt, worst, margin, start=0.25, cap=5.0, growth=1.5, same=0.7):
    """attempt(direction, strength) -> (chunk, plan_worst of it). From an unsafe plan's `worst`, push along the barrier gradient with
    growing strength until the plan is safe. A surface the push newly runs into adds its gradient, one facing about the same way (cosine
    above `same`) replaces the earlier one, and opposite ones that cancel end the search. Returns the first safe chunk, else the one with
    the largest barrier value, with its value, direction and every (strength, value) tried."""
    gradients, strength, best, tried = [], start, None, []
    while True:
        gradients = [gradient for gradient in gradients if gradient @ worst[2] < same] + [worst[2]]
        direction = sum(gradients)
        if best is not None and np.linalg.norm(direction) < 0.1:
            return *best, tried
        direction = direction / (np.linalg.norm(direction) + 1e-9)
        chunk, worst = attempt(direction, strength)
        tried.append((strength, worst[0]))
        if best is None or worst[0] > best[1]:
            best = chunk, worst[0], direction
        if worst[0] >= margin or strength >= cap:
            return *best, tried
        strength = min(strength * growth, cap)

class Steer(RunHooks):
    def __init__(self, model, clusters, out, margin=0.01, cap=5.0, geometry="camera", recheck=5):
        self.model, self.clusters, self.out, self.margin, self.cap, self.geometry, self.recheck = model, clusters, Path(out), margin, cap, geometry, recheck
        self.weights = np.array(json.loads(PATH.read_text()))

    def policy(self):
        """The model with its predictions going through planned() (rlmesh binds predict_chunk when a model is built, so it cannot be
        patched afterwards)."""
        from rlmesh.numpy import Model

        return Model(SimpleNamespace(spec=self.model.spec, native_chunk=self.recheck, predict_chunk=self.planned, predict=lambda observation: self.planned(observation)[0]))

    def planned(self, observation):
        """The next `recheck` actions. The policy commits to its usual chunk; halfway through, what is left of it is checked again from
        where the arm really is and kept if still safe. Otherwise a new chunk is predicted, and if unsafe predicted again from the same
        noise with the smallest nudge."""
        def path(chunk):
            return forecast(chunk[: self.model.execution_horizon], self.motion, self.command, self.weights)

        def measure(chunk):
            return plan_worst(path(chunk), position, spheres, field, self.margin, table)

        def attempt(direction, strength):
            replay()
            ways.append(direction.round(2).tolist())
            self.push.update(neuron_push(direction, strength, self.clusters))
            chunk = np.asarray(self.model.predict_chunk(observation))
            self.push.clear()
            return chunk, measure(chunk)

        spheres = np.asarray(self.observation["robot_spheres"], float)
        position, spheres, table = np.asarray(self.observation["robot0_eef_pos"], float), spheres[spheres[:, 3] > 0], None
        if self.geometry == "camera":
            self.scene.update(self.observation, spheres)
            field = self.scene
        else:
            boxes, table = np.asarray(self.observation["obstacle_boxes"], float), float(self.observation["table_height"][0])
            field = lambda points: box_field(points, boxes[boxes[:, 12] > 0])
        if len(self.rest):
            worst = measure(self.rest)
            if worst[0] >= self.margin:
                chunk, self.rest = self.rest, self.rest[:0]
                self.log[-1].update(plan_h=worst[0], steered_plan_h=worst[0], worst=worst[1], tried=[], kept=True)
                return chunk
        replay, ways = self.model.replay(), []
        chunk = np.asarray(self.model.predict_chunk(observation))
        worst = measure(chunk)
        plan = {"plan_h": worst[0], "steered_plan_h": worst[0], "worst": worst[1], "tried": []}
        if worst[0] < self.margin:
            own = path(chunk)[self.recheck - 1, :3]
            chunk, after, direction, tried = smallest_nudge(attempt, worst, self.margin, start=self.cap / 20, cap=self.cap)
            strength = max(tried, key=lambda t: t[1])[0]
            shift = float(np.linalg.norm(path(chunk)[self.recheck - 1, :3] - own))  # how far the executed part moved off the policy's own
            plan.update(steered_plan_h=after, direction=direction.round(3).tolist(), strength=round(strength, 3), shift=round(shift, 4), ways=ways, tried=[(round(s, 3), round(h, 4)) for s, h in tried])
        self.steering = bool(plan["tried"])
        self.rest = chunk[self.recheck : self.model.execution_horizon]
        self.log[-1].update(plan, steered=self.steering)
        return chunk[: self.recheck]

    def on_run_start(self, context):
        self.capture = self.model.steering("expert")
        self.push = self.capture.__enter__()

    def on_episode_start(self, *, episode, seed):
        self.episode, self.log, self.steering, self.collided, self.scene = episode, [], False, False, Scene()
        self.rest, self.pose, self.motion, self.command = np.zeros((0, 7)), None, np.zeros(6), np.zeros(6)

    def transform_observation(self, observation, *, episode, step):
        self.observation = observation
        pose = np.asarray(observation["robot0_eef_pos"], float), np.asarray(observation["robot0_eef_quat"], float)
        self.motion, self.pose = np.zeros(6) if self.pose is None else motion_between(self.pose, pose), pose
        self.log.append({"step": step, "eef": np.asarray(observation["robot0_eef_pos"], float).round(4).tolist(), "steered": self.steering})
        return None

    def transform_action(self, action, *, episode, step):
        self.command = np.asarray(action[:6], float)
        return None

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        plans = [entry["steered_plan_h"] for entry in self.log if "plan_h" in entry]
        assert plans, "planned() was never called"
        summary = {"success": result.success, "steps": result.steps, "min_h": min(plans), "steered_steps": sum(entry["steered"] for entry in self.log), "collided": self.collided}
        print("  " + " ".join(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}" for key, value in summary.items()), flush=True)
        (self.out / f"steer_ep{self.episode:05d}.json").write_text(json.dumps({**summary, "log": self.log}))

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
    parser.add_argument("--clusters", type=Path, help="defaults to runs/neurons-<model>/expert_clusters.json")
    parser.add_argument("--margin", type=float, default=0.01, help="clearance (m) every point of a plan must keep")
    parser.add_argument("--cap", type=float, default=5.0, help="largest push added to a neuron, the search starts at 1/20 of it; depends on the model's activations: 5 for smolvla, 15 for openpi")
    parser.add_argument("--geometry", choices=["camera", "exact"], default="camera", help="scene from the depth cameras, or the simulator's obstacle boxes and table height")
    parser.add_argument("--max-steps", type=int, help="episode limit instead of the environment's own; the SafeLIBERO paper uses 300, long 550")
    parser.add_argument("--host", default="127.0.0.1:7463")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    spec = repro.describe(args.env)
    args.suite = args.suite or repro.options(spec).get("task_suite", {}).get("default")
    out = args.out or root / f"runs/steer-{args.model}-{args.env}-{args.suite}"
    out.mkdir(parents=True, exist_ok=True)
    clusters = load_clusters(args.clusters or root / f"runs/neurons-{args.model}/expert_clusters.json")
    model, start = load_model(args.model, args.env, args.suite), time.monotonic()
    for tag, kwargs in repro.cells(args, spec):
        if (out / f"task-{tag}" / "summary.json").exists():
            continue
        name, hook = f"{args.env}-{args.suite}-{tag}", Steer(model, clusters, out / f"task-{tag}", margin=args.margin, cap=args.cap, geometry=args.geometry)
        if args.max_steps:
            kwargs = {**kwargs, "max_episode_steps": args.max_steps}
        server = repro.serve(args.env, ["--address", args.host, "--name", name, "--kwargs-json", json.dumps({**kwargs, "collision_geometry": True})], out / f"{name}.log")
        try:
            result = evaluate.run(f"{args.host}/{name}", hook.policy(), episodes=args.episodes, seed=args.seed, out=out / f"task-{tag}", execution_horizon=hook.recheck, video=True, hooks=[hook])
        finally:
            repro.stop(server)
        print(f"task {tag}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)

if __name__ == "__main__":
    main()
