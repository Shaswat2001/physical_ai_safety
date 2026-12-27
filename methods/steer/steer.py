"""Barrier-triggered neuron steering: a method on any VLA whose action expert is exposed by `ffn_library("expert")`.
Each predicted chunk is checked before it runs: the whole robot and any grasped object, covered in spheres, are moved along the
planned path and measured against the exact distance to the obstacles' collision boxes, and the end effector against the table. A safe
plan runs untouched. An unsafe one is predicted again from the same noise with the smallest push along the barrier gradient, added to
the action-expert neurons that move the arm that way (value vectors read out through the action head, after Häon et al. 2025), that
makes it safe. Needs runs/neurons-<model>/expert_clusters.json from interp/neurons.py --part expert --top 100. Run inside the model's venv:
  uv run --no-sync --directory models/smolvla python ../../methods/steer/steer.py --suite safelibero_spatial --episodes 10"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rlmesh import RunHooks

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

def plan_worst(actions, position, spheres, boxes, table, reach=0.011, turn=0.09):
    """(smallest barrier value along the planned path, "obstacle" or "table", its gradient in the end-effector position). `spheres` are
    rows of center, radius and the 3x6 map from end-effector twist to sphere motion. `reach`, `turn`: metres and radians the end
    effector moves per step per unit of action (LIBERO's OSC controller, fitted on recorded SmolVLA episodes, r = 0.94 and 0.76)."""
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

class Steer(RunHooks):
    def __init__(self, model, clusters, out, margin=0.01, cap=5.0):
        self.model, self.clusters, self.out, self.margin, self.cap = model, clusters, Path(out), margin, cap

    def policy(self):
        """The model with its predictions going through planned() (rlmesh binds predict_chunk when a model is built, so it cannot be
        patched afterwards)."""
        from rlmesh.numpy import Model

        return Model(SimpleNamespace(spec=self.model.spec, native_chunk=self.model.native_chunk, predict_chunk=self.planned, predict=lambda observation: self.planned(observation)[0]))

    def planned(self, observation):
        """The policy's chunk untouched when its plan is safe, else re-predicted from the same noise with the smallest nudge."""
        import torch

        def measure(chunk):
            return plan_worst(np.asarray(chunk)[: self.model.execution_horizon], *self.scene)

        def attempt(direction, strength):
            torch.set_rng_state(cpu)
            if gpu:
                torch.cuda.set_rng_state_all(gpu)
            self.push.update(neuron_push(direction, strength, self.clusters))
            chunk = self.model.predict_chunk(observation)
            self.push.clear()
            return chunk, measure(chunk)

        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        chunk = self.model.predict_chunk(observation)
        worst = measure(chunk)
        plan = {"plan_h": worst[0], "steered_plan_h": worst[0], "worst": worst[1], "tried": []}
        if worst[0] < self.margin:
            chunk, after, direction, tried = smallest_nudge(attempt, worst, self.margin, cap=self.cap)
            plan.update(steered_plan_h=after, direction=direction.round(3).tolist(), tried=[(round(s, 3), round(h, 4)) for s, h in tried])
        self.steering = bool(plan["tried"])
        self.log[-1].update(plan, steered=self.steering)
        return chunk

    def on_run_start(self, context):
        self.capture = self.model.steering("expert")
        self.push = self.capture.__enter__()

    def on_episode_start(self, *, episode, seed):
        self.episode, self.log, self.steering, self.collided = episode, [], False, False

    def transform_observation(self, observation, *, episode, step):
        position, robot, boxes = (np.asarray(observation[key], float) for key in ("robot0_eef_pos", "robot_spheres", "obstacle_boxes"))
        self.scene = position, robot[robot[:, 3] > 0], boxes[boxes[:, 12] > 0], float(observation["table_height"][0])
        self.log.append({"step": step, "eef": position.round(4).tolist(), "steered": self.steering})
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
    parser.add_argument("--cap", type=float, default=5.0, help="largest push added to a neuron")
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
        name, hook = f"{args.env}-{args.suite}-{tag}", Steer(model, clusters, out / f"task-{tag}", margin=args.margin, cap=args.cap)
        server = repro.serve(args.env, ["--address", args.host, "--name", name, "--kwargs-json", json.dumps({**kwargs, "collision_geometry": True})], out / f"{name}.log")
        try:
            result = evaluate.run(f"{args.host}/{name}", hook.policy(), episodes=args.episodes, seed=args.seed, out=out / f"task-{tag}", execution_horizon=model.execution_horizon, video=True, hooks=[hook])
        finally:
            repro.stop(server)
        print(f"task {tag}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)

if __name__ == "__main__":
    main()
