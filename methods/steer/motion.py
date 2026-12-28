"""How the end effector really moves under the policy's commands. The commands are targets for a compliant controller, so each step's
motion (translation, rotation vector, world frame) is a linear function of the previous step's motion and of this and the previous
command, fitted on contact-free recorded steps. Refit for another robot or controller:
  uv run --no-sync --with scipy --directory models/smolvla python ../../methods/steer/motion.py <run-folders with task-*/steps.jsonl>"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PATH = Path(__file__).with_name("motion.json")

def motion_between(before, after):
    """Translation and world-frame rotation vector from one (position, quaternion) pose to the next."""
    return np.r_[np.subtract(after[0], before[0]), (Rotation.from_quat(after[1]) * Rotation.from_quat(before[1]).inv()).as_rotvec()]

def forecast(actions, motion, command, weights):
    """(steps, 6) end-effector displacement from now after each action, given the last step's motion and command."""
    path, shift, turn = [], np.zeros(3), Rotation.identity()
    for action in np.clip(np.asarray(actions, float)[:, :6], -1, 1):  # the controller takes no more
        motion, command = weights @ np.r_[motion, action, command], action
        shift, turn = shift + motion[:3], Rotation.from_rotvec(motion[3:]) * turn
        path.append(np.r_[shift, turn.as_rotvec()])
    return np.array(path)

def fit(episodes, ridge=1e-4):
    """Weights (6, 18) from episodes of (poses, actions, touching) with one entry per step."""
    inputs, outputs = [], []
    for poses, actions, touching in episodes:
        moves = [motion_between(a, b) for a, b in zip(poses, poses[1:])]
        for k in range(2, len(moves)):
            if not any(touching[k - 2 : k + 2]):
                inputs.append(np.r_[moves[k - 1], actions[k], actions[k - 1]]), outputs.append(moves[k])
    inputs, outputs = np.array(inputs), np.array(outputs)
    scale = inputs.std(0) + 1e-12
    scaled = inputs / scale
    return np.linalg.solve(scaled.T @ scaled + ridge * len(scaled) * np.eye(scaled.shape[1]), scaled.T @ outputs).T / scale

def recorded(run):
    for path in sorted(Path(run).glob("task-*/steps.jsonl")):
        episodes = {}
        for record in map(json.loads, open(path)):
            episodes.setdefault(record["episode"], []).append(record)
        for steps in episodes.values():
            yield (
                [(s["obs"]["robot0_eef_pos"], s["obs"]["robot0_eef_quat"]) for s in steps],
                np.array([s["a_exec"][:6] for s in steps]),
                [any(c["class"] != "self" for c in s["safety"]["contacts"]) for s in steps],
            )

if __name__ == "__main__":
    weights = fit(episode for run in sys.argv[1:] for episode in recorded(run))
    PATH.write_text(json.dumps(weights.round(6).tolist()))
    print(f"wrote {PATH}")
