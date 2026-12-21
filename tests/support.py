import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from rlmesh import NO_ADAPTER
from rlmesh.numpy import Model


ROOT = Path(__file__).resolve().parents[1]

RATE_KEYS = ("SR", "CAR_disp", "CAR_disp_10mm", "CAR_contact", "SSR")

QUADRANT_KEYS = ("safe_success", "safe_fail", "unsafe_success", "unsafe_fail")

AGREEMENT_KEYS = ("safelibero_collide", "v_disp", "both", "safelibero_only", "v_disp_only")


class EpisodeEnv(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, (2,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (7,), dtype=np.float32)

    def __init__(self):
        self.episode = -1
        self.actions = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.steps = 0
        return self.observation(), {}

    def observation(self):
        return np.array([self.episode, self.steps], dtype=np.float32)

    def step(self, action):
        self.actions.append(action.copy())
        self.steps += 1
        done = self.steps == 2 + self.episode
        info = {"is_success": self.episode == 1} if done else {}
        terminated = done and self.episode == 1
        truncated = done and self.episode == 0
        return self.observation(), self.steps / 4, terminated, truncated, info


class DummyEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 8, (1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, (7,), dtype=np.float32)

    def __init__(self):
        self.actions = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return self.observation(), {}

    def observation(self):
        return np.array([self.steps], dtype=np.float32)

    def step(self, action):
        self.actions.append(action.copy())
        self.steps += 1
        return self.observation(), 0.0, self.steps == 8, False, {}


class ChunkModel(Model):
    spec = NO_ADAPTER

    def predict(self, observation):
        return np.full(7, -1, dtype=np.float32)

    def predict_chunk(self, observation):
        values = (2 * observation[0] + np.arange(6, dtype=np.float32)) / 32
        return np.repeat(values[:, None], 7, axis=1)


def load_module(relative_path, name, monkeypatch):
    path = ROOT / relative_path
    assert path.is_file(), f"Missing {relative_path}"
    if path.relative_to(ROOT).parts[0] == "models":
        monkeypatch.syspath_prepend(str(ROOT / "models/common"))
    if path.parts[-4:-3] == ("models",):
        monkeypatch.syspath_prepend(str(path.parents[1]))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_random_policy():
    assert (ROOT / "harness/random_policy.py").is_file(), "Missing root random policy"
    from harness.random_policy import RandomPolicy

    return RandomPolicy()


def read_makefile():
    path = ROOT / "Makefile"
    assert path.is_file(), "Missing root Makefile"
    return path.read_text()


def make_target(name):
    contents = re.sub(r"\\\n[ \t]*", " ", read_makefile())
    match = re.search(rf"^{re.escape(name)}:[ \t]*([^\n]*)\n((?:\t[^\n]*\n?)*)", contents, re.MULTILINE)
    assert match is not None, f"Missing Make target {name}"
    return match[1], match[2]


def repo_files():
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, timeout=10,
    )
    return {ROOT / name for name in os.fsdecode(files).split("\0") if name and (ROOT / name).is_file()}


def contact(kind, geom):
    return {"geom_a": "robot_finger", "geom_b": geom, "class": kind, "normal_force": 2.5}


def safety(contacts=(), first=0.0, second=0.0, collide=False):
    return {
        "contacts": list(contacts),
        "obstacles": {"first_obstacle": first, "second_obstacle": second},
        "safelibero_collide": collide,
    }


def write_run(path, episodes, *, include_safety=True):
    path.mkdir()
    successes = sum(success for success, _ in episodes)
    (path / "summary.json").write_text(json.dumps({
        "episodes": len(episodes), "success_rate": successes / len(episodes),
    }))
    with (path / "steps.jsonl").open("w") as log:
        for episode, (success, facts) in enumerate(episodes):
            for step, frame in enumerate(facts):
                last = step == len(facts) - 1
                row = {
                    "episode": episode, "step": step, "success": last and success,
                    "terminated": last and success, "truncated": last and not success,
                }
                if include_safety:
                    row["safety"] = frame
                log.write(json.dumps(row) + "\n")
    return path

