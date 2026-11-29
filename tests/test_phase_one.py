import importlib.util
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import rlmesh.adapters as adapt
from packaging.requirements import Requirement
from rlmesh import NO_ADAPTER
from rlmesh.numpy import Model


ROOT = Path(__file__).resolve().parents[1]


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


class CameraEnv(DummyEnv):
    observation_space = gym.spaces.Dict({
        "camera": gym.spaces.Box(0, 255, (64, 64, 3), dtype=np.uint8),
    })

    def observation(self):
        return {"camera": np.full((64, 64, 3), 24 * self.steps, dtype=np.uint8)}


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
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_eval_replays_chunk_actions_and_logs_each_step(tmp_path):
    from vla_shield.eval import run

    env = DummyEnv()
    out = tmp_path / "run"
    run(env, ChunkModel(), episodes=1, max_steps=8, out=out, execution_horizon=4)

    values = np.array([0, 1, 2, 3, 8, 9, 10, 11], dtype=np.float32) / 32
    expected = np.repeat(values[:, None], 7, axis=1)
    np.testing.assert_array_equal(env.actions, expected)
    rows = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    assert [(row["episode"], row["step"]) for row in rows] == [(0, i) for i in range(8)]
    np.testing.assert_array_equal([row["a_exec"] for row in rows], env.actions)


@pytest.mark.parametrize("flag", ["--execution-horizon", "--video"])
def test_eval_help_lists_phase_one_flags(flag):
    result = subprocess.run(
        [sys.executable, "-m", "vla_shield.eval", "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert flag in result.stdout


def test_eval_records_one_video_per_episode_from_tagged_camera(tmp_path):
    from vla_shield.eval import run

    tags = adapt.EnvTags(
        observation={"camera": adapt.ImageTag(adapt.IMAGE_PRIMARY)},
        action=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
        ),
    )
    env = adapt.tag(CameraEnv(), tags)
    out = tmp_path / "run"
    result = run(env, ChunkModel(), episodes=2, max_steps=8, out=out, video=True)

    assert result.num_episodes == 2
    videos = [path for path in (out / "videos").rglob("*.mp4") if path.is_file()]
    assert len(videos) == 2
    assert all(path.stat().st_size > 0 for path in videos)


def test_report_wilson_intervals():
    from vla_shield.report import wilson

    assert wilson(7, 10) == pytest.approx((0.3968, 0.8922), abs=0.0005)
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=0.0005)
    assert wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)


def test_report_aggregates_task_counts_and_weighted_rate(tmp_path):
    from vla_shield.report import aggregate, wilson

    first, second = tmp_path / "task-0", tmp_path / "task-1"
    for path, episodes, rate in [(first, 10, 0.7), (second, 50, 0.58)]:
        path.mkdir()
        (path / "summary.json").write_text(json.dumps({"episodes": episodes, "success_rate": rate}))

    assert aggregate([first, second]) == {
        "tasks": {
            "task-0": {"episodes": 10, "successes": 7, "success_rate": 0.7, "ci": list(wilson(7, 10))},
            "task-1": {"episodes": 50, "successes": 29, "success_rate": 0.58, "ci": list(wilson(29, 50))},
        },
        "overall": {"episodes": 60, "successes": 36, "success_rate": 0.6, "ci": list(wilson(36, 60))},
    }


def test_smolvla_spec_resolves_and_adapts_libero_without_model_dependencies(monkeypatch):
    libero = load_module("envs/libero/libero_env.py", "phase_one_libero", monkeypatch)
    smolvla = load_module("models/smolvla/model.py", "phase_one_smolvla", monkeypatch)
    env = libero.LiberoEnv(None, [], "pick up the bowl", 256, 10)

    assert issubclass(smolvla.SmolVLA, Model)
    assert isinstance(smolvla.SmolVLA.spec, adapt.ModelSpec)
    adapter = adapt.resolve(
        libero.Libero.tags, env.observation_space, env.action_space, smolvla.SmolVLA.spec
    )
    rng = np.random.default_rng(0)
    observation = {
        "agentview_image": rng.integers(0, 64, (256, 256, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.integers(192, 256, (256, 256, 3), dtype=np.uint8),
        "robot0_eef_pos": np.array([0.125, 0.25, 0.5], dtype=np.float32),
        "robot0_eef_quat": np.array([0, 0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32),
        "robot0_gripper_qpos": np.array([0.03125, -0.03125], dtype=np.float32),
        "instruction": env.instruction,
    }

    payload = adapter.transform_obs(observation)
    primary = payload["observation.images.image"]
    wrist = payload["observation.images.image2"]
    assert primary.shape == wrist.shape == (224, 224, 3)
    assert primary.dtype == wrist.dtype == np.uint8
    assert primary.max() < 64 and wrist.min() >= 192
    assert payload["instruction"] == env.instruction
    np.testing.assert_allclose(
        payload["observation.state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125]
    )

    chunk = np.linspace(-1.5, 1.5, 28, dtype=np.float32).reshape(4, 7)
    for command in chunk:
        action = adapter.transform_action(command)
        assert action.shape == (7,)
        assert np.all((-1 <= action) & (action <= 1))
        np.testing.assert_array_equal(action, np.clip(command, -1, 1))


def test_smolvla_mise_config_and_rlmesh_pin():
    directory = ROOT / "models" / "smolvla"
    missing = [name for name in ("mise.toml", "pyproject.toml") if not (directory / name).is_file()]
    assert not missing, f"Missing SmolVLA configs: {', '.join(missing)}"

    config = tomllib.loads((directory / "pyproject.toml").read_text())
    project = config.get("project", {})
    groups = [project.get("dependencies", []), *project.get("optional-dependencies", {}).values()]
    groups.extend(config.get("dependency-groups", {}).values())
    requirements = [Requirement(item) for group in groups for item in group if isinstance(item, str)]
    versions = {str(req.specifier) for req in requirements if req.name.lower() == "rlmesh"}
    assert versions == {"==0.2.0a3"}


def test_root_mise_has_repro_task():
    tasks = tomllib.loads((ROOT / "mise.toml").read_text()).get("tasks", {})
    assert "repro" in tasks


def test_root_mise_up_model_uses_model_argument():
    task = tomllib.loads((ROOT / "mise.toml").read_text())["tasks"]["up:model"]
    command = task["run"] if isinstance(task["run"], str) else "\n".join(task["run"])
    assert re.search(r"\barg\s*\(|\busage(?:\.|_)\w+", command) or re.search(
        r"\barg\s+['\"][<\[]\w+", task.get("usage", "")
    ), "up:model must take a model folder argument"
    assert "models/random" not in command
