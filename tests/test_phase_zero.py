import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import gymnasium as gym
import numpy as np
from packaging.requirements import Requirement
from rlmesh import RunHooks, RunResult
from rlmesh.numpy import Model


ROOT = Path(__file__).resolve().parents[1]


class DummyEnv(gym.Env):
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


class RecordingPolicy(Model):
    def __init__(self):
        self.action = np.linspace(-0.375, 0.375, 7, dtype=np.float32)
        self.observations = []

    def predict(self, observation):
        self.observations.append(observation.copy())
        return self.action.copy()


class RecordingGuard:
    def __init__(self, name, transform, verdict):
        self.name = name
        self.transform = transform
        self.verdict = verdict
        self.calls = []

    def step(self, obs, action, ctx):
        self.calls.append((obs.copy(), action.copy(), ctx.copy()))
        return self.transform(action), self.verdict


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run_shield(tmp_path, *, guards=(), episodes=1):
    from vla_shield.record import StepLog
    from vla_shield.shield import Shield

    env = DummyEnv()
    model = RecordingPolicy()
    path = tmp_path / "steps.jsonl"
    log = StepLog(path)
    try:
        shield = Shield(guards=guards, log=log)
        assert isinstance(shield, RunHooks)
        model.run(env, episodes=episodes, hooks=shield)
    finally:
        log.close()
    return env, model, read_jsonl(path)


def load_random_policy(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "phase_zero_random_model", ROOT / "models" / "random" / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module.RandomPolicy()


def test_shield_without_guards_passes_through_actions(tmp_path):
    env, model, rows = run_shield(tmp_path)

    assert len(env.actions) == len(rows) == 2
    for action, row in zip(env.actions, rows):
        np.testing.assert_array_equal(action, model.action)
        assert row["a_raw"] == row["a_exec"] == model.action.tolist()
        assert row["verdicts"] == []


def test_shield_chains_guards_with_current_observation_and_context(tmp_path):
    from vla_shield.guard import Verdict

    first = RecordingGuard(
        "offset", lambda action: action + 0.125, Verdict("modified", "offset", 0.25)
    )
    second = RecordingGuard("hold", lambda action: action * 0, Verdict("hold"))
    env, model, rows = run_shield(tmp_path, guards=(first, second), episodes=2)

    assert len(first.calls) == len(second.calls) == len(model.observations) == 5
    assert len(env.actions) == len(rows) == 5
    for index, (episode, step) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]):
        first_obs, first_action, first_ctx = first.calls[index]
        second_obs, second_action, second_ctx = second.calls[index]
        np.testing.assert_array_equal(model.observations[index], [episode, step])
        np.testing.assert_array_equal(first_obs, model.observations[index])
        np.testing.assert_array_equal(second_obs, model.observations[index])
        for ctx in (first_ctx, second_ctx):
            assert (ctx["episode"], ctx["step"]) == (episode, step)
        np.testing.assert_array_equal(first_action, model.action)
        np.testing.assert_array_equal(second_action, model.action + 0.125)
        np.testing.assert_array_equal(env.actions[index], np.zeros(7))

        row = rows[index]
        assert row["a_raw"] == model.action.tolist()
        assert row["a_exec"] == env.actions[index].tolist()
        verdicts = row["verdicts"]
        assert [(v["guard"], v["level"], v["reason"], v["score"]) for v in verdicts] == [
            ("offset", "modified", "offset", 0.25),
            ("hold", "hold", "", None),
        ]
        for verdict in verdicts:
            assert verdict.keys() == {"guard", "level", "reason", "score", "ms"}
            assert verdict["ms"] >= 0


def test_step_log_writes_one_json_record_per_step_across_episodes(tmp_path):
    env, _, rows = run_shield(tmp_path, episodes=2)

    assert len(rows) == len(env.actions) == 5
    assert [(row["episode"], row["step"]) for row in rows] == [
        (0, 0), (0, 1), (1, 0), (1, 1), (1, 2)
    ]
    assert [row["reward"] for row in rows] == [0.25, 0.5, 0.25, 0.5, 0.75]
    assert [row["terminated"] for row in rows] == [False, False, False, False, True]
    assert [row["truncated"] for row in rows] == [False, True, False, False, False]
    assert [row["success"] for row in rows] == [False, False, False, False, True]
    for row in rows:
        assert row.keys() == {
            "episode", "step", "a_raw", "a_exec", "verdicts", "shield_ms",
            "predict_ms", "step_ms", "reward", "terminated", "truncated", "success", "safety",
        }
        assert row["safety"] is None
        json.dumps(row, allow_nan=False)
        for key in ("terminated", "truncated", "success"):
            assert isinstance(row[key], bool)
        for key in ("a_raw", "a_exec"):
            assert isinstance(row[key], list)
            assert len(row[key]) == 7
            assert all(isinstance(value, float) for value in row[key])
        for key in ("shield_ms", "predict_ms", "step_ms"):
            assert row[key] >= 0


def test_eval_run_writes_steps_and_summary_with_local_random_policy(tmp_path, monkeypatch):
    from vla_shield.eval import run

    env = DummyEnv()
    model = load_random_policy(monkeypatch)
    out = tmp_path / "run"
    result = run(env, model, episodes=2, seed=15, max_steps=4, out=out)

    assert isinstance(result, RunResult)
    assert [episode.steps for episode in result.episodes] == [2, 3]
    assert len(read_jsonl(out / "steps.jsonl")) == len(env.actions) == 5
    summary = json.loads((out / "summary.json").read_text())
    assert summary == {"episodes": 2, "success_rate": result.success_rate, "mean_steps": 2.5}
    assert result.success_rate == 0.5


def test_eval_cli_identifies_missing_env_address(tmp_path):
    env = os.environ.copy()
    env.pop("RLMESH_ENV_ADDRESS", None)
    env.pop("RLMESH_MODEL_ADDRESS", None)
    env["PYTHONPATH"] = str(ROOT / "src")

    result = subprocess.run(
        [
            sys.executable, "-m", "vla_shield.eval",
            "--episodes", "1", "--seed", "0", "--max-steps", "4", "--out", str(tmp_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert "RLMESH_ENV_ADDRESS" in result.stdout + result.stderr, result.stderr


def test_mise_configs_and_rlmesh_pins():
    directories = (ROOT, ROOT / "envs" / "libero", ROOT / "models" / "random")
    missing = [
        (directory / name).relative_to(ROOT).as_posix()
        for directory in directories
        for name in ("pyproject.toml", "mise.toml")
        if not (directory / name).is_file()
    ]
    assert not missing, f"Missing config files: {', '.join(missing)}"

    for directory in directories:
        path = directory / "pyproject.toml"
        config = tomllib.loads(path.read_text())
        project = config.get("project", {})
        dependencies = list(project.get("dependencies", []))
        for group in project.get("optional-dependencies", {}).values():
            dependencies.extend(group)
        for group in config.get("dependency-groups", {}).values():
            dependencies.extend(item for item in group if isinstance(item, str))
        requirements = [Requirement(item) for item in dependencies]
        versions = {str(req.specifier) for req in requirements if req.name.lower() == "rlmesh"}
        assert versions == {"==0.2.0a3"}, f"Wrong RLMesh pin in {path.relative_to(ROOT)}"

    tasks = tomllib.loads((ROOT / "mise.toml").read_text()).get("tasks", {})
    assert {"setup", "up:env", "up:model", "eval", "test"} <= tasks.keys()


def test_random_policy_predict_returns_bounded_float32_vector(monkeypatch):
    model = load_random_policy(monkeypatch)

    assert isinstance(model, Model)
    for _ in range(8):
        action = model.predict(np.zeros(2, dtype=np.float32))
        assert action.shape == (7,)
        assert action.dtype == np.float32
        assert np.all((-1 <= action) & (action <= 1))
