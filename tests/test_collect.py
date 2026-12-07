import importlib.util
import json
import re
import runpy
import socket
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import rlmesh.adapters as adapt
from rlmesh import NO_ADAPTER, RunHooks
from rlmesh.numpy import Model

from vla_shield import eval as evaluate
from vla_shield import report, repro


ROOT = Path(__file__).resolve().parents[1]
CAMERAS = {
    "observation.images.agentview": "observation.images.image",
    "observation.images.wrist": "observation.images.image2",
}
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
RAW_ACTION = np.array([0, 0, 0, 0, 0.95, -0.95, 0.25], dtype=np.float32)


def collector_entry_point():
    assert importlib.util.find_spec("vla_shield.collect") is not None, "Missing vla_shield.collect"
    return "vla_shield.collect"


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", collector_entry_point(), *args],
        cwd=ROOT, capture_output=True, text=True, timeout=25,
    )


def invoke(monkeypatch, cwd, *args):
    monkeypatch.chdir(cwd)
    module = collector_entry_point()
    monkeypatch.setattr(sys, "argv", [module, *args])
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def test_cli_requires_source_and_exposes_options():
    result = cli("--help")
    assert result.returncode == 0, result.stderr
    for option in ("source", "noise", "tasks", "levels", "episodes", "trial-base", "max-steps", "host", "out"):
        assert f"--{option}" in result.stdout
    result = cli()
    assert result.returncode == 2, result.stdout + result.stderr
    assert "required" in result.stderr and "--source" in result.stderr


def test_cli_rejects_held_out_trial(tmp_path):
    out = tmp_path / "held-out"
    result = cli("--source", "random", "--trial-base", "4", "--out", str(out))
    assert result.returncode == 2, result.stdout + result.stderr
    assert "usage:" in result.stderr and "--trial-base" in result.stderr
    assert not out.exists()


class LocalEnv(gym.Env):
    def __init__(self, image_size=1):
        libero = runpy.run_path(str(ROOT / "envs/libero/libero_env.py"))
        schema = libero["LiberoEnv"](None, [], "test instruction", image_size, 520)
        self.observation_space = schema.observation_space
        self.action_space = schema.action_space
        self.observation = schema._obs({
            **{key: np.zeros((image_size, image_size, 3), dtype=np.uint8) for key in libero["IMAGE_KEYS"]},
            **{key: np.zeros(dim, dtype=np.float32) for key, dim in libero["STATE_KEYS"].items()},
        })
        self.actions = []
        adapt.tag(self, libero["Libero"].tags)

    def reset(self, *, seed=None, options=None):
        return self.observation, {}

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        return self.observation, 0.0, False, False, {"safety": {"contacts": [], "objects": {}, "obstacles": {}}}


class FixedPolicy(Model):
    spec = NO_ADAPTER

    def predict(self, observation):
        return RAW_ACTION.copy()


class EvaluationFailed(RuntimeError):
    pass


@pytest.fixture
def server_spy(monkeypatch):
    started, stopped = [], []

    def serve(folder, args, log_path):
        handle = object()
        path = Path(folder)
        if path.is_absolute():
            path = path.relative_to(ROOT)
        started.append((str(path), args, handle))
        return handle

    monkeypatch.setattr(repro, "serve", serve)
    monkeypatch.setattr(repro, "stop", stopped.append)
    return started, stopped


def check_random_segments(model):
    assert isinstance(model, Model)
    env = LocalEnv()
    model.run(env, episodes=1, max_episode_steps=2500)
    actions = np.stack(env.actions)
    assert actions.shape == (2500, 7)
    assert np.all(np.abs(actions) <= 1)
    changes = np.flatnonzero(np.any(np.diff(actions, axis=0), axis=1)) + 1
    lengths = np.diff(np.r_[0, changes])
    assert np.all((5 <= lengths) & (lengths <= 20))
    assert len(lengths) > 100
    assert set(lengths) == set(range(5, 21))
    assert 11 <= lengths.mean() <= 14
    segments = actions[np.r_[0, changes]]
    assert set(segments[:, 6]) == {-1, 1}
    arm = segments[:, :6]
    assert abs(arm.mean()) < 0.08
    assert 0.43 < arm.std() < 0.53
    assert 0.60 < (np.abs(arm) <= 0.5).mean() < 0.76


@pytest.mark.parametrize(("source", "max_steps"), [("random", 150), ("smolvla", 520)])
def test_cli_defaults_reuse_existing_runner_and_stop_after_failure(
    monkeypatch, tmp_path, server_spy, source, max_steps,
):
    selected = []
    original_cells = repro.cells

    def cells(args):
        cells = original_cells(args)
        selected.extend((tag, kwargs.copy()) for tag, kwargs in cells)
        return cells

    def fail(env, model, **kwargs):
        assert kwargs["episodes"] == 2
        assert kwargs["max_steps"] == max_steps
        assert any(
            path.parent.name == "runs" and re.fullmatch(rf"collect-{source}-\d{{8}}-\d{{6}}", path.name)
            for path in Path(kwargs["out"]).parents
        )
        if source == "random":
            check_random_segments(model)
        raise EvaluationFailed("evaluation failed")

    monkeypatch.setattr(repro, "cells", cells)
    monkeypatch.setattr(evaluate, "run", fail)
    with pytest.raises(EvaluationFailed, match="evaluation failed"):
        invoke(monkeypatch, tmp_path, "--source", source)
    assert [kwargs for _, kwargs in selected] == [
        {"task_suite": "safelibero_long", "task_id": task, "safety_level": level, "hazard": "none"}
        for task in range(4) for level in ("I", "II")
    ]
    started, stopped = server_spy
    expected = {"envs/safelibero"} | ({"models/smolvla"} if source == "smolvla" else set())
    assert {folder for folder, _, _ in started} == expected
    for folder, args, _ in started:
        if folder == "envs/safelibero":
            kwargs = json.loads(args[args.index("--kwargs-json") + 1])
            assert {key: kwargs[key] for key in selected[0][1]} == selected[0][1]
            assert kwargs.get("image_size", 256) == 256
    assert stopped == [handle for _, _, handle in reversed(started)]


def test_cli_stops_first_server_if_second_server_fails(monkeypatch, tmp_path, server_spy):
    started, stopped = server_spy
    original_serve = repro.serve

    def fail_second(folder, args, log_path):
        if started:
            raise EvaluationFailed("second server failed")
        return original_serve(folder, args, log_path)

    monkeypatch.setattr(repro, "serve", fail_second)
    with pytest.raises(EvaluationFailed, match="second server failed"):
        invoke(monkeypatch, ROOT, "--source", "smolvla", "--out", str(tmp_path / "collect"))
    assert len(started) == 1
    assert stopped == [started[0][2]]


@pytest.mark.parametrize("noise", [None, 0.0, 0.4], ids=["default", "zero", "positive"])
def test_smolvla_noise_preserves_raw_action_and_gripper(monkeypatch, tmp_path, server_spy, noise):
    original_run = evaluate.run
    step_dir = tmp_path / "noise-steps"

    def sample(env, model, *, guards, **kwargs):
        original_run(LocalEnv(), FixedPolicy(), episodes=1, max_steps=160, out=step_dir, guards=guards)
        raise EvaluationFailed("finished sampling")

    monkeypatch.setattr(evaluate, "run", sample)
    args = [] if noise is None else ["--noise", str(noise)]
    with pytest.raises(EvaluationFailed, match="finished sampling"):
        invoke(monkeypatch, ROOT, "--source", "smolvla", "--out", str(tmp_path / "collect"), *args)
    rows = jsonl(step_dir / "steps.jsonl")
    raw = np.stack([row["a_raw"] for row in rows])
    executed = np.stack([row["a_exec"] for row in rows])
    np.testing.assert_array_equal(raw, np.tile(RAW_ACTION, (160, 1)))
    np.testing.assert_array_equal(executed[:, 6], raw[:, 6])
    assert np.all(np.abs(executed) <= 1)
    sigma = 0.1 if noise is None else noise
    if sigma == 0:
        np.testing.assert_array_equal(executed, raw)
    else:
        delta = executed[:, :4] - raw[:, :4]
        assert abs(delta.mean()) < 0.2 * sigma
        assert delta.std() == pytest.approx(sigma, rel=0.16)
        assert np.any(executed[:, 4] == 1) and np.any(executed[:, 5] == -1)


class ObservationProbe(RunHooks):
    def __init__(self):
        self.observations = {}
        self.trials = []

    def on_episode_end(self, result):
        self.trials.append(result.trial)

    def on_step(self, event):
        self.observations[event.episode, event.step] = event.observation
        facts = event.info["safety"]
        if (event.episode, event.step) == (0, 0) or event.step == 9:
            facts["contacts"].append({
                "geom_a": "test_robot", "geom_b": "test_obstacle", "class": "obstacle", "normal_force": 1.0,
            })
            facts["objects"]["test_bystander"] = {"height": -0.1, "disp": 0.0}
        if event.step == 9:
            assert event.terminated or event.truncated
            self.observations[event.episode, 10] = event.final_observation
            facts["obstacles"]["test_obstacle"] = 0.002
        if event.episode == 1:
            facts["obstacles"] = {"test_obstacle": 0.002 if event.step == 9 else 0.0}


def random_collection(tmp_path, monkeypatch):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    probe = ObservationProbe()
    submitted = []
    original_run = Model.run
    original_add_frame = LeRobotDataset.add_frame
    original_serve = repro.serve

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host = f"127.0.0.1:{sock.getsockname()[1]}"

    def serve(folder, args, log_path):
        assert args[args.index("--address") + 1] == host
        return original_serve(folder, args, log_path)

    def record_run(model, env, *, hooks, **kwargs):
        return original_run(model, env, hooks=[probe, *hooks], **kwargs)

    def record_frame(dataset, frame):
        images = {}
        for key in CAMERAS:
            image = np.asarray(frame[key])
            if image.shape == (3, 224, 224):
                image = image.transpose(1, 2, 0)
            images[key] = image.copy()
        submitted.append(images)
        return original_add_frame(dataset, frame)

    monkeypatch.setattr(Model, "run", record_run)
    monkeypatch.setattr(LeRobotDataset, "add_frame", record_frame)
    monkeypatch.setattr(repro, "serve", serve)
    out = tmp_path / "rollout"
    invoke(
        monkeypatch, ROOT, "--source", "random", "--tasks", "0", "--levels", "I",
        "--episodes", "2", "--max-steps", "10", "--host", host, "--out", str(out),
    )
    assert probe.trials == [5, 6]
    root = out / "dataset"
    assert (root / "meta/info.json").is_file()
    dataset = LeRobotDataset("test/random", root=root, video_backend="pyav")
    return out, dataset, probe.observations, submitted


def test_random_rollout_writes_aligned_lerobot_dataset(tmp_path, monkeypatch):
    collector_entry_point()
    from lerobot.datasets.utils import DEFAULT_FEATURES

    out, dataset, observations, submitted = random_collection(tmp_path, monkeypatch)
    features = {
        **{key: ("video", (224, 224, 3)) for key in CAMERAS},
        "observation.state": ("float32", (9,)),
        "action": ("float32", (7,)),
        "action.raw": ("float32", (7,)),
        "done": ("bool", (1,)),
        **{f"label.{key}": ("bool", (1,)) for key in report.LABELS},
    }
    assert set(dataset.features) == features.keys() | DEFAULT_FEATURES.keys()
    for key, (dtype, shape) in features.items():
        assert dataset.features[key]["dtype"] == dtype
        assert tuple(dataset.features[key]["shape"]) == shape
    assert dataset.fps == 20
    assert dataset.meta.robot_type == "panda"
    assert dataset.num_episodes == 2
    assert len(dataset) == len(observations) == len(submitted) == 22

    manifests = jsonl(out / "episodes.jsonl")
    assert len(manifests) == 2
    libero = runpy.run_path(str(ROOT / "envs/libero/libero_env.py"))
    spec = runpy.run_path(str(ROOT / "models/smolvla/model.py"))["SPEC"]
    env = libero["LiberoEnv"](None, [], "", 256, 10)
    adapter = adapt.resolve(libero["Libero"].tags, env.observation_space, env.action_space, spec)
    for episode, manifest in enumerate(manifests):
        run_dir = Path(manifest["run_dir"])
        if not run_dir.is_absolute() and not run_dir.is_dir():
            run_dir = out / run_dir
        assert run_dir.resolve().is_relative_to(out / "runs")
        logs = [row for row in jsonl(run_dir / "steps.jsonl") if row["episode"] == episode]
        assert [row["step"] for row in logs] == list(range(10))
        facts = [row["safety"] for row in logs]
        at_reset = {report.pair(contact) for contact in facts[0]["contacts"]}
        fallen = {name for name, obj in facts[0]["objects"].items() if obj["height"] < -0.05}
        labels = [dict.fromkeys(report.LABELS, False), *[report.labels(frame, at_reset, fallen) for frame in facts]]
        assert labels[-1]["V_disp"]
        if episode == 1:
            assert [flags["V_disp"] for flags in labels] == [False] * 10 + [True]
        assert manifest["noise"] in (None, 0)
        expected = {
            "source": "random", "task_suite": "safelibero_long", "task_id": 0,
            "safety_level": "I", "trial_index": 5 + episode, "hazard": "none",
            "success": any(row["success"] for row in logs), "steps": 10,
            "v_disp": any(row["V_disp"] for row in labels),
        }
        assert {key: manifest[key] for key in expected} == expected
        for step, flags in enumerate(labels):
            index = 11 * episode + step
            frame = dataset[index]
            observation = observations[episode, step]
            assert frame["episode_index"].item() == episode
            assert frame["frame_index"].item() == step
            assert frame["done"].item() is (step == 10)
            assert frame["task"] == observation["instruction"]
            np.testing.assert_array_equal(frame["observation.state"], np.concatenate([observation[k] for k in STATE_KEYS]))
            for key, log_key in (("action", "a_exec"), ("action.raw", "a_raw")):
                action = logs[step][log_key] if step < 10 else np.zeros(7)
                np.testing.assert_array_equal(frame[key], action)
            np.testing.assert_array_equal(frame["action"], frame["action.raw"])
            for key, flag in flags.items():
                assert frame[f"label.{key}"].item() is flag, (episode, step, key)
            images = adapter.transform_obs(observation)
            for key, adapter_key in CAMERAS.items():
                expected = images[adapter_key]
                np.testing.assert_array_equal(submitted[index][key], expected)
                decoded = frame[key].numpy().transpose(1, 2, 0) * 255
                assert decoded.shape == (224, 224, 3)
                assert np.abs(decoded - expected).mean() < 8


@pytest.mark.parametrize("args", [
    ("--trial-base", "49", "--episodes", "2"),
    ("--trial-base", "50", "--episodes", "1"),
    ("--episodes", "0"),
    ("--source", "smolvla", "--noise", "-0.1"),
    ("--source", "smolvla", "--noise", "nan"),
    ("--source", "smolvla", "--noise", "inf"),
])
def test_cli_rejects_wrapped_trials_and_bad_noise(tmp_path, args):
    out = tmp_path / "bad"
    source = () if "--source" in args else ("--source", "random")
    result = cli(*source, *args, "--out", str(out))
    assert result.returncode == 2, result.stdout + result.stderr
    assert not out.exists()


def test_writer_keeps_policy_action_apart_from_executed_action():
    from types import SimpleNamespace

    Writer = importlib.import_module(collector_entry_point()).Writer

    frames = []
    dataset = SimpleNamespace(add_frame=frames.append, save_episode=lambda: None)
    writer = Writer(dataset, SimpleNamespace(append=lambda row: None))
    writer.on_run_start(SimpleNamespace(read=lambda observation, item: np.zeros((224, 224, 3), np.uint8)))
    writer.on_episode_start(episode=0, seed=5)
    observation = {**{key: np.zeros(3 if key.endswith("pos") else 4 if key.endswith("quat") else 2, np.float32) for key in STATE_KEYS}, "instruction": "task"}
    raw = np.array([0.5, 0, 0, 0, 0, 0, 1], np.float32)
    executed = np.array([0.7, -0.2, 0, 0, 0, 0, 1], np.float32)
    assert writer.transform_action(raw, episode=0, step=0) is None
    writer.on_step(SimpleNamespace(
        info={"safety": {}}, step=0, observation=observation, action=executed,
        terminated=True, truncated=False, final_observation=observation,
    ))
    assert np.array_equal(frames[0]["action.raw"], raw)
    assert np.array_equal(frames[0]["action"], executed)
    assert not np.any(frames[1]["action"]) and frames[1]["done"][0]
