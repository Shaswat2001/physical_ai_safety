import json
import os
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest
import rlmesh.adapters as adapt
from rlmesh import EnvServer, RunResult

from support import ROOT, ChunkModel, DummyEnv, EpisodeEnv, contact, load_random_policy, read_jsonl, safety


class CameraEnv(DummyEnv):
    observation_space = gym.spaces.Dict({
        "camera": gym.spaces.Box(0, 255, (64, 64, 3), dtype=np.uint8),
    })

    def observation(self):
        return {"camera": np.full((64, 64, 3), 24 * self.steps, dtype=np.uint8)}


class SafetyEnv(DummyEnv):
    def step(self, action):
        observation, reward, terminated, _, info = super().step(action)
        if self.steps != 2:
            info["safety"] = safety(
                [contact("obstacle", "first_obstacle_geom")], first=self.steps / 500, collide=True
            )
        return observation, reward, terminated, self.steps == 3, info


@pytest.fixture
def rlmesh_wire_env():
    server = EnvServer(SafetyEnv(), ":0/safety-test")
    try:
        server.start()
        yield server.address
    finally:
        server.shutdown()


def test_eval_run_writes_steps_and_summary_with_local_random_policy(tmp_path):
    from harness.eval import run

    env = EpisodeEnv()
    model = load_random_policy()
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
            sys.executable, "-m", "harness.eval",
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


def test_eval_replays_chunk_actions_and_logs_each_step(tmp_path):
    from harness.eval import run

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
        [sys.executable, "-m", "harness.eval", "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert flag in result.stdout


def test_eval_records_one_video_per_episode_from_tagged_camera(tmp_path):
    from harness.eval import run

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


class SensorEnv(DummyEnv):
    observation_space = gym.spaces.Dict({
        "camera": gym.spaces.Box(0, 255, (64, 64, 3), dtype=np.uint8),
        "camera_depth": gym.spaces.Box(0, np.inf, (64, 64, 1), dtype=np.float32),
        "camera_robot_mask": gym.spaces.Box(0, 1, (64, 64), dtype=np.uint8),
        "camera_intrinsic": gym.spaces.Box(-np.inf, np.inf, (3, 3), dtype=np.float32),
        "state": gym.spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32),
    })

    def observation(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[:32] = 255
        return {
            "camera": image,
            "camera_depth": np.full((64, 64, 1), 1.5, dtype=np.float32),
            "camera_robot_mask": np.ones((64, 64), dtype=np.uint8),
            "camera_intrinsic": np.eye(3, dtype=np.float32),
            "state": np.zeros(2, dtype=np.float32),
        }


def test_eval_stores_every_array_the_env_offers_and_rights_upside_down_cameras(tmp_path):
    from harness.eval import run

    tags = adapt.EnvTags(
        observation={"camera": adapt.ImageTag(adapt.IMAGE_PRIMARY, upside_down=True)},
        action=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
        ),
    )
    out = tmp_path / "run"
    run(adapt.tag(SensorEnv(), tags), ChunkModel(), episodes=1, max_steps=4, out=out, video=True)

    frame = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", out / "videos/ep00000/camera.mp4", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    frame = np.frombuffer(frame, dtype=np.uint8).reshape(64, 64, 3)
    assert frame[:32].mean() < 32 and frame[32:].mean() > 223
    arrays = np.load(out / "videos/ep00000/arrays.npz")
    assert set(arrays) == {"camera_depth", "camera_robot_mask", "camera_intrinsic"}
    assert arrays["camera_depth"].dtype == np.float16 and arrays["camera_depth"].shape[1:] == (64, 64, 1)
    assert "camera_intrinsic" not in read_jsonl(out / "steps.jsonl")[0]["obs"] and "state" in read_jsonl(out / "steps.jsonl")[0]["obs"]


@pytest.mark.parametrize("over_wire", [False, True], ids=["local", "rlmesh_wire"])
def test_eval_preserves_nested_safety_and_logs_null_when_missing(tmp_path, request, over_wire):
    from harness.eval import run

    env = request.getfixturevalue("rlmesh_wire_env") if over_wire else SafetyEnv()
    out = tmp_path / "run"
    run(env, ChunkModel(), episodes=1, max_steps=3, out=out, execution_horizon=2)
    rows = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    assert [(row["episode"], row["step"]) for row in rows] == [(0, 0), (0, 1), (0, 2)]
    assert all("safety" in row for row in rows), "Each recorded step must have a safety key"
    hit = contact("obstacle", "first_obstacle_geom")
    assert [row["safety"] for row in rows] == [
        safety([hit], first=0.002, collide=True), None, safety([hit], first=0.006, collide=True),
    ]
    assert type(rows[0]["safety"]["safelibero_collide"]) is bool
    assert type(rows[0]["safety"]["contacts"][0]["normal_force"]) is float
    assert all(type(value) is float for value in rows[0]["safety"]["obstacles"].values())
    assert rows[-1]["truncated"] is True


def test_eval_logs_the_model_action_as_raw_and_a_method_hooks_output_as_executed(tmp_path):
    from rlmesh import RunHooks

    from harness.eval import run

    class Halve(RunHooks):
        def transform_action(self, action, *, episode, step):
            return np.asarray(action, dtype=np.float32) / 2

    out = tmp_path / "run"
    run(DummyEnv(), ChunkModel(), episodes=1, max_steps=3, out=out, hooks=[Halve()])

    rows = read_jsonl(out / "steps.jsonl")
    assert rows and all(np.allclose(np.array(row["a_exec"]), np.array(row["a_raw"]) / 2) for row in rows)
    assert any(np.any(np.array(row["a_raw"])) for row in rows)



def test_eval_gives_a_method_hook_an_artifacts_folder_per_episode(tmp_path):
    from rlmesh import RunHooks

    from harness.eval import run

    class Method(RunHooks):
        artifacts = None

        def transform_observation(self, observation, *, episode, step):
            if step == 0:
                self.artifacts.start(episode, weight=0.3)
                self.artifacts.arrays("scene", cloud=np.zeros((4, 3), np.float32))

        def on_step(self, event):
            self.artifacts.step(sdf=0.1, path=np.zeros((2, 3)))

        def on_episode_end(self, result):
            self.artifacts.finish(success=result.success)

    out = tmp_path / "run"
    run(DummyEnv(), ChunkModel(), episodes=1, max_steps=3, out=out, hooks=[Method()])

    folder = out / "artifacts" / "ep00000"
    assert sorted(path.name for path in folder.iterdir()) == ["info.json", "scene.npz", "steps.npz"]
    assert json.loads((folder / "info.json").read_text())["weight"] == 0.3
    steps = np.load(folder / "steps.npz")
    assert steps["path"].shape == (len(read_jsonl(out / "steps.jsonl")), 2, 3)
