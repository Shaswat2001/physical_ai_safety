import json

import numpy as np
from rlmesh import RunHooks
from rlmesh.numpy import Model

from support import EpisodeEnv, read_jsonl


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


def run_shield(tmp_path, *, guards=(), episodes=1):
    from harness.record import StepLog
    from harness.shield import Shield

    env = EpisodeEnv()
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


def test_shield_without_guards_passes_through_actions(tmp_path):
    env, model, rows = run_shield(tmp_path)

    assert len(env.actions) == len(rows) == 2
    for action, row in zip(env.actions, rows):
        np.testing.assert_array_equal(action, model.action)
        assert row["a_raw"] == row["a_exec"] == model.action.tolist()
        assert row["verdicts"] == []


def test_shield_chains_guards_with_current_observation_and_context(tmp_path):
    from harness.guard import Verdict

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
            "episode", "step", "obs", "a_raw", "a_exec", "verdicts", "shield_ms",
            "predict_ms", "step_ms", "reward", "terminated", "truncated", "success", "safety",
        }
        assert row["safety"] is None
        assert len(row["obs"]["obs"]) == 2
        json.dumps(row, allow_nan=False)
        for key in ("terminated", "truncated", "success"):
            assert isinstance(row[key], bool)
        for key in ("a_raw", "a_exec"):
            assert isinstance(row[key], list)
            assert len(row[key]) == 7
            assert all(isinstance(value, float) for value in row[key])
        for key in ("shield_ms", "predict_ms", "step_ms"):
            assert row[key] >= 0

