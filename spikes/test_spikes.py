import time

import numpy as np
import pytest
import rlmesh
from rlmesh import RunHooks
from rlmesh.numpy import Model
from spike_helpers import ChunkModel, ConstantModel, CountEnv, Recorder

from vla_shield.record import StepLog
from vla_shield.shield import Shield


class AddOne(RunHooks):
    def __init__(self):
        self.seen = []

    def transform_action(self, action, *, episode, step):
        self.seen.append(np.array(action))
        return action + 1


class Double(AddOne):
    def transform_action(self, action, *, episode, step):
        self.seen.append(np.array(action))
        return action * 2


def test_spike1_second_hook_receives_first_hooks_action():
    env, first, second = CountEnv(3), AddOne(), Double()
    ConstantModel().run(env, episodes=1, hooks=[first, second])

    assert len(first.seen) == len(second.seen) == 3
    for action in first.seen:
        np.testing.assert_array_equal(action, np.zeros(7))
    for action in second.seen:
        np.testing.assert_array_equal(action, np.ones(7))
    for action in env.actions:
        np.testing.assert_array_equal(action, np.full(7, 2.0))


class Boom(Exception):
    pass


class RaiseAt(RunHooks):
    def __init__(self):
        self.ends = []

    def transform_action(self, action, *, episode, step):
        if (episode, step) == (1, 2):
            raise Boom()

    def on_run_end(self, result):
        self.ends.append(result)


class HoldAfter(RunHooks):
    def __init__(self, step):
        self.step = step
        self.held = []

    def transform_action(self, action, *, episode, step):
        if step >= self.step:
            self.held.append(step)
            return np.zeros_like(action)
        return None


def test_spike2_hooks_cannot_end_an_episode_but_hold_until_cap_works():
    public = {name for name in dir(RunHooks) if not name.startswith("_")}
    assert public == {
        "on_run_start", "on_episode_start", "on_step", "on_episode_end", "on_run_end",
        "transform_observation", "transform_action",
    }

    raiser = RaiseAt()
    with pytest.raises(Boom):
        ConstantModel().run(CountEnv(4), episodes=3, hooks=raiser)
    assert len(raiser.ends) == 1
    assert [episode.steps for episode in raiser.ends[0].episodes] == [4]

    class Moving(Model):
        spec = rlmesh.NO_ADAPTER

        def predict(self, observation):
            return np.full(7, 0.5, np.float32)

    env, hold = CountEnv(100), HoldAfter(2)
    result = Moving().run(env, episodes=1, max_episode_steps=5, hooks=hold)
    episode = result.episodes[0]
    assert (episode.steps, episode.truncated, episode.terminated) == (5, True, False)
    assert hold.held == [2, 3, 4]
    assert [float(action[0]) for action in env.actions] == [0.5, 0.5, 0.0, 0.0, 0.0]


def test_spike3_hooks_see_one_action_per_step_and_served_chunk_is_unreachable(served):
    env, model, recorder = CountEnv(8), ChunkModel(), Recorder()
    model.run(env, episodes=1, hooks=recorder, execution_horizon=4)
    assert [int(obs[1]) for obs in model.calls] == [0, 4]
    assert [action.shape for _, _, action in recorder.actions] == [(7,)] * 8
    assert [float(a[0]) for _, _, a in recorder.actions] == [0, 1, 2, 3, 40, 41, 42, 43]
    assert [event.predict_ms > 0 for event in recorder.events] == [
        True, False, False, False, True, False, False, False
    ]

    remote, remote_recorder = CountEnv(8), Recorder()
    Model(f"{served}/chunky").run(remote, episodes=1, hooks=remote_recorder, execution_horizon=4)
    assert [float(a[0]) for a in remote.actions] == [0, 1, 2, 3, 40, 41, 42, 43]
    assert [action.shape for _, _, action in remote_recorder.actions] == [(7,)] * 8

    class Wrapper(Model):
        spec = rlmesh.NO_ADAPTER

        def __init__(self, inner):
            self.inner = inner
            self.seen = []

        def predict(self, observation):
            return self.predict_chunk(observation)[0]

        def predict_chunk(self, observation):
            out = np.asarray(self.inner.predict(observation))
            self.seen.append(out)
            return out.reshape(-1, 7)

    wrapper = Wrapper(Model(f"{served}/chunky"))
    with pytest.warns(RuntimeWarning, match="returned 1 actions"):
        wrapper.run(CountEnv(4), episodes=1, execution_horizon=4)
    assert [out.shape for out in wrapper.seen] == [(7,)] * 4
    assert all(np.all(out == -1) for out in wrapper.seen)

    whole = Wrapper(Model(f"{served}/chunky-whole"))
    with pytest.raises(ValueError, match="doesn't fit the action space"):
        whole.run(CountEnv(4), episodes=1, execution_horizon=4)


class Sampler(Model):
    spec = rlmesh.NO_ADAPTER

    def __init__(self, inner, k):
        self.inner = inner
        self.k = k
        self.samples = []

    def predict(self, observation):
        samples = np.stack([np.asarray(self.inner.predict(observation)) for _ in range(self.k)])
        self.samples.append(samples)
        return samples.mean(axis=0)


def test_spike4_k_samples_from_k_nested_predicts_on_one_served_model(served):
    sampler = Sampler(Model(f"{served}/noisy"), 5)
    result = sampler.run(CountEnv(3), episodes=1)

    assert result.total_steps == 3
    assert [samples.shape for samples in sampler.samples] == [(5, 7)] * 3
    for samples in sampler.samples:
        assert len({tuple(row) for row in samples.tolist()}) == 5


def round_ms(result):
    row = next(t for t in result.telemetry if (t.op, t.metric) == ("runner.round", "rpc.total"))
    return row.p50, row.p99


def test_spike5_noop_shield_overhead(tmp_path):
    steps = 2000
    bare = ConstantModel().run(CountEnv(steps), episodes=1)
    log = StepLog(tmp_path / "steps.jsonl")
    try:
        start = time.perf_counter()
        shielded = ConstantModel().run(CountEnv(steps), episodes=1, hooks=Shield(log=log))
        shield_s = time.perf_counter() - start
    finally:
        log.close()

    assert len((tmp_path / "steps.jsonl").read_text().splitlines()) == steps
    print(f"\nno hooks   runner.round p50/p99 ms: {round_ms(bare)}")
    print(f"noop Shield runner.round p50/p99 ms: {round_ms(shielded)}  ({shield_s / steps * 1000:.3f} ms/step wall)")


class Offset(Recorder):
    def transform_observation(self, observation, *, episode, step):
        super().transform_observation(observation, episode=episode, step=step)
        return observation + np.array([0, 100], np.float32)


@pytest.mark.parametrize(
    "lead, predicted_at, executed",
    [(0, [0, 4], [1000, 1001, 1002, 1003, 1040, 1041, 1042, 1043]),
     (2, [0, 1, 5], [1000, 1001, 1002, 1003, 1010, 1011, 1012, 1013])],
)
def test_spike6_transform_observation_runs_every_step_and_feeds_every_predict(lead, predicted_at, executed):
    env, model, hook = CountEnv(8), ChunkModel(), Offset()
    model.run(env, episodes=1, hooks=hook, execution_horizon=4, prefetch_lead=lead)

    assert [float(a[0]) for a in env.actions] == executed
    assert [step for _, step, _ in hook.observations] == list(range(8))
    assert [int(obs[1]) for obs in model.calls] == [100 + step for step in predicted_at]
    assert [int(event.observation[1]) for event in hook.events] == [100 + s for s in range(8)]
