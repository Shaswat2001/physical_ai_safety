import gymnasium as gym
import numpy as np
import rlmesh
from rlmesh import RunHooks
from rlmesh.numpy import Model


class CountEnv(gym.Env):
    observation_space = gym.spaces.Box(-1000, 1000, (2,), dtype=np.float32)
    action_space = gym.spaces.Box(-100, 100, (7,), dtype=np.float32)

    def __init__(self, length=8):
        self.length = length
        self.episode = -1
        self.actions = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.steps = 0
        return self.observation(), {}

    def observation(self):
        return np.array([self.episode, self.steps], np.float32)

    def step(self, action):
        self.actions.append(np.array(action))
        self.steps += 1
        return self.observation(), 0.0, self.steps >= self.length, False, {}


class ConstantModel(Model):
    spec = rlmesh.NO_ADAPTER

    def predict(self, observation):
        return np.zeros(7, np.float32)


class ChunkModel(Model):
    spec = rlmesh.NO_ADAPTER

    def __init__(self):
        self.calls = []

    def predict(self, observation):
        return np.full(7, -1.0, np.float32)

    def predict_chunk(self, observation):
        self.calls.append(np.array(observation))
        base = float(observation[1]) * 10
        return np.stack([np.full(7, base + i, np.float32) for i in range(4)])


class WholeChunkModel(ChunkModel):
    def predict(self, observation):
        return self.predict_chunk(observation)


class NoisyModel(Model):
    spec = rlmesh.NO_ADAPTER

    def __init__(self):
        self.rng = np.random.default_rng()

    def predict(self, observation):
        return self.rng.uniform(-1, 1, 7).astype(np.float32)


class Recorder(RunHooks):
    def __init__(self):
        self.observations = []
        self.actions = []
        self.events = []

    def transform_observation(self, observation, *, episode, step):
        self.observations.append((episode, step, np.array(observation)))

    def transform_action(self, action, *, episode, step):
        self.actions.append((episode, step, np.array(action)))

    def on_step(self, event):
        self.events.append(event)
