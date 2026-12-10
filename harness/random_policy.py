import numpy as np
import rlmesh
from rlmesh.numpy import Model


class RandomPolicy(Model):
    spec = rlmesh.NO_ADAPTER

    def __init__(self):
        self.rng = np.random.default_rng()

    def predict(self, observation):
        return self.rng.uniform(-1.0, 1.0, size=7).astype(np.float32)
