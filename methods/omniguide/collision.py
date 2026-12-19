import numpy as np

class CollisionGuide:
    def __init__(self, field, gain=(0.013, 0.013, 0.013), distance=0.15, weight=0.3, floor=1e-3):
        self.field, self.gain, self.distance, self.weight, self.floor = field, np.asarray(gain), distance, weight, floor
        self.position, self.active = None, 0

    def __call__(self, chunk):
        positions = self.position + np.cumsum(chunk[:, :3] * self.gain, 0)
        sdf = np.maximum(self.field(positions), self.floor)
        self.positions, self.sdf = positions, sdf
        band = sdf <= self.distance
        force = -self.field.gradient(positions) / sdf[:, None] * band[:, None]
        grad = np.zeros_like(chunk)
        grad[:, :3] = self.weight * np.cumsum(force[::-1], 0)[::-1] * self.gain
        self.active += band.any()
        return grad
