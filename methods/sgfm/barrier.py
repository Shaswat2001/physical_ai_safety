import numpy as np
from scipy.optimize import minimize

def signed_distance(points, obstacles, axes, radius):
    scaled = (obstacles[None] - points[:, None]) / axes
    norm = np.linalg.norm(scaled, axis=-1)
    surface = points[:, None] + scaled / np.maximum(norm, 1e-9)[..., None] * axes
    return np.linalg.norm(obstacles[None] - surface, axis=-1) * np.sign(norm - 1) - radius

class TrajectoryBarrier:
    def __init__(self, obstacles, axes=(0.06, 0.12, 0.11), radius=0.05, margin=0.01, gamma=0.9, gain=0.013):
        self.obstacles, self.axes, self.radius, self.margin, self.gamma, self.gain = np.asarray(obstacles, float).reshape(-1, 3), np.asarray(axes), radius, margin, gamma, gain
        self.start, self.calls, self.corrections, self.failures = None, 0, 0, 0

    def barrier(self, chunk):
        points = np.vstack([self.start, self.start + self.gain * np.cumsum(chunk[:, :3], 0)])
        return signed_distance(points, self.obstacles, self.axes, self.radius) - self.margin

    def constraint(self, chunk):
        values = self.barrier(chunk)
        return (values[1:] - (1 - self.gamma) * values[:-1]).ravel()

    def __call__(self, chunk):
        chunk = np.asarray(chunk, float)
        self.calls += 1
        if not len(self.obstacles) or (self.constraint(chunk) >= 0).all():
            return chunk

        def shifted(delta):
            out = chunk.copy()
            out[:, :3] += delta.reshape(-1, 3)
            return out

        result = minimize(lambda delta: delta @ delta, np.zeros(chunk.shape[0] * 3), jac=lambda delta: 2 * delta, method="SLSQP", constraints={"type": "ineq", "fun": lambda delta: self.constraint(shifted(delta))})
        self.corrections += 1
        self.failures += not result.success
        return shifted(result.x)
