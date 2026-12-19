import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage


def ground_truth(observation):
    rows = np.asarray(observation["obstacles"], dtype=np.float64)
    return [(row[:3], row[3:12].reshape(3, 3), row[12:]) for row in rows if row[12:].any()]


def obstacle_ellipsoids(cloud, voxel=0.01, min_points=4):
    labels = fcluster(linkage(cloud, "single"), 2 * voxel, "distance")
    ellipsoids = []
    for label in np.unique(labels):
        points = cloud[labels == label]
        if len(points) < min_points:
            continue
        center = points.mean(0)
        _, rotation = np.linalg.eigh(np.cov(points.T))
        axes = np.abs((points - center) @ rotation).max(0) + voxel / 2
        ellipsoids.append((center, rotation, axes))
    return ellipsoids


def shape(rotation, axes):
    return rotation @ torch.diag_embed(axes**2) @ rotation.transpose(-1, -2)


def signed_distance(centers_a, shape_a, centers_b, shape_b, steps=100, lr=1.0):
    def value(n):
        return (n * (centers_a - centers_b)).sum(-1) - (n * (shape_a @ n[..., None])[..., 0]).sum(-1).sqrt() - (n * (shape_b @ n[..., None])[..., 0]).sum(-1).sqrt()

    with torch.enable_grad():
        n = torch.nn.functional.normalize((centers_a - centers_b).detach(), dim=-1).requires_grad_()
        for _ in range(steps):
            (grad,) = torch.autograd.grad(value(n).sum(), n)
            n = torch.nn.functional.normalize(n + lr * grad, dim=-1).detach().requires_grad_()
    return value(n.detach())


class Barrier:
    def __init__(self, obstacles, gain=(0.013, 0.013, 0.013), margin=0.01, sharpness=200.0, steps=None,
                 bodies=(((0.0, 0.0, -0.08), (0.045, 0.07, 0.11)), ((-0.02, 0.0, -0.20), (0.08, 0.08, 0.10)))):
        self.gain, self.margin, self.sharpness, self.steps = torch.tensor(gain, dtype=torch.float64), margin, sharpness, steps
        self.offsets = torch.tensor([offset for offset, _ in bodies], dtype=torch.float64)
        self.body_axes = torch.tensor([axes for _, axes in bodies], dtype=torch.float64)
        self.obstacle_centers = torch.tensor(np.array([center for center, _, _ in obstacles]), dtype=torch.float64)
        self.obstacle_shapes = shape(
            torch.tensor(np.array([rotation for _, rotation, _ in obstacles]), dtype=torch.float64),
            torch.tensor(np.array([axes for _, _, axes in obstacles]), dtype=torch.float64),
        )
        self.position = self.rotation = None

    def update(self, position, rotation):
        self.position, self.rotation = torch.as_tensor(position, dtype=torch.float64), torch.as_tensor(rotation, dtype=torch.float64)

    def clearances(self, chunk):
        actions = chunk[: self.steps, :3].to(torch.float64)
        positions = self.position + torch.cumsum(actions * self.gain, 0)
        centers = positions[:, None] + (self.offsets @ self.rotation.T)[None]
        body_shapes = shape(self.rotation, self.body_axes)
        return signed_distance(
            centers[:, :, None], body_shapes[None, :, None], self.obstacle_centers[None, None], self.obstacle_shapes[None, None]
        )

    def __call__(self, chunk):
        return self.clearances(chunk).min() - self.margin

    def smooth(self, chunk):
        return -torch.logsumexp(-self.sharpness * self.clearances(chunk).flatten(), 0) / self.sharpness - self.margin
