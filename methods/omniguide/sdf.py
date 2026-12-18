import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates


class DistanceField:
    def __init__(self, cloud, voxel=0.01, padding=0.3):
        self.voxel, self.origin = voxel, np.asarray(cloud).min(0) - padding
        occupied = np.zeros(np.ceil((cloud.max(0) + padding - self.origin) / voxel).astype(int) + 1, dtype=bool)
        occupied[tuple(np.round((cloud - self.origin) / voxel).astype(int).T)] = True
        self.sdf = (distance_transform_edt(~occupied) - distance_transform_edt(occupied)) * voxel

    def __call__(self, points):
        coordinates = (np.atleast_2d(points) - self.origin).T / self.voxel
        return map_coordinates(self.sdf, coordinates, order=1, mode="nearest")

    def gradient(self, points, step=None):
        step = step or self.voxel
        return np.stack([(self(points + offset) - self(points - offset)) / (2 * step) for offset in np.eye(3) * step], -1)
