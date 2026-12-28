import numpy as np

def box_distance(points, center, half):
    offset = np.abs(points - center) - half
    return np.linalg.norm(np.maximum(offset, 0), axis=-1) + np.minimum(offset.max(axis=-1), 0)

def enclosing_ellipsoid(points, rotation):
    local = points @ rotation
    low, high = local.min(0), local.max(0)
    return rotation @ ((low + high) / 2), (high - low) / 2 * np.sqrt(3)

def surface_points(vertices, faces, spacing=0.004):
    """Vertices plus points on every triangle, no two neighbours further apart than about `spacing`."""
    points = [vertices]
    for a, b, c in vertices[faces]:
        n = max(int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing)), 1)
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        u, v = (i[i + j <= n] / n)[:, None], (j[i + j <= n] / n)[:, None]
        points.append(a + u * (b - a) + v * (c - a))
    return np.unique(np.concatenate(points).round(4), axis=0)

BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 3, 7], [1, 7, 5]])

def box_corners(half):
    return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half

def sphere_cover(points, cell):
    """(n, 4) centers and radii of spheres covering the points: one per occupied cell of a grid along their principal axes."""
    mean = points.mean(0)
    axes = np.linalg.eigh(np.cov((points - mean).T))[1].T
    local = (points - mean) @ axes.T
    low, size = local.min(0), np.ptp(local, axis=0)
    count = np.maximum(np.ceil(size / cell).astype(int), 1)
    index = np.minimum(((local - low) / np.maximum(size, 1e-9) * count).astype(int), count - 1)
    spheres = []
    for key in np.unique(index, axis=0):
        inside = local[(index == key).all(1)]
        center = (inside.min(0) + inside.max(0)) / 2
        spheres.append(np.r_[center @ axes + mean, np.linalg.norm(inside - center, axis=1).max()])
    return np.array(spheres)
