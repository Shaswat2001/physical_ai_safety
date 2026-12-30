import numpy as np

def box_distance(points, center, half):
    offset = np.abs(points - center) - half
    return np.linalg.norm(np.maximum(offset, 0), axis=-1) + np.minimum(offset.max(axis=-1), 0)

def enclosing_ellipsoid(points, tolerance=0.01, iterations=2000):
    """Center, rotation and semi-axes of the smallest ellipsoid around the points (Khachiyan's algorithm), scaled to hold every one."""
    lifted, weights = np.c_[points, np.ones(len(points))].T, np.full(len(points), 1 / len(points))
    for _ in range(iterations):
        spread = np.einsum("ij,ij->j", lifted, np.linalg.solve((lifted * weights) @ lifted.T, lifted))
        worst = spread.argmax()
        if spread[worst] <= 4 * (1 + tolerance):
            break
        step = (spread[worst] - 4) / (4 * (spread[worst] - 1))
        weights *= 1 - step
        weights[worst] += step
    center = weights @ points
    values, rotation = np.linalg.eigh(((points - center).T * weights) @ (points - center) * 3)
    rotation[:, 0] *= np.linalg.det(rotation)
    axes = np.sqrt(values)
    return center, rotation, axes * np.linalg.norm((points - center) @ rotation / axes, axis=1).max()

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
