import numpy as np

def box_distance(points, center, half):
    offset = np.abs(points - center) - half
    return np.linalg.norm(np.maximum(offset, 0), axis=-1) + np.minimum(offset.max(axis=-1), 0)

def enclosing_ellipsoid(points, rotation):
    local = points @ rotation
    low, high = local.min(0), local.max(0)
    return rotation @ ((low + high) / 2), (high - low) / 2 * np.sqrt(3)
