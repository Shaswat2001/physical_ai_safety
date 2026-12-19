import numpy as np

def box_distance(points, center, half):
    offset = np.abs(points - center) - half
    return np.linalg.norm(np.maximum(offset, 0), axis=-1) + np.minimum(offset.max(axis=-1), 0)
