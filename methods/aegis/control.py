import numpy as np
from scipy.spatial.transform import Rotation

EEF_OFFSET = np.array([0.0, 0.0, -0.08])
EEF_AXES = np.array([0.06, 0.12, 0.11])

def end_effector_ellipsoid(position, quaternion):
    rotation = Rotation.from_quat(quaternion).as_matrix()
    return position + rotation @ EEF_OFFSET, rotation, EEF_AXES
