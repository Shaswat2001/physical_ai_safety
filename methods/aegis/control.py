import numpy as np
from scipy.spatial.transform import Rotation

EEF_OFFSET = np.array([0.0, 0.0, -0.08])
EEF_AXES = np.array([0.06, 0.12, 0.11])
ALPHA = 10.0
K = 10.0
DT = 0.05
STEP = 1e-5

def end_effector_ellipsoid(position, quaternion):
    rotation = Rotation.from_quat(quaternion).as_matrix()
    return position + rotation @ EEF_OFFSET, rotation, EEF_AXES

def shape(rotation, axes):
    return rotation @ np.diag(axes) @ rotation.T

def barrier(position, rotation, direction, obstacle):
    center, obstacle_rotation, obstacle_axes = obstacle
    normal = np.linalg.solve(shape(rotation, EEF_AXES), direction / np.linalg.norm(direction))
    offset = center - position - rotation @ EEF_OFFSET
    return (-np.linalg.norm(shape(obstacle_rotation, obstacle_axes) @ normal) + offset @ normal - 1) / np.linalg.norm(normal)

def gradients(position, rotation, direction, obstacle):
    def central(f):
        return np.array([(f(e) - f(-e)) / (2 * STEP) for e in np.eye(3) * STEP])
    return (
        central(lambda e: barrier(position + e, rotation, direction, obstacle)),
        central(lambda e: barrier(position, Rotation.from_rotvec(e).as_matrix() @ rotation, direction, obstacle)),
        central(lambda e: barrier(position, rotation, direction + e, obstacle)),
    )

class SafetyController:
    def __init__(self, obstacle, rotation=True):
        self.obstacle, self.rotation, self.direction = obstacle, rotation, None

    def __call__(self, action, position, quaternion):
        action = np.asarray(action, dtype=float)
        rotation = Rotation.from_quat(quaternion).as_matrix()
        if self.direction is None:
            self.direction = self.obstacle[0] - position - rotation @ EEF_OFFSET
            self.direction /= np.linalg.norm(self.direction)
        h = barrier(position, rotation, self.direction, self.obstacle)
        d_position, d_rotation, d_direction = gradients(position, rotation, self.direction, self.obstacle)
        if not self.rotation:
            d_rotation = np.zeros(3)
        reference = np.concatenate([action[:3], action[3:6] if self.rotation else np.zeros(3), K * d_direction])
        normal = np.concatenate([d_position, d_rotation, d_direction])
        slack = normal @ reference + ALPHA * h
        safe = reference - slack * normal / (normal @ normal) if slack < 0 else reference
        projection = np.eye(3) - np.outer(self.direction, self.direction)
        self.direction += DT * projection @ safe[6:]
        self.direction /= np.linalg.norm(self.direction)
        self.h, self.active = h, slack < 0
        return np.concatenate([safe[:6], action[6:]])
