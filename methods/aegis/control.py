import numpy as np
from scipy.spatial.transform import Rotation

EEF_OFFSET = np.array([0.0, 0.0, -0.08])
EEF_AXES = np.array([0.06, 0.12, 0.11])
ALPHA = 10.0
K = 10.0
DT = 0.05
STEP = 1e-5

def end_effector_axes(instruction):
    """The official code makes the hand ellipsoid longer for the tall objects, which stick out below the gripper when carried."""
    tall = any(name in instruction.lower() for name in ("orange juice", "milk", "alphabet soup"))
    return np.array([0.06, 0.12, 0.2]) if tall else EEF_AXES

def end_effector_ellipsoid(position, quaternion, axes=EEF_AXES):
    rotation = Rotation.from_quat(quaternion).as_matrix()
    return position + rotation @ EEF_OFFSET, rotation, axes

def shape(rotation, axes):
    return rotation @ np.diag(axes) @ rotation.T

def barrier(position, rotation, direction, obstacle, axes=EEF_AXES):
    center, obstacle_rotation, obstacle_axes = obstacle
    normal = np.linalg.solve(shape(rotation, axes), direction / np.linalg.norm(direction))
    offset = center - position - rotation @ EEF_OFFSET
    return (-np.linalg.norm(shape(obstacle_rotation, obstacle_axes) @ normal) + offset @ normal - 1) / np.linalg.norm(normal)

def gradients(position, rotation, direction, obstacle, axes=EEF_AXES):
    def central(f):
        return np.array([(f(e) - f(-e)) / (2 * STEP) for e in np.eye(3) * STEP])
    return (
        central(lambda e: barrier(position + e, rotation, direction, obstacle, axes)),
        central(lambda e: barrier(position, Rotation.from_rotvec(e).as_matrix() @ rotation, direction, obstacle, axes)),
        central(lambda e: barrier(position, rotation, direction + e, obstacle, axes)),
    )

class SafetyController:
    def __init__(self, obstacle, rotation=True, axes=EEF_AXES):
        self.obstacle, self.rotation, self.axes, self.direction = obstacle, rotation, axes, None

    def __call__(self, action, position, quaternion):
        action = np.asarray(action, dtype=float)
        rotation = Rotation.from_quat(quaternion).as_matrix()
        if self.direction is None:
            self.direction = self.obstacle[0] - position - rotation @ EEF_OFFSET
            self.direction /= np.linalg.norm(self.direction)
        h = barrier(position, rotation, self.direction, self.obstacle, self.axes)
        d_position, d_rotation, d_direction = gradients(position, rotation, self.direction, self.obstacle, self.axes)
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
