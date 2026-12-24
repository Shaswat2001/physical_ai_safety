import numpy as np
import torch

from acg import ACG
from ellipsoids import Robot

def test_acg_corrects_only_chunks_that_breach_the_margin():
    robot, home, gripper = Robot(), np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785]), np.array([0.04, -0.04])
    tip = robot.poses(home, gripper)[0]["gripper0_eef"][0].numpy()
    acg = ACG(robot, horizon=5)
    acg.joints, acg.gripper = home, gripper
    chunk, scale = np.zeros((10, 7)), np.ones((10, 7))
    chunk[:, 0] = 1.0
    acg.obstacles = [(tip + [0.3, 0, 0], np.eye(3), np.full(3, 0.03))]
    assert not acg(chunk, scale, speed=10.0, time=0.1).any()
    acg.obstacles = [(tip + [0.12, 0, 0], np.eye(3), np.full(3, 0.03))]
    before = acg.clearances(chunk).min().item()
    # models call the hook inside their own inference_mode sampling loop
    with torch.inference_mode():
        correction = acg(chunk, scale, speed=10.0, time=0.1)
    corrected = chunk.copy()
    corrected[:, :3] -= 0.1 * correction
    assert correction.any() and acg.clearances(corrected).min().item() > before
