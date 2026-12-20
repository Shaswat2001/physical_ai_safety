import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ellipsoids import Robot, clearance

def test_calibrated_robot_places_link_ellipsoids_in_world_frame():
    robot, rng = Robot(), np.random.default_rng(0)
    joints, gripper = rng.uniform(-1, 1, 7), np.array([0.03, -0.03])
    robot.base = (torch.tensor([-0.5, 0.1, 0.9], dtype=torch.float64), torch.as_tensor(Rotation.from_euler("z", 0.7).as_matrix()))
    truth = robot.ellipsoids(joints, gripper)
    pose, _ = robot.poses(joints, gripper)
    observation = {"robot0_joint_pos": joints, "robot0_gripper_qpos": gripper, "robot0_eef_pos": pose["gripper0_eef"][0].numpy(), "robot0_eef_quat": Rotation.from_matrix(pose["robot0_right_hand"][1].numpy()).as_quat()}
    robot.calibrate(observation)
    for name, (center, rotation, axes) in robot.ellipsoids(joints, gripper).items():
        np.testing.assert_allclose(center, truth[name][0], atol=1e-9)
        np.testing.assert_allclose(rotation, truth[name][1], atol=1e-9)
    assert len(truth) == 10

def test_predicted_end_effector_follows_translation_actions():
    robot, home, gripper = Robot(), np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785]), np.array([0.04, -0.04])
    chunk = np.zeros((10, 7))
    chunk[:, 0] = 1.0
    joints, _, _ = robot.predict(home, gripper, chunk)
    start, end = robot.poses(home, gripper)[0]["gripper0_eef"][0], robot.poses(joints[-1], gripper)[0]["gripper0_eef"][0]
    np.testing.assert_allclose((end - start).numpy(), [0.13, 0, 0], atol=0.005)

def test_clearance_is_gap_between_surfaces():
    eye = np.eye(3)
    gap = clearance(torch.zeros(1, 1, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)[None, None], torch.full((1, 3), 0.1, dtype=torch.float64), [(np.array([0.3, 0, 0]), eye, np.full(3, 0.05))], samples=512)
    np.testing.assert_allclose(gap.numpy(), [[0.15]], atol=0.005)

def test_carried_object_moves_rigidly_with_the_gripper():
    robot, home, gripper = Robot(), np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785]), np.array([0.02, -0.02])
    tip = robot.poses(home, gripper)[0]["gripper0_eef"][0].numpy()
    robot.attach(home, gripper, (tip, np.eye(3), np.array([0.03, 0.03, 0.05])))
    chunk = np.zeros((10, 7))
    chunk[:, 2] = 1.0
    joints, centers, _ = robot.predict(home, gripper, chunk)
    eef = robot.poses(joints[-1], gripper)[0]["gripper0_eef"][0]
    np.testing.assert_allclose(centers[-1, -1].numpy(), eef.numpy(), atol=1e-9)
    assert centers.shape[1] == len(robot.axes) == 11
