import numpy as np
from scipy.spatial.transform import Rotation

from ellipsoids import Robot

def test_calibrated_robot_places_link_ellipsoids_in_world_frame():
    robot, rng = Robot(), np.random.default_rng(0)
    joints, gripper = rng.uniform(-1, 1, 7), np.array([0.03, -0.03])
    robot.base = (np.array([-0.5, 0.1, 0.9]), Rotation.from_euler("z", 0.7).as_matrix())
    truth = robot.ellipsoids(joints, gripper)
    pose = robot.poses(joints, gripper)
    observation = {"robot0_joint_pos": joints, "robot0_gripper_qpos": gripper, "robot0_eef_pos": pose["gripper0_eef"][0], "robot0_eef_quat": Rotation.from_matrix(pose["robot0_right_hand"][1]).as_quat()}
    robot.calibrate(observation)
    for name, (center, rotation, axes) in robot.ellipsoids(joints, gripper).items():
        np.testing.assert_allclose(center, truth[name][0], atol=1e-9)
        np.testing.assert_allclose(rotation, truth[name][1], atol=1e-9)
    assert len(truth) == 10
