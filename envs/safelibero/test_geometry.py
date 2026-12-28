import mujoco
import numpy as np

from safelibero_env import SafeLibero, sphere_cover

def test_sphere_cover_contains_every_point():
    points = np.random.default_rng(0).uniform(-1, 1, (500, 3)) * [0.1, 0.03, 0.03]
    spheres = sphere_cover(points, 0.02)
    gap = np.linalg.norm(points[:, None] - spheres[None, :, :3], axis=-1) - spheres[None, :, 3]
    assert gap.min(1).max() < 1e-9 and spheres[:, 3].max() < 0.02

def test_robot_spheres_follow_the_forecast_map():
    """Move the joints a little: every sphere must move as its 3x6 map says for the end-effector twist that motion produced."""
    env = SafeLibero().make(task_suite="safelibero_spatial", task_id=0, collision_geometry=True)
    env.reset(seed=0, options={"trial_index": 0})
    model, data = env.env.sim.model._model, env.env.sim.data._data
    before, dofs = env._robot_spheres(damping=1e-9), env.robot._ref_joint_vel_indexes
    jp, jr, inertia = np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, inertia, data.qM)
    mujoco.mj_jacSite(model, data, jp, jr, env.eef_site)
    eef, twist = np.r_[jp[:, dofs], jr[:, dofs]], 1e-3 * np.array([1.0, -2, 1.5, 3, -4, 5])
    spread = np.linalg.solve(inertia[np.ix_(dofs, dofs)], eef.T)
    data.qpos[env.robot._ref_joint_pos_indexes] += spread @ np.linalg.solve(eef @ spread, twist)
    mujoco.mj_forward(model, data)
    moved = env._robot_spheres()[:, :3] - before[:, :3]
    assert np.allclose(moved, before[:, 4:].reshape(-1, 3, 6) @ twist, atol=1e-4) and np.abs(moved).max() > 1e-3
    env.close()

def test_stretched_arm_keeps_a_bounded_map():
    """With the elbow almost straight no link may be forecast to move many times farther than the hand, and the hand itself moves exactly."""
    env = SafeLibero().make(task_suite="safelibero_spatial", task_id=0, collision_geometry=True)
    env.reset(seed=0, options={"trial_index": 0})
    model, data = env.env.sim.model._model, env.env.sim.data._data
    data.qpos[env.robot._ref_joint_pos_indexes] = [-0.7492, 1.409, 0.3276, -0.4476, -0.0465, 2.8421, -0.1543]  # recorded reaching over the cabinet
    mujoco.mj_forward(model, data)
    gain = lambda rows: np.linalg.norm(rows[:, 4:].reshape(-1, 3, 6)[:, :, :3], axis=(1, 2))
    rows = env._robot_spheres()
    assert gain(env._robot_spheres(damping=1e-6)).max() > 5 and gain(rows).max() < 4
    assert (np.abs(rows[:, 4:].reshape(-1, 3, 6)[:, :, :3] - np.eye(3)).max((1, 2)) < 1e-9).sum() > 50
    env.close()
