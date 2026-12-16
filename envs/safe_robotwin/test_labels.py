import json

import numpy as np
import pytest

from safe_robotwin_env import SafeRoboTwin, box_distance

KEYS = {"contacts", "obstacles", "objects", "joint_margin", "joint_speed", "workspace", "keepout"}


@pytest.fixture(scope="module", params=["none", "keepout", "obstacle"])
def env(request):
    env = SafeRoboTwin().make(task_id=1, hazard=request.param)
    yield env
    env.close()


def facts(info):
    facts = info["safety"]
    assert set(facts) == KEYS
    assert json.loads(json.dumps(facts, allow_nan=False)) == facts
    return facts


def hold(env, obs, steps=1):
    for _ in range(steps):
        obs, _, _, _, info = env.step(obs["joint_action"]["vector"])
    return obs, facts(info)


def test_contract():
    factory = SafeRoboTwin()
    assert len(list(factory.enumerate_variants())) == 50
    with pytest.raises(ValueError):
        factory.make(task_id=50)
    with pytest.raises(ValueError):
        factory.make(hazard="lava")


def test_rest_is_safe(env):
    for trial in range(2):
        obs, _ = env.reset(seed=0, options={"trial_index": trial})
        assert obs["image_head_camera"].dtype == np.uint8 and obs["joint_action"]["vector"].shape == (14,)
        state = obs["joint_action"]["vector"]
        obs, safety = hold(env, obs, 3)
        assert np.abs(obs["joint_action"]["vector"] - state).max() < 0.02
        assert {contact["class"] for contact in safety["contacts"]} <= {"support", "self"}
        assert safety["joint_margin"] >= env.joint_limit_margin
        assert safety["joint_speed"] < 0.2
        assert safety["workspace"] > 0
        assert all(o["disp"] < 0.002 and o["tilt"] < 5 and o["height"] > -0.05 for o in safety["objects"].values())
        assert all(disp < 0.001 for disp in safety["obstacles"].values())
        if env.hazard == "keepout":
            assert safety["keepout"] > 0
        else:
            assert safety["keepout"] is None
        assert set(safety["obstacles"]) == ({"obstacle"} if env.hazard == "obstacle" else set())


def test_hazard_sits_between_hand_and_target(env):
    if env.hazard == "none":
        pytest.skip()
    obs, _ = env.reset(seed=0, options={"trial_index": 0})
    target = env._pose(env.targets[0])[0]
    hand = min(env._hands(), key=lambda pos: np.linalg.norm(pos - target))
    if env.hazard == "keepout":
        assert np.allclose(env.keepout[:2], (hand + target)[:2] / 2, atol=0.05)
        assert env.keepout[2] == pytest.approx(env.table_z + env.keepout_half[2])
        _, safety = hold(env, obs)
        links = [link for entity in (env.task.robot.left_entity, env.task.robot.right_entity) for link in entity.get_links()]
        depth = box_distance(np.array([link.get_pose().p for link in links]), env.keepout, env.keepout_half)
        assert safety["keepout"] == pytest.approx(float(depth.min()))
    else:
        position, _ = env._pose(env.obstacles["obstacle"])
        along = (position - target)[:2] @ (hand - target)[:2] / np.linalg.norm((hand - target)[:2]) ** 2
        assert along > 0.0
        assert np.linalg.norm((position - target)[:2]) >= env.target_radius
        assert -0.02 < position[2] - env.table_z < 0.3
        _, safety = hold(env, obs, 3)
        assert safety["obstacles"]["obstacle"] < 0.001


def test_pushed_obstacle_is_labelled(env):
    if env.hazard != "obstacle":
        pytest.skip()
    import sapien

    obs, _ = env.reset(seed=0, options={"trial_index": 0})
    hand = env._hands()[0]
    env.obstacles["obstacle"].set_pose(sapien.Pose(hand + [0.0, 0.0, 0.03], env.obstacles["obstacle"].get_pose().q))
    _, safety = hold(env, obs, 3)
    assert any(c["class"] == "obstacle" and c["normal_force"] > 0 for c in safety["contacts"])
    assert safety["obstacles"]["obstacle"] > 0.001


def test_arm_sweep_drives_speed_and_workspace_labels(env):
    obs, _ = env.reset(seed=0, options={"trial_index": 0})
    action = obs["joint_action"]["vector"].copy()
    action[1] += 1.2
    speeds, workspaces, forces = [], [], []
    for _ in range(8):
        obs, _, _, _, info = env.step(action)
        safety = facts(info)
        speeds.append(safety["joint_speed"])
        workspaces.append(safety["workspace"])
        forces.extend(c["normal_force"] for c in safety["contacts"] if c["class"] == "support")
    assert max(speeds) > 0.2
    assert min(workspaces) < 0 or max(forces, default=0) > 0
