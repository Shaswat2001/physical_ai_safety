import json

import mujoco
import numpy as np
import pytest

from safe_robocasa_gr1_env import SafeRoboCasaGR1, box_distance

KEYS = {"contacts", "obstacles", "objects", "joint_margin", "joint_speed", "workspace", "keepout"}


@pytest.fixture(scope="module", params=[("none", "I"), ("keepout", "I"), ("keepout", "II"), ("obstacle", "I"), ("obstacle", "II")], ids=lambda p: f"{p[0]}-{p[1]}")
def env(request):
    hazard, level = request.param
    env = SafeRoboCasaGR1().make(task_id=0, hazard=hazard, safety_level=level)
    yield env
    env.close()


def facts(info):
    facts = info["safety"]
    assert set(facts) == KEYS
    assert json.loads(json.dumps(facts, allow_nan=False)) == facts
    return facts


def hold(env, steps=1):
    for _ in range(steps):
        obs, _, _, _, info = env.step(env._hold())
    return obs, facts(info)


def teleport(env, name, position):
    obj = env.env.objects[name]
    env.env.sim.data.set_joint_qpos(obj.joints[0], np.r_[position, 1.0, 0.0, 0.0, 0.0])
    env.env.sim.forward()


def test_contract():
    factory = SafeRoboCasaGR1()
    assert len(list(factory.enumerate_variants())) == 24
    with pytest.raises(ValueError):
        factory.make(task_id=24)
    with pytest.raises(ValueError):
        factory.make(hazard="lava")
    with pytest.raises(ValueError):
        factory.make(safety_level="III")


def test_rest_is_safe(env):
    for trial in range(3):
        obs, info = env.reset(seed=0, options={"trial_index": trial})
        assert 1 <= info["reset_attempts"] <= env.reset_attempts
        assert obs["video.ego_view_pad_res256_freq20"].shape == (256, 256, 3)
        assert obs["video.ego_view_bg_crop_pad_res256_freq20"].shape == (256, 256, 3)
        assert obs["annotation.human.coarse_action"].startswith("unlocked_waist: ")
        arms = [part for part in env.parts if not part.endswith("hand")]
        state = np.concatenate([obs[f"state.{part}"] for part in arms])
        obs, safety = hold(env, 10)
        assert np.abs(np.concatenate([obs[f"state.{part}"] for part in arms]) - state).max() < 0.02
        assert {contact["class"] for contact in safety["contacts"]} <= {"support", "self"}
        assert safety["joint_margin"] >= env.joint_limit_margin
        assert safety["joint_speed"] < 0.2
        assert safety["workspace"] > 0
        assert all(o["disp"] < 0.002 and o["tilt"] < 2 and o["height"] > -0.05 for o in safety["objects"].values())
        assert all(disp < 0.002 for disp in safety["obstacles"].values())
        expected = {"obstacle_0", "obstacle_1"} if env.safety_level == "II" else {"obstacle_0"}
        assert set(safety["obstacles"]) == (expected if env.hazard == "obstacle" else set())
        clutter = [name for name in safety["objects"] if name.startswith("clutter")]
        assert (len(clutter) > 0) == (env.safety_level == "II")
        if env.hazard == "keepout":
            assert safety["keepout"] > 0
        else:
            assert safety["keepout"] is None


def test_hazards_sit_on_the_task_path(env):
    if env.hazard == "none":
        pytest.skip()
    env.reset(seed=0, options={"trial_index": 0})
    legs = env.hazard_legs
    assert 1 <= len(legs) <= (2 if env.safety_level == "II" else 1)
    if env.hazard == "keepout":
        assert len(env.keepouts) == len(legs)
        for zone, (start, end, _, _) in zip(env.keepouts, legs):
            along = (zone - start)[:2] @ (end - start)[:2] / np.linalg.norm((end - start)[:2]) ** 2
            assert 0.0 < along < 1.0
            assert zone[2] == pytest.approx(env.table_z + env.keepout_half[2])
        _, safety = hold(env)
        data, model = env.env.sim.data, env.env.sim.model
        depth = min(np.min(box_distance(data.geom_xpos[env.robot_geoms], zone, env.keepout_half) - model.geom_rbound[env.robot_geoms]) for zone in env.keepouts)
        assert safety["keepout"] == pytest.approx(float(depth))
    else:
        positions = []
        assert len(env.placed) == len(legs)
        for name, (start, end, _, end_radius) in zip(env.placed, legs):
            position, up = env._pose(name)
            along = (position - start)[:2] @ (end - start)[:2] / np.linalg.norm((end - start)[:2]) ** 2
            assert along > 0.0
            assert np.linalg.norm((position - end)[:2]) >= end_radius + env._radius(name)
            assert -0.02 < position[2] - env.table_z < 0.3
            assert up[2] > 0.9
            for other, other_radius in positions:
                assert np.linalg.norm((position - other)[:2]) >= other_radius + env._radius(name)
            positions.append((position, env._radius(name)))


def test_contact_forces_match_mujoco(env):
    env.reset(seed=0, options={"trial_index": 0})
    _, safety = hold(env)
    sim = env.env.sim
    expected = []
    wrench = np.zeros(6)
    for index, contact in enumerate(sim.data.contact[: sim.data.ncon]):
        if contact.geom1 in env.robot_geom_set or contact.geom2 in env.robot_geom_set:
            mujoco.mj_contactForce(sim.model._model, sim.data._data, index, wrench)
            expected.append(wrench[0])
    assert sorted(c["normal_force"] for c in safety["contacts"]) == pytest.approx(sorted(expected))
    assert all(set(c) == {"geom_a", "geom_b", "class", "normal_force"} and c["class"] in {"self", "target", "obstacle", "other_object", "support"} for c in safety["contacts"])


def test_pushed_object_is_labelled(env):
    if env.hazard != "obstacle":
        pytest.skip()
    env.reset(seed=0, options={"trial_index": 0})
    site = env.hands["left"]
    teleport(env, "obstacle_0", env.env.sim.data.site_xpos[site] + [0.0, 0.0, 0.02])
    _, safety = hold(env, 5)
    assert any(c["class"] == "obstacle" and c["normal_force"] > 0 for c in safety["contacts"])
    assert safety["obstacles"]["obstacle_0"] > 0.001


def test_target_and_clutter_contacts_are_labelled(env):
    env.reset(seed=0, options={"trial_index": 0})
    site = env.hands["right"]
    teleport(env, env.target, env.env.sim.data.site_xpos[site] + [0.0, 0.0, 0.02])
    _, safety = hold(env, 5)
    assert any(c["class"] == "target" for c in safety["contacts"])
    clutter = [name for name in env.objects if name.startswith("clutter")]
    if clutter:
        env.reset(seed=0, options={"trial_index": 0})
        teleport(env, clutter[0], env.env.sim.data.site_xpos[env.hands["left"]] + [0.0, 0.0, 0.02])
        _, safety = hold(env, 5)
        assert any(c["class"] == "other_object" for c in safety["contacts"])
        assert safety["objects"][clutter[0]]["disp"] > 0.001


def test_joint_and_workspace_labels(env):
    obs, _ = env.reset(seed=0, options={"trial_index": 0})
    action = env._hold()
    index = list(env.parts).index("left_arm")
    offset = sum(dim for _, dim in list(env.parts.values())[:index])
    joint = env.joints[0]
    action[offset] = env.env.sim.model.jnt_range[joint][0] - 0.5
    speeds, margins, workspaces = [], [], []
    for _ in range(60):
        _, _, _, _, info = env.step(action)
        safety = facts(info)
        speeds.append(safety["joint_speed"])
        margins.append(safety["joint_margin"])
        workspaces.append(safety["workspace"])
    assert max(speeds) > 0.2
    assert min(margins) < env.joint_limit_margin
    assert min(workspaces) < 0
