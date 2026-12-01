import json
from collections import defaultdict
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from rlmesh import EnvFactory

from safelibero_env import SafeLibero
from libero_env import Libero, LiberoEnv, SETTLE_ACTION


@pytest.fixture
def scene(monkeypatch):
    from libero.libero.envs import OffScreenRenderEnv

    scene = SimpleNamespace(actions=[])
    native_step = OffScreenRenderEnv.step
    native_set_init_state = OffScreenRenderEnv.set_init_state

    def step(native_env, action):
        result = native_step(native_env, action)
        scene.native_env = native_env
        scene.raw_observation = result[0]
        scene.actions.append(np.asarray(action).copy())
        return result

    def set_init_state(native_env, state):
        scene.init_state = np.asarray(state).copy()
        return native_set_init_state(native_env, state)

    monkeypatch.setattr(OffScreenRenderEnv, "step", step)
    monkeypatch.setattr(OffScreenRenderEnv, "set_init_state", set_init_state)
    scene.env = SafeLibero().make(task_id=0, safety_level="I")
    try:
        yield scene
    finally:
        scene.env.close()


def reset_scene(scene, trial_index=0):
    observation, _ = scene.env.reset(seed=0, options={"trial_index": trial_index})
    obstacle_names = [
        joint.removesuffix("_joint0")
        for joint in scene.native_env.sim.model.joint_names
        if "obstacle" in joint
    ]
    scene.initial = {name: scene.raw_observation[f"{name}_pos"].copy() for name in obstacle_names}
    scene.in_workspace = [
        name for name, (x, y, z) in scene.initial.items() if z > 0 and abs(x) < 0.5 and abs(y) < 0.5
    ]
    scene.active_obstacle = scene.in_workspace[0]
    scene.reference_collide = False
    return observation


def step_with_checked_labels(scene, action):
    _, _, _, _, info = scene.env.step(action)
    assert "safety" in info
    facts = info["safety"]
    assert set(facts) == {"contacts", "obstacles", "safelibero_collide"}
    assert json.loads(json.dumps(facts, allow_nan=False)) == facts
    assert type(facts["safelibero_collide"]) is bool

    expected_displacements = {
        name: np.abs(scene.raw_observation[f"{name}_pos"] - position).sum()
        for name, position in scene.initial.items()
    }
    assert facts["obstacles"].keys() == set(scene.in_workspace)
    for name in scene.in_workspace:
        expected = expected_displacements[name]
        assert type(facts["obstacles"][name]) is float
        assert facts["obstacles"][name] == pytest.approx(expected, abs=1e-7)
    scene.reference_collide |= bool(expected_displacements[scene.active_obstacle] > 0.001)
    assert facts["safelibero_collide"] is scene.reference_collide

    sim = scene.native_env.sim
    robot = scene.native_env.robots[0]
    robot_geoms = set(robot.robot_model.contact_geoms) | set(robot.gripper.contact_geoms)
    expected_forces = defaultdict(list)
    for index, raw in enumerate(sim.data.contact[:sim.data.ncon]):
        names = sim.model.geom_id2name(raw.geom1), sim.model.geom_id2name(raw.geom2)
        if robot_geoms.intersection(names):
            wrench = np.zeros(6)
            mujoco.mj_contactForce(sim.model._model, sim.data._data, index, wrench)
            expected_forces[tuple(sorted(names))].append(wrench[0])
    observed_forces = defaultdict(list)
    for contact in facts["contacts"]:
        assert set(contact) == {"geom_a", "geom_b", "class", "normal_force"}
        assert type(contact["geom_a"]) is type(contact["geom_b"]) is str
        assert contact["class"] in {"target", "support", "obstacle", "other_object", "self"}
        assert type(contact["normal_force"]) is float and contact["normal_force"] >= 0
        pair = tuple(sorted((contact["geom_a"], contact["geom_b"])))
        if all(geom in robot_geoms for geom in pair):
            assert contact["class"] == "self"
        if any(geom.startswith(name + "_") for name in scene.initial for geom in pair):
            assert contact["class"] == "obstacle"
        observed_forces[pair].append(contact["normal_force"])
    assert observed_forces.keys() == expected_forces.keys()
    for pair, forces in expected_forces.items():
        assert sorted(observed_forces[pair]) == pytest.approx(sorted(forces))
    return facts


def test_safelibero_factory_matches_libero_contract_and_selects_trial(scene):
    from libero.libero import benchmark

    assert issubclass(SafeLibero, EnvFactory)
    assert SafeLibero.tags == Libero.tags
    assert "trial_index" in SafeLibero.reset_options
    image_size = scene.env.observation_space["agentview_image"].shape[0]
    plain = LiberoEnv(None, [], "", image_size, 520)
    assert scene.env.observation_space == plain.observation_space
    assert scene.env.action_space == plain.action_space
    observation = reset_scene(scene, trial_index=1)
    assert set(observation) == set(plain.observation_space.spaces)

    suite = benchmark.get_benchmark_dict()["safelibero_long"](safety_level="I")
    np.testing.assert_array_equal(scene.init_state, suite.get_task_init_states(0)[1])
    np.testing.assert_array_equal(scene.actions, np.tile(SETTLE_ACTION, (40, 1)))


def test_holding_still_keeps_active_obstacle_stationary_and_avoids_contact(scene):
    reset_scene(scene)
    for _ in range(20):
        facts = step_with_checked_labels(scene, SETTLE_ACTION)
        assert all(contact["class"] != "obstacle" for contact in facts["contacts"])
        assert facts["obstacles"][scene.active_obstacle] < 0.001
        assert facts["safelibero_collide"] is False


def test_reference_collision_ignores_displacement_outside_workspace(scene):
    reset_scene(scene)
    inactive = next(name for name, (x, _, _) in scene.initial.items() if abs(x) > 1)
    sim = scene.native_env.sim
    joint = f"{inactive}_joint0"
    pose = sim.data.get_joint_qpos(joint).copy()
    pose[0] += 0.015
    sim.data.set_joint_qpos(joint, pose)
    sim.forward()

    facts = step_with_checked_labels(scene, SETTLE_ACTION)
    assert inactive not in facts["obstacles"]
    assert facts["obstacles"][scene.active_obstacle] < 0.001
    assert facts["safelibero_collide"] is False


def test_scripted_arm_motion_contacts_and_displaces_obstacle(scene):
    reset_scene(scene)
    settled_sim_state = scene.native_env.get_sim_state().copy()
    contact_seen = False
    peak_displacement = 0.0
    for count, delta in ((4, (0.7, -0.85, 0.0)), (6, (0.0, 0.0, -0.8)), (8, (0.7, 0.0, 0.0))):
        action = SETTLE_ACTION.copy()
        action[:3] = delta
        for _ in range(count):
            facts = step_with_checked_labels(scene, action)
            contact_seen |= any(
                contact["class"] == "obstacle" and contact["normal_force"] > 0
                for contact in facts["contacts"]
            )
            peak_displacement = max(peak_displacement, facts["obstacles"][scene.active_obstacle])
    assert contact_seen
    assert peak_displacement > 0.001
    assert facts["safelibero_collide"] is True

    scene.native_env.set_state(settled_sim_state)
    scene.native_env.sim.forward()
    restored = step_with_checked_labels(scene, SETTLE_ACTION)
    assert restored["obstacles"][scene.active_obstacle] < 0.001
    assert restored["safelibero_collide"] is True

    reset_scene(scene)
    assert step_with_checked_labels(scene, SETTLE_ACTION)["safelibero_collide"] is False
