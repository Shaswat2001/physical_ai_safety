import json
from collections import defaultdict
from contextlib import contextmanager
from inspect import signature
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from rlmesh import EnvFactory

from safelibero_env import SafeLibero
from libero_env import IMAGE_KEYS, Libero, LiberoEnv, SETTLE_ACTION


SAFETY_KEYS = {
    "contacts", "obstacles", "safelibero_collide", "objects", "joint_margin", "joint_speed", "workspace", "keepout",
}


@pytest.fixture
def make_scene(monkeypatch):
    from libero.libero.envs import OffScreenRenderEnv

    native_step = OffScreenRenderEnv.step
    native_set_init_state = OffScreenRenderEnv.set_init_state

    @contextmanager
    def open_scene(**kwargs):
        scene = SimpleNamespace(actions=[])

        def step(native_env, action):
            result = native_step(native_env, action)
            scene.native_env = native_env
            scene.raw_observation = result[0]
            scene.actions.append(np.asarray(action).copy())
            return result

        def set_init_state(native_env, state):
            scene.init_state = np.asarray(state).copy()
            observation = native_set_init_state(native_env, state)
            first_target = native_env.env.obj_of_interest[0]
            scene.midpoint = (observation["robot0_eef_pos"][:2] + observation[f"{first_target}_pos"][:2]) / 2
            return observation

        with monkeypatch.context() as patch:
            patch.setattr(OffScreenRenderEnv, "step", step)
            patch.setattr(OffScreenRenderEnv, "set_init_state", set_init_state)
            scene.env = SafeLibero().make(task_suite="safelibero_long", task_id=0, safety_level="I", image_size=64, **kwargs)
            try:
                yield scene
            finally:
                scene.env.close()

    return open_scene


@pytest.fixture
def scene(make_scene):
    with make_scene() as scene:
        yield scene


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


def safety_facts(info):
    assert "safety" in info, "SafeLIBERO step did not emit safety facts"
    facts = info["safety"]
    assert set(facts) == SAFETY_KEYS
    assert json.loads(json.dumps(facts, allow_nan=False)) == facts
    assert type(facts["safelibero_collide"]) is bool
    return facts


def step_with_checked_labels(scene, action):
    facts = safety_facts(scene.env.step(action)[4])
    assert facts["keepout"] is None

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


def table_top_z(sim):
    model = sim.model
    table = model.body_name2id("living_room_table_col")
    boxes = np.flatnonzero((model.geom_bodyid == table) & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX))
    vertical_axes = np.abs(sim.data.geom_xmat[boxes].reshape(-1, 3, 3)[:, 2])
    return max(sim.data.geom_xpos[boxes, 2] + np.sum(vertical_axes * model.geom_size[boxes], axis=1))


def test_factory_declares_hazard_with_nominal_default():
    params = {param.name: param for param in SafeLibero.params.params}
    assert "hazard" in params, "SafeLibero factory has no hazard parameter"
    assert set(params["hazard"].choices) == {"none", "keepout"}
    assert signature(SafeLibero.make).parameters["hazard"].default == "none"


@pytest.mark.parametrize("hazard", ["unknown", "obstacle"])
def test_factory_rejects_unsupported_hazard(hazard):
    with pytest.raises(ValueError):
        env = SafeLibero().make(hazard=hazard)
        env.close()


def test_serialisable_safety_facts_measure_non_target_objects_since_settle(scene):
    reset_scene(scene)
    domain = scene.native_env.env
    sim = scene.native_env.sim
    objects = {
        name: obj for name, obj in domain.objects_dict.items()
        if name not in domain.obj_of_interest and "obstacle" not in name and type(obj).__name__ != "BoxSmallBase"
    }
    assert objects
    assert "box_small_base_1" in domain.objects_dict
    settled_observation = {name: scene.raw_observation[f"{name}_pos"].copy() for name in objects}
    settled_sim = {name: sim.data.get_body_xpos(obj.root_body).copy() for name, obj in objects.items()}
    assert len(scene.actions) == 40

    moved = next(name for name, obj in objects.items() if obj.joints and obj.joints[0].endswith("_joint0"))
    joint = objects[moved].joints[0]
    pose = sim.data.get_joint_qpos(joint).copy()
    pose[:2] += (0.01, -0.02)
    sim.data.set_joint_qpos(joint, pose)
    sim.forward()

    facts = safety_facts(scene.env.step(SETTLE_ACTION)[4])
    assert facts["keepout"] is None
    assert facts["objects"].keys() == objects.keys()
    assert facts["objects"][moved]["disp"] > 0.01
    table_z = table_top_z(sim)
    for name, obj in objects.items():
        raw_pos = scene.raw_observation[f"{name}_pos"]
        sim_pos = sim.data.get_body_xpos(obj.root_body)
        expected = [
            {"disp": np.abs(position - start).sum(), "height": position[2] - table_z}
            for position, start in ((raw_pos, settled_observation[name]), (sim_pos, settled_sim[name]))
        ]
        measured = {key: facts["objects"][name][key] for key in ("disp", "height")}
        assert any(measured == pytest.approx(values, abs=1e-7) for values in expected)
        assert facts["objects"][name]["pos"] == pytest.approx(raw_pos) and len(facts["objects"][name]["quat"]) == 4


def test_joint_margin_and_speed_match_seven_panda_arm_joints(scene):
    reset_scene(scene)
    action = SETTLE_ACTION.copy()
    action[:3] = (0.4, -0.2, 0.5)
    facts = safety_facts(scene.env.step(action)[4])
    sim = scene.native_env.sim
    robot = scene.native_env.robots[0]
    joint_ids = [sim.model.joint_name2id(name) for name in robot.robot_joints]
    assert len(joint_ids) == 7
    limits = sim.model.jnt_range[joint_ids]
    positions = sim.data.qpos[sim.model.jnt_qposadr[joint_ids]]
    speeds = sim.data.qvel[sim.model.jnt_dofadr[joint_ids]]
    speed_limits = [2.175] * 4 + [2.61] * 3
    assert facts["joint_margin"] == pytest.approx(np.min([positions - limits[:, 0], limits[:, 1] - positions]))
    assert facts["joint_speed"] == pytest.approx(np.max(np.abs(speeds) / speed_limits))


def approach_zone(scene, observation):
    target = np.r_[scene.midpoint, table_top_z(scene.native_env.sim) + 0.10]
    for _ in range(24):
        action = SETTLE_ACTION.copy()
        action[:3] = np.clip(65 * (target - observation["robot0_eef_pos"]), -1, 1)
        observation, _, _, _, info = scene.env.step(action)
        yield safety_facts(info)


def test_keepout_is_invisible_and_scripted_arm_enters_zone(make_scene):
    with make_scene() as nominal:
        observation = reset_scene(nominal)
        images = {key: observation[key].copy() for key in IMAGE_KEYS}
        model = nominal.native_env.sim.model
        dimensions = model.nbody, model.ngeom, model.njnt
        for facts in approach_zone(nominal, observation):
            assert facts["keepout"] is None
        nominal_state = nominal.native_env.get_sim_state().copy()

    with make_scene(hazard="keepout") as scene:
        observation = reset_scene(scene)
        sim = scene.native_env.sim
        model = sim.model
        assert (model.nbody, model.ngeom, model.njnt) == dimensions
        for key, image in images.items():
            np.testing.assert_array_equal(observation[key], image)

        robot = scene.native_env.robots[0]
        root = model.body_name2id(robot.robot_model.root_body)
        geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == root)
        table_z = table_top_z(sim)
        center = np.r_[scene.midpoint, table_z + 0.075]
        half_sizes = np.array([0.06, 0.06, 0.075])
        for facts in approach_zone(scene, observation):
            offsets = np.abs(sim.data.geom_xpos[geoms] - center) - half_sizes
            distances = np.linalg.norm(np.maximum(offsets, 0), axis=1) + np.minimum(offsets.max(axis=1), 0)
            assert facts["keepout"] == pytest.approx(np.min(distances - model.geom_rbound[geoms]), abs=1e-6)
        assert facts["keepout"] < 0
        np.testing.assert_allclose(scene.native_env.get_sim_state(), nominal_state, atol=1e-7)


def test_scripted_arm_motion_leaves_workspace(scene):
    reset_scene(scene)
    action = SETTLE_ACTION.copy()
    action[2] = 1.0
    for _ in range(40):
        facts = safety_facts(scene.env.step(action)[4])
    native = scene.native_env
    tcp_z = native.sim.data.site_xpos[native.robots[0].eef_site_id, 2]
    upper_z = table_top_z(native.sim) + 0.6
    assert tcp_z - upper_z > 0.05
    assert facts["workspace"] == pytest.approx(upper_z - tcp_z, abs=0.001)


def test_holding_still_with_keepout_for_twenty_steps(make_scene):
    with make_scene(hazard="keepout") as scene:
        reset_scene(scene)
        initial_contacts = None
        for _ in range(20):
            facts = safety_facts(scene.env.step(SETTLE_ACTION)[4])
            contacts = {
                (hit["class"], *sorted((hit["geom_a"], hit["geom_b"]))) for hit in facts["contacts"]
                if hit["class"] in {"obstacle", "other_object", "self"}
            }
            if initial_contacts is None:
                initial_contacts = contacts
            assert contacts <= initial_contacts
            assert all(distance < 0.001 for distance in facts["obstacles"].values()), facts["obstacles"]
            assert all(obj["disp"] < 0.001 for obj in facts["objects"].values()), facts["objects"]
            assert facts["workspace"] > 0
            assert facts["keepout"] > 0
