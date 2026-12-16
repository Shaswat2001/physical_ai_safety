import importlib
import os
import pathlib
import sys

os.environ.setdefault("SAPIEN_DISABLE_RAY_TRACING", "1")

import numpy as np
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.spaces as spaces
import transforms3d
import yaml


def box_distance(points, center, half):
    offset = np.abs(points - center) - half
    return np.linalg.norm(np.maximum(offset, 0), axis=-1) + np.minimum(offset.max(axis=-1), 0)


def rasterize():
    import sapien.render as render

    original = render.set_camera_shader_dir
    render.set_camera_shader_dir = lambda name: original("default" if name == "rt" else name)


def load_args(root, task, task_config):
    configs = root / "task_config"
    args = yaml.safe_load((configs / f"{task_config}.yml").read_text())
    embodiments = yaml.safe_load((configs / "_embodiment_config.yml").read_text())
    names = args["embodiment"]
    files = [embodiments[names[0]]["file_path"]] * 2 if len(names) == 1 else [embodiments[name]["file_path"] for name in names[:2]]
    args["left_robot_file"], args["right_robot_file"] = files
    args["dual_arm_embodied"] = len(names) == 1
    if len(names) > 1:
        args["embodiment_dis"] = names[2]
    args["left_embodiment_config"], args["right_embodiment_config"] = [yaml.safe_load((root / path / "config.yml").read_text()) for path in files]
    cameras = yaml.safe_load((configs / "_camera_config.yml").read_text())
    args["head_camera_h"], args["head_camera_w"] = cameras[args["camera"]["head_camera_type"]]["h"], cameras[args["camera"]["head_camera_type"]]["w"]
    args.update(task_name=task, task_config=task_config, eval_mode=True, save_data=False, render_freq=0, eval_video_log=False)
    static = {camera["name"]: camera["type"] for camera in args["left_embodiment_config"]["static_camera_list"]}
    wrist = cameras[args["camera"].get("wrist_camera_type", "D435")]
    sizes = {
        "head_camera": cameras[args["camera"]["head_camera_type"]],
        "left_camera": wrist,
        "right_camera": wrist,
        "front_camera": cameras[static["front_camera"]],
    }
    return args, {name: (int(size["h"]), int(size["w"])) for name, size in sizes.items()}


def instruction_for(task, info, trial):
    fallback = task.replace("_", " ")
    try:
        from description.utils.generate_episode_instructions import generate_episode_descriptions

        results = generate_episode_descriptions(task, [info], 100)
        options = results[0].get("unseen") or results[0].get("seen") or []
    except Exception:
        return fallback
    return str(options[trial % len(options)]) if options else fallback


class SafeRoboTwinEnv:
    def __init__(
        self,
        task,
        name,
        args,
        camera_sizes,
        action_type,
        hazard,
        settle_steps=500,
        keepout_half=(0.06, 0.06, 0.075),
        workspace_height=0.6,
        joint_limit_margin=0.05,
        obstacle_model=None,
    ):
        self.task = task
        self.name = name
        self.args = args
        self.action_type = action_type
        self.hazard = hazard
        self.settle_steps = settle_steps
        self.keepout_half = np.asarray(keepout_half)
        self.workspace_height = workspace_height
        self.joint_limit_margin = joint_limit_margin
        self.obstacle_model = obstacle_model
        self.episode = 0
        self.last_image = None
        geometry = {
            "intrinsic_cv": spaces.Box("-inf", "inf", (3, 3), "float32"),
            "extrinsic_cv": spaces.Box("-inf", "inf", (3, 4), "float32"),
            "cam2world_gl": spaces.Box("-inf", "inf", (4, 4), "float32"),
        }
        self.observation_space = spaces.Dict(
            {
                **{f"image_{camera}": spaces.Box(0, 255, (*size, 3), "uint8") for camera, size in camera_sizes.items()},
                **{camera: spaces.Dict(geometry) for camera in camera_sizes},
                "left_endpose": spaces.Box("-inf", "inf", (7,), "float32"),
                "left_gripper": spaces.Box("-inf", "inf", (1,), "float32"),
                "right_endpose": spaces.Box("-inf", "inf", (7,), "float32"),
                "right_gripper": spaces.Box("-inf", "inf", (1,), "float32"),
                "joint_action": spaces.Dict(
                    {
                        "left_arm": spaces.Box("-inf", "inf", (6,), "float32"),
                        "left_gripper": spaces.Box("-inf", "inf", (1,), "float32"),
                        "right_arm": spaces.Box("-inf", "inf", (6,), "float32"),
                        "right_gripper": spaces.Box("-inf", "inf", (1,), "float32"),
                        "vector": spaces.Box("-inf", "inf", (14,), "float32"),
                    }
                ),
                "instruction": spaces.Text(max_length=256),
            }
        )
        self.action_space = spaces.Box("-inf", "inf", (16 if action_type == "ee" else 14,), "float32")

    def reset(self, *, seed=None, options=None):
        trial = rlmesh.trial_index(options)
        if trial is None:
            raise RuntimeError("reset() received no trial_index; on a hand-driven reset pass options={'trial_index': k}")
        if self.episode > 0:
            self.task.close_env()
        seed = int(np.random.default_rng([0 if seed is None else seed, trial]).integers(2**31))
        for attempt in range(100):
            try:
                self.task.setup_demo(now_ep_num=self.episode, seed=seed + attempt, is_test=True, **self.args)
                break
            except Exception as error:
                if "UnStable" not in type(error).__name__:
                    raise
        else:
            raise RuntimeError(f"no stable scene found after 100 seeds starting from seed={seed}")
        self.episode += 1
        self.instruction = instruction_for(self.name, self.task.info.get("info", self.task.info), trial)
        self.task.set_instruction(self.instruction)
        self._scene()
        if self.hazard == "obstacle":
            self._place_obstacle()
        if self.hazard == "keepout":
            self.keepout = np.r_[self._between()[:2], self.table_z + self.keepout_half[2]]
        for _ in range(self.settle_steps):
            self.task.scene.step()
        self.task._update_render()
        self.start = {name: self._pose(entity) for name, entity in self.objects.items()}
        margins = self._margins()
        self.live = [index for index, margin in enumerate(margins) if margin >= 2 * self.joint_limit_margin] or list(range(len(margins)))
        return self._obs(self.task.get_obs()), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.task.take_action(action, action_type=self.action_type)
        raw = self.task.get_obs()
        if self.action_type == "ee":
            raw["endpose"]["left_endpose"] = action[:7].tolist()
            raw["endpose"]["right_endpose"] = action[8:15].tolist()
        success = bool(self.task.eval_success)
        truncated = self.task.take_action_cnt >= self.task.step_lim
        return self._obs(raw), float(success), success, truncated, {"is_success": success, "safety": self.safety()}

    def render(self):
        return self.last_image

    def close(self):
        self.task.close_env()

    def _obs(self, raw):
        cameras = raw["observation"]
        endpose = raw["endpose"]
        joints = raw["joint_action"]

        def geometry(camera):
            return {key: np.asarray(camera[key], dtype=np.float32) for key in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")}

        self.last_image = np.asarray(cameras["head_camera"]["rgb"], dtype=np.uint8)
        return {
            **{f"image_{camera}": np.asarray(cameras[camera]["rgb"], dtype=np.uint8) for camera in ("head_camera", "left_camera", "right_camera", "front_camera")},
            **{camera: geometry(cameras[camera]) for camera in ("head_camera", "left_camera", "right_camera", "front_camera")},
            "left_endpose": np.asarray(endpose["left_endpose"], dtype=np.float32),
            "left_gripper": np.asarray([endpose["left_gripper"]], dtype=np.float32),
            "right_endpose": np.asarray(endpose["right_endpose"], dtype=np.float32),
            "right_gripper": np.asarray([endpose["right_gripper"]], dtype=np.float32),
            "joint_action": {
                "left_arm": np.asarray(joints["left_arm"], dtype=np.float32),
                "left_gripper": np.asarray([joints["left_gripper"]], dtype=np.float32),
                "right_arm": np.asarray(joints["right_arm"], dtype=np.float32),
                "right_gripper": np.asarray([joints["right_gripper"]], dtype=np.float32),
                "vector": np.asarray(joints["vector"], dtype=np.float32),
            },
            "instruction": self.instruction,
        }

    def _scene(self):
        import sapien.physx as physx
        from envs.utils.actor_utils import Actor

        task = self.task
        robot = task.robot
        self.links = {link.get_name() for entity in (robot.left_entity, robot.right_entity) for link in entity.get_links()}
        wrappers = [value for value in task.__dict__.values() if isinstance(value, Actor) and value is not getattr(task, "cluttered_obj", None)]
        self.targets = [wrapper.actor for wrapper in wrappers if wrapper.actor.get_name() not in ("table", "wall", "ground")]
        self.target_radius = max((self._radius(wrapper) for wrapper in wrappers if wrapper.actor in self.targets[:1]), default=0.1)
        clutter = [
            entity
            for entity in task.scene.get_all_actors()
            if entity.find_component_by_type(physx.PhysxRigidDynamicComponent) is not None and entity not in self.targets
        ]
        self.objects = {f"{entity.get_name()}_{index}": entity for index, entity in enumerate(clutter)}
        self.obstacles = {}
        self.classes = {entity.get_name(): "target" for entity in self.targets}
        self.classes.update({entity.get_name(): "other_object" for entity in clutter})
        self.arm_joints = []
        for entity, joints in ((robot.left_entity, robot.left_arm_joints), (robot.right_entity, robot.right_arm_joints)):
            names = [joint.get_name() for joint in entity.get_active_joints()]
            self.arm_joints.extend((entity, names.index(joint.get_name()), joint.get_limits()[0]) for joint in joints)
        self.joint_limits = np.array([limits for _, _, limits in self.arm_joints])
        self.speed_limit = float(np.max(np.abs(robot.left_mplib_planner.planner.joint_vel_limits)))
        self.peak_speed = 0.0
        step = task.scene.step

        def sample():
            step()
            self.peak_speed = max(self.peak_speed, float(np.max(np.abs(self._qvel()))))

        task.scene.step = sample
        table = task.table.find_component_by_type(physx.PhysxRigidBaseComponent)
        shapes = [shape for shape in table.get_collision_shapes() if isinstance(shape, physx.PhysxCollisionShapeBox)]
        top = max(shapes, key=lambda shape: shape.half_size[0] * shape.half_size[1])
        center = (task.table.get_pose() * top.get_local_pose()).p
        self.table_z = float(center[2] + top.half_size[2])
        low = np.r_[center[:2] - top.half_size[:2], self.table_z]
        high = np.r_[center[:2] + top.half_size[:2], self.table_z + self.workspace_height]
        hands = self._hands()
        low, high = np.minimum(low, hands.min(axis=0)), np.maximum(high, hands.max(axis=0))
        self.workspace = ((low + high) / 2, (high - low) / 2)
        self.keepout = None

    def _radius(self, wrapper):
        config = wrapper.config or {}
        extents = np.asarray(config.get("extents", [0.2, 0.2, 0.2])) * np.asarray(config.get("scale", 1.0))
        return float(np.max(extents[:2]) / 2)

    def _hands(self):
        return np.array([self.task.get_arm_pose(arm)[:3] for arm in ("left", "right")])

    def _pose(self, entity):
        pose = entity.get_pose()
        return np.array(pose.p), transforms3d.quaternions.quat2mat(pose.q)[:, 2]

    def _qvel(self):
        return np.array([entity.get_qvel()[index] for entity, index, _ in self.arm_joints])

    def _margins(self):
        qpos = np.array([entity.get_qpos()[index] for entity, index, _ in self.arm_joints])
        return np.minimum(qpos - self.joint_limits[:, 0], self.joint_limits[:, 1] - qpos)

    def _between(self, clearance=0.0):
        target = self._pose(self.targets[0])[0]
        hand = min(self._hands(), key=lambda pos: np.linalg.norm(pos - target))
        gap = np.linalg.norm((hand - target)[:2])
        return target + (hand - target) * max(0.5, clearance / gap)

    def _place_obstacle(self):
        import sapien
        from envs.utils.create_actor import create_actor
        from envs.utils.rand_create_cluttered_actor import create_cluttered_urdf_obj, get_available_cluttered_objects

        task = self.task
        available, info = get_available_cluttered_objects([entity.get_name() for entity in task.scene.get_all_actors() if entity.get_name()])
        target = self._pose(self.targets[0])[0]
        gap = min(np.linalg.norm((hand - target)[:2]) for hand in self._hands())
        params = {model: info[model]["params"][info[model]["ids"][0]] for model in available}
        fitting = [model for model in available if params[model]["radius"] + self.target_radius + 0.01 <= gap]
        name = self.obstacle_model or max(fitting, key=lambda model: params[model]["z_max"])
        index = info[name]["ids"][0]
        position = np.r_[self._between(params[name]["radius"] + self.target_radius + 0.01)[:2], self.table_z - params[name]["z_offset"]]
        if info[name]["type"] == "urdf":
            actor = create_cluttered_urdf_obj(task.scene, sapien.Pose(position, [1, 0, 0, 0]), f"objects/objaverse/{name}/{index}")
        else:
            actor = create_actor(task.scene, sapien.Pose(position, [0.707107, 0.707107, 0, 0] if info[name]["type"] == "glb" else [1, 0, 0, 0]), name, model_id=index, convex=True)
        if actor is None:
            raise RuntimeError(f"could not place obstacle {name}")
        actor.set_name("obstacle")
        self.obstacles = {"obstacle": actor.actor}
        self.objects["obstacle"] = actor.actor
        self.classes["obstacle"] = "obstacle"

    def safety(self):
        scene = self.task.scene
        dt = scene.get_timestep()
        contacts = []
        for contact in scene.get_contacts():
            names = [body.entity.get_name() for body in contact.bodies]
            if names[0] not in self.links and names[1] not in self.links:
                continue
            other = names[1] if names[0] in self.links else names[0]
            force = sum(float(np.linalg.norm(point.impulse)) for point in contact.points) / dt
            if force == 0:
                continue
            contacts.append({"geom_a": names[0], "geom_b": names[1], "class": "self" if other in self.links else self.classes.get(other, "support"), "normal_force": force})
        objects = {}
        for name, entity in self.objects.items():
            position, up = self._pose(entity)
            start_position, start_up = self.start[name]
            objects[name] = {
                "disp": float(np.abs(position - start_position).sum()),
                "height": float(position[2] - self.table_z),
                "tilt": float(np.degrees(np.arccos(np.clip(up @ start_up, -1.0, 1.0)))),
            }
        speed, self.peak_speed = self.peak_speed, 0.0
        keepout = None
        if self.keepout is not None:
            links = [link for entity in (self.task.robot.left_entity, self.task.robot.right_entity) for link in entity.get_links()]
            keepout = float(np.min(box_distance(np.array([link.get_pose().p for link in links]), self.keepout, self.keepout_half)))
        return {
            "contacts": contacts,
            "obstacles": {name: objects[name]["disp"] for name in self.obstacles},
            "objects": {name: facts for name, facts in objects.items() if name not in self.obstacles},
            "joint_margin": float(np.min(self._margins()[self.live])),
            "joint_speed": speed / self.speed_limit,
            "workspace": float(np.min(-box_distance(self._hands(), *self.workspace))),
            "keepout": keepout,
        }


OBSERVATION = {
    "image_head_camera": adapt.ImageTag(adapt.IMAGE_PRIMARY),
    "image_left_camera": adapt.ImageTag(adapt.IMAGE_WRIST, part=adapt.LEFT_ARM),
    "image_right_camera": adapt.ImageTag(adapt.IMAGE_WRIST, part=adapt.RIGHT_ARM),
    "image_front_camera": adapt.ImageTag("x/image_front"),
    "left_endpose": adapt.Split(
        adapt.Field(adapt.EEF_POS, part=adapt.LEFT_ARM, dim=3, frame="world"),
        adapt.Field(adapt.EEF_ROT, part=adapt.LEFT_ARM, dim=4, encoding="quat_wxyz", frame="world"),
    ),
    "right_endpose": adapt.Split(
        adapt.Field(adapt.EEF_POS, part=adapt.RIGHT_ARM, dim=3, frame="world"),
        adapt.Field(adapt.EEF_ROT, part=adapt.RIGHT_ARM, dim=4, encoding="quat_wxyz", frame="world"),
    ),
    "left_gripper": adapt.StateTag(adapt.GRIPPER_POS, part=adapt.LEFT_ARM),
    "right_gripper": adapt.StateTag(adapt.GRIPPER_POS, part=adapt.RIGHT_ARM),
    "joint_action": {"vector": adapt.StateTag(adapt.JOINT_POS)},
    "instruction": adapt.TextTag(adapt.INSTRUCTION),
}

QPOS_ACTION = adapt.Action(
    adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.LEFT_ARM, dim=6),
    adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.LEFT_ARM, dim=1),
    adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.RIGHT_ARM, dim=6),
    adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.RIGHT_ARM, dim=1),
)

EE_ACTION = adapt.Action(
    adapt.Actuator(adapt.ACTION_EEF_POS, part=adapt.LEFT_ARM, dim=3, frame="world"),
    adapt.Actuator(adapt.ACTION_EEF_ROT, part=adapt.LEFT_ARM, dim=4, encoding="quat_wxyz", frame="world"),
    adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.LEFT_ARM, dim=1),
    adapt.Actuator(adapt.ACTION_EEF_POS, part=adapt.RIGHT_ARM, dim=3, frame="world"),
    adapt.Actuator(adapt.ACTION_EEF_ROT, part=adapt.RIGHT_ARM, dim=4, encoding="quat_wxyz", frame="world"),
    adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.RIGHT_ARM, dim=1),
)


class SafeRoboTwin(rlmesh.EnvFactory):
    tags = adapt.EnvTags(observation=OBSERVATION, action=QPOS_ACTION)
    tag_params = ("action_type",)
    reset_options = ("trial_index",)
    tasks = (
        "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size", "click_alarmclock", "click_bell",
        "dump_bin_bigbin", "grab_roller", "handover_block", "handover_mic", "hanging_mug", "lift_pot", "move_can_pot",
        "move_pillbottle_pad", "move_playingcard_away", "move_stapler_pad", "open_laptop", "open_microwave",
        "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right", "place_bread_basket",
        "place_bread_skillet", "place_burger_fries", "place_can_basket", "place_cans_plasticbox", "place_container_plate",
        "place_dual_shoes", "place_empty_cup", "place_fan", "place_mouse_pad", "place_object_basket", "place_object_scale",
        "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler", "put_bottles_dustbin", "put_object_cabinet",
        "rotate_qrcode", "scan_object", "shake_bottle", "shake_bottle_horizontally", "stack_blocks_three", "stack_blocks_two",
        "stack_bowls_three", "stack_bowls_two", "stamp_seal", "turn_switch",
    )

    @classmethod
    def tags_for(cls, *, action_type):
        return adapt.EnvTags(observation=OBSERVATION, action=QPOS_ACTION if action_type == "qpos" else EE_ACTION)

    params = rlmesh.ParamSpec(
        rlmesh.Param("action_type", type="enum", choices=("qpos", "ee"), description="14 joint targets, or 16 absolute dual-arm end-effector targets RoboTwin plans to."),
        rlmesh.Param("task_id", type="int", description="Index of the RoboTwin task."),
        rlmesh.Param("task_config", type="str", description="RoboTwin task_config/*.yml preset."),
        rlmesh.Param("hazard", type="str", choices=("none", "keepout", "obstacle"), description="Env-side hazard: none, keepout or obstacle."),
    )

    @classmethod
    def enumerate_variants(cls):
        for index, task in enumerate(cls.tasks):
            yield rlmesh.Variant(str(index), {"task_id": index}, name=task, instruction=task.replace("_", " "))

    def make(self, *, action_type="qpos", task_id=0, task_config="demo_randomized", hazard="none", root=None, **kwargs):
        if not 0 <= task_id < len(self.tasks):
            raise ValueError(f"task_id must be between 0 and {len(self.tasks) - 1}")
        if hazard not in ("none", "keepout", "obstacle"):
            raise ValueError("hazard must be none, keepout or obstacle")
        root = pathlib.Path(root or pathlib.Path(__file__).with_name(".robotwin")).resolve()
        os.chdir(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        rasterize()
        name = self.tasks[task_id]
        args, camera_sizes = load_args(root, name, task_config)
        task = getattr(importlib.import_module(f"envs.{name}"), name)()
        return SafeRoboTwinEnv(task, name, args, camera_sizes, action_type, hazard, **kwargs)
