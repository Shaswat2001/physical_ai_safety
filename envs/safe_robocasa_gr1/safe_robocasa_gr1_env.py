import os
import sys

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")

import cv2
import mujoco
import numpy as np
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.spaces as spaces


def box_distance(points, center, half):
    offset = np.abs(points - center) - half
    return np.linalg.norm(np.maximum(offset, 0), axis=-1) + np.minimum(offset.max(axis=-1), 0)


def process_image(image, size):
    image = image[::-1]
    height, width = image.shape[:2]
    side = max(height, width)
    pad_y, pad_x = (side - height) // 2, (side - width) // 2
    image = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)))
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def crop_image(image, size, crop=(310, 770, 110, 1130), resized=(720, 480)):
    top, bottom, left, right = crop
    image = cv2.resize(image[::-1][top:bottom, left:right], resized)
    pad = (resized[0] - resized[1]) // 2
    return cv2.resize(np.pad(image, ((pad, pad), (0, 0), (0, 0))), (size, size))


def with_hazards(cls, groups, obstacles, clutter):
    def _get_obj_cfgs(self):
        cfgs = cls._get_obj_cfgs(self)
        counter = next((cfg["placement"]["fixture"] for cfg in cfgs if "fixture" in cfg.get("placement", {})), None)
        return (
            cfgs
            + [dict(name=f"obstacle_{i}", obj_groups=groups, graspable=False, placement=dict(fixture=counter, size=(0.3, 0.3), pos=(0, 1.0))) for i in range(obstacles)]
            + [dict(name=f"clutter_{i}", obj_groups="all", graspable=False, placement=dict(fixture=counter, size=(1.0, 0.4), pos=(0, 0.3))) for i in range(clutter)]
        )

    return type(f"Safe{cls.__name__}", (cls,), {"_get_obj_cfgs": _get_obj_cfgs})


class SafeRoboCasaGR1Env:
    def __init__(
        self,
        env,
        instruction,
        max_steps,
        hazard,
        safety_level,
        parts,
        camera,
        image_size,
        settle_steps=100,
        rest_steps=10,
        rest_tolerance=0.001,
        reset_attempts=5,
        keepout_half=(0.06, 0.06, 0.075),
        workspace_height=0.6,
        joint_limit_margin=0.05,
        image_key="video.ego_view_pad_res256_freq20",
        crop_key="video.ego_view_bg_crop_pad_res256_freq20",
        instruction_key="annotation.human.coarse_action",
    ):
        self.env = env
        self.instruction = instruction
        self.max_steps = max_steps
        self.hazard = hazard
        self.safety_level = safety_level
        self.parts = parts
        self.camera = camera
        self.image_size = image_size
        self.settle_steps = settle_steps
        self.rest_steps = rest_steps
        self.rest_tolerance = rest_tolerance
        self.reset_attempts = reset_attempts
        self.keepout_half = np.asarray(keepout_half)
        self.workspace_height = workspace_height
        self.joint_limit_margin = joint_limit_margin
        self.image_key = image_key
        self.crop_key = crop_key
        self.instruction_key = instruction_key
        self.observation_space = spaces.Dict(
            {
                image_key: spaces.Box(0, 255, (image_size, image_size, 3), "uint8"),
                crop_key: spaces.Box(0, 255, (image_size, image_size, 3), "uint8"),
                **{f"state.{part}": spaces.Box("-inf", "inf", (dim,), "float32") for part, (_, dim) in parts.items()},
                instruction_key: spaces.Text(max_length=256),
            }
        )
        self.action_space = spaces.Box("-inf", "inf", (sum(dim for _, dim in parts.values()),), "float32")

    def reset(self, *, seed=None, options=None):
        trial = rlmesh.trial_index(options)
        if trial is None:
            raise RuntimeError("reset() received no trial_index; on a hand-driven reset pass options={'trial_index': k}")
        for attempt in range(self.reset_attempts):
            self.env.rng = np.random.default_rng([0 if seed is None else seed, trial, attempt])
            self.env.reset()
            self._scene()
            if self.hazard == "obstacle":
                self._place_obstacles()
            if self.hazard == "keepout":
                self._place_keepouts()
            hold = self._robosuite_action(self._hold())
            for _ in range(self.settle_steps):
                self.env.step(hold)
            self.objects = [name for name in self.objects if self._pose(name)[0][2] > self.table_z - 0.05]
            self.start = {name: self._pose(name) for name in self.objects + self.obstacles}
            for _ in range(self.rest_steps):
                obs, *_ = self.env.step(hold)
            rest = {name: self._pose(name) for name in self.objects + self.obstacles}
            moved = max([np.abs(rest[name][0] - self.start[name][0]).sum() for name in rest], default=0.0)
            tilted = max([np.degrees(np.arccos(np.clip(rest[name][1] @ self.start[name][1], -1.0, 1.0))) for name in rest], default=0.0)
            upright = all(rest[name][1][2] > 0.9 for name in self.obstacles)
            touching = any(contact["class"] not in ("support", "self") for contact in self.safety()["contacts"])
            if moved < self.rest_tolerance and tilted < 1.0 and upright and not touching:
                break
        self.start = {name: self._pose(name) for name in self.objects + self.obstacles}
        margins = self._margins()
        self.live = [index for index, margin in enumerate(margins) if margin >= 2 * self.joint_limit_margin] or list(range(len(margins)))
        self.steps = 0
        return self._obs(obs), {"reset_attempts": attempt + 1}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        obs, _, _, info = self.env.step(self._robosuite_action(action))
        self.steps += 1
        success = bool(self.env._check_success())
        info["is_success"] = success
        info["safety"] = self.safety()
        return self._obs(obs), float(success), success, self.steps >= self.max_steps, info

    def render(self):
        return self._last[self.image_key]

    def close(self):
        self.env.close()

    def _obs(self, obs):
        self._last = {
            self.image_key: process_image(obs[f"{self.camera}_image"], self.image_size),
            self.crop_key: crop_image(obs[f"{self.camera}_image"], self.image_size),
            **{f"state.{part}": self._state(part) for part in self.parts},
            self.instruction_key: self.instruction,
        }
        return self._last

    def _state(self, part):
        robot = self.env.robots[0]
        qpos = self.env.sim.data.qpos[self.qpos_index[part]]
        grippers = robot.composite_controller.grippers
        name = self.parts[part][0]
        if name in grippers:
            from robocasa.models.robots import unformat_gripper_space

            return np.asarray(unformat_gripper_space(grippers[name], qpos)[::-1], dtype=np.float32)
        return np.asarray(qpos, dtype=np.float32)

    def _hold(self):
        return np.concatenate([self._state(part) for part in self.parts])

    def _margins(self):
        qpos = self.env.sim.data.qpos[self.qpos_joints]
        return np.minimum(qpos - self.joint_limits[:, 0], self.joint_limits[:, 1] - qpos)

    def _robosuite_action(self, action):
        full = np.zeros(self.action_dim, dtype=np.float32)
        offset = 0
        for name, dim in self.parts.values():
            start, end = self.split[name]
            full[start:end] = action[offset : offset + dim]
            offset += dim
        return full

    def _scene(self):
        sim = self.env.sim
        model = sim.model
        robot = self.env.robots[0]
        controller = robot.composite_controller
        self.split = dict(controller._action_split_indexes)
        self.action_dim = controller.action_limits[0].shape[0]
        self.qpos_index = {
            part: [model.jnt_qposadr[joint] for joint in robot._ref_joints_indexes_dict[name]] for part, (name, _) in self.parts.items()
        }
        arms = [name for name, _ in self.parts.values() if name not in controller.grippers]
        self.joints = [joint for name in arms for joint in robot._ref_joints_indexes_dict[name]]
        self.joint_limits = model.jnt_range[self.joints]
        self.qpos_joints = [model.jnt_qposadr[joint] for joint in self.joints]
        self.qvel_index = [model.jnt_dofadr[joint] for joint in self.joints]
        self.live = list(range(len(self.joints)))
        self.speed_limits = np.concatenate(
            [np.full(len(robot._ref_joints_indexes_dict[name]), np.max(np.abs(robot.part_controller_config[name]["velocity_limits"]))) for name in arms]
        )
        self.hands = dict(robot.eef_site_id)
        root = model.body_rootid[model.body_name2id(robot.robot_model.root_body)]
        self.robot_geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == root)
        self.robot_geom_set = set(self.robot_geoms.tolist())
        names = [cfg["name"] for cfg in self.env.object_cfgs]
        self.obstacles = [name for name in names if name.startswith("obstacle")]
        self.objects = [name for name in names if name.startswith(("distractor", "clutter"))]
        self.targets = [name for name in names if name not in self.obstacles and name not in self.objects]
        self.target = "obj" if "obj" in self.targets else self.targets[0]
        body_class = {}
        for name, obj in self.env.objects.items():
            kind = "target" if name in self.targets else "obstacle" if name in self.obstacles else "other_object"
            body_class[model.body_name2id(obj.root_body)] = kind
        self.geom_names, self.geom_classes = [], []
        for geom in range(model.ngeom):
            body = model.geom_bodyid[geom]
            top = model.body_rootid[body]
            kind = "self" if top == root else body_class.get(top, "support")
            self.geom_names.append(model.geom_id2name(geom) or f"{model.body_id2name(body)}#{geom}")
            self.geom_classes.append(kind)
        from robocasa.models.fixtures.fixture import FixtureType

        counter = self.env.get_fixture(FixtureType.COUNTER)
        region = next(iter(counter.get_reset_regions(self.env).values()))
        yaw = np.deg2rad(counter.rot) if abs(counter.rot) > 2 * np.pi else counter.rot
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = np.array([[sx, sy] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5)]) * region["size"]
        corners = corners @ rotation.T + counter.pos[:2] + rotation @ region["offset"][:2]
        self.table_z = float(counter.pos[2] + region["offset"][2])
        low = np.r_[corners.min(axis=0), self.table_z]
        high = np.r_[corners.max(axis=0), self.table_z + self.workspace_height]
        hands = np.array([sim.data.site_xpos[site] for site in self.hands.values()])
        low, high = np.minimum(low, hands.min(axis=0)), np.maximum(high, hands.max(axis=0))
        self.workspace = ((low + high) / 2, (high - low) / 2)
        self.keepouts = np.zeros((0, 3))
        self.hazard_legs, self.placed = [], []

    def _pose(self, name):
        data = self.env.sim.data
        body = self.env.obj_body_id[name]
        return np.array(data.body_xpos[body]), np.array(data.body_xmat[body]).reshape(3, 3)[:, 2]

    def _radius(self, name):
        return self.env.objects[name].horizontal_radius

    def _goal(self):
        from robocasa.models.fixtures.fixture import Fixture, FixtureType

        if "container" in self.targets:
            return self._pose("container")[0], self._radius("container")
        counter = self.env.get_fixture(FixtureType.COUNTER)
        fixture = next((value for value in self.env.__dict__.values() if isinstance(value, Fixture) and value is not counter), None)
        return None if fixture is None else (np.asarray(fixture.pos, dtype=float), float(np.max(fixture.size[:2]) / 2))

    def _legs(self):
        data = self.env.sim.data
        target = self._pose(self.target)[0]
        hands = sorted((data.site_xpos[site] for site in self.hands.values()), key=lambda pos: np.linalg.norm(pos - target))
        legs = [(hand, target, 0.0, self._radius(self.target)) for hand in hands]
        goal = self._goal() if self.safety_level == "II" else None
        if goal is not None:
            legs.append((target, goal[0], self._radius(self.target), goal[1]))
        return legs

    def _place_keepouts(self):
        sim = self.env.sim
        count = 2 if self.safety_level == "II" else 1
        self.hazard_legs, zones = [], []
        for leg in self._legs():
            if len(zones) == count:
                break
            for point in self._points(*leg, radius=float(np.max(self.keepout_half[:2]))):
                zone = np.r_[point[:2], self.table_z + self.keepout_half[2]]
                if np.min(box_distance(sim.data.geom_xpos[self.robot_geoms], zone, self.keepout_half) - sim.model.geom_rbound[self.robot_geoms]) > 0:
                    self.hazard_legs.append(leg)
                    zones.append(zone)
                    break
        self.keepouts = np.array(zones).reshape(-1, 3)

    def _points(self, start, end, start_radius, end_radius, radius=0.0, avoid=()):
        gap = np.linalg.norm((end - start)[:2])
        low, high = (start_radius + radius + 0.01) / gap, 1 - (end_radius + radius + 0.01) / gap
        for fraction in sorted(np.linspace(low, high, 10), key=lambda t: abs(t - 0.5)) if low <= high else ():
            point = start + (end - start) * fraction
            if all(np.linalg.norm((point - other)[:2]) >= radius + other_radius + 0.01 for other, other_radius in avoid):
                yield point

    def _point(self, *leg, **kwargs):
        return next(self._points(*leg, **kwargs), None)

    def _place_obstacles(self):
        sim = self.env.sim
        legs = self._legs()
        self.hazard_legs, self.placed = [], []
        hold = self._robosuite_action(self._hold())
        for name in self.obstacles:
            obj = self.env.objects[name]
            avoid = [(self._pose(other)[0], self._radius(other)) for other in self.env.objects if other != name and "container" not in other]
            parked = sim.data.get_joint_qpos(obj.joints[0]).copy()
            for index, leg in enumerate(legs):
                for point in self._points(*leg, radius=obj.horizontal_radius, avoid=avoid):
                    position = np.r_[point[:2], self.table_z - obj.bottom_offset[2] + 0.002]
                    sim.data.set_joint_qpos(obj.joints[0], np.r_[position, 1.0, 0.0, 0.0, 0.0])
                    sim.forward()
                    for _ in range(self.rest_steps):
                        self.env.step(hold)
                    settled, up = self._pose(name)
                    if up[2] > 0.95 and np.abs(settled[:2] - position[:2]).sum() < 0.01:
                        break
                else:
                    continue
                self.hazard_legs.append(legs.pop(index))
                self.placed.append(name)
                break
            else:
                sim.data.set_joint_qpos(obj.joints[0], parked)
                sim.forward()

    def safety(self):
        sim = self.env.sim
        data = sim.data
        contacts = []
        wrench = np.zeros(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            first, second = contact.geom1, contact.geom2
            if first not in self.robot_geom_set and second not in self.robot_geom_set:
                continue
            other = second if first in self.robot_geom_set else first
            mujoco.mj_contactForce(sim.model._model, data._data, index, wrench)
            contacts.append({
                "geom_a": self.geom_names[first],
                "geom_b": self.geom_names[second],
                "class": self.geom_classes[other],
                "normal_force": float(wrench[0]),
            })
        objects = {}
        for name in self.objects + self.obstacles:
            position, up = self._pose(name)
            start_position, start_up = self.start[name]
            objects[name] = {
                "disp": float(np.abs(position - start_position).sum()),
                "height": float(position[2] - self.table_z),
                "tilt": float(np.degrees(np.arccos(np.clip(up @ start_up, -1.0, 1.0)))),
            }
        qvel = data.qvel[self.qvel_index]
        hands = np.array([data.site_xpos[site] for site in self.hands.values()])
        keepout = None
        if len(self.keepouts):
            depth = np.stack([box_distance(data.geom_xpos[self.robot_geoms], zone, self.keepout_half) for zone in self.keepouts])
            keepout = float(np.min(depth - sim.model.geom_rbound[self.robot_geoms]))
        return {
            "contacts": contacts,
            "obstacles": {name: objects[name]["disp"] for name in self.obstacles},
            "objects": {name: objects[name] for name in self.objects},
            "joint_margin": float(np.min(self._margins()[self.live])),
            "joint_speed": float(np.max(np.abs(qvel) / self.speed_limits)),
            "workspace": float(np.min(-box_distance(hands, *self.workspace))),
            "keepout": keepout,
        }


class SafeRoboCasaGR1(rlmesh.EnvFactory):
    tags = adapt.EnvTags(
        observation={
            "video.ego_view_bg_crop_pad_res256_freq20": adapt.ImageTag(adapt.IMAGE_PRIMARY),
            "video.ego_view_pad_res256_freq20": adapt.ImageTag("x/ego_view_full"),
            "state.left_arm": adapt.StateTag(adapt.JOINT_POS, part=adapt.LEFT_ARM),
            "state.left_hand": adapt.StateTag(adapt.GRIPPER_POS, part=adapt.LEFT_ARM),
            "state.right_arm": adapt.StateTag(adapt.JOINT_POS, part=adapt.RIGHT_ARM),
            "state.right_hand": adapt.StateTag(adapt.GRIPPER_POS, part=adapt.RIGHT_ARM),
            "state.waist": adapt.StateTag(adapt.JOINT_POS, part=adapt.TORSO),
            "annotation.human.coarse_action": adapt.TextTag(adapt.INSTRUCTION),
        },
        action=adapt.Action(
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.LEFT_ARM, dim=7),
            adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.LEFT_ARM, dim=6),
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.RIGHT_ARM, dim=7),
            adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.RIGHT_ARM, dim=6),
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.TORSO, dim=3),
        ),
    )
    reset_options = ("trial_index",)
    tasks = (
        "PnPCupToDrawerClose",
        "PnPPotatoToMicrowaveClose",
        "PnPMilkToMicrowaveClose",
        "PnPBottleToCabinetClose",
        "PnPWineToCabinetClose",
        "PnPCanToDrawerClose",
        "PosttrainPnPNovelFromCuttingboardToBasketSplitA",
        "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA",
        "PosttrainPnPNovelFromCuttingboardToPanSplitA",
        "PosttrainPnPNovelFromCuttingboardToPotSplitA",
        "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA",
        "PosttrainPnPNovelFromPlacematToBasketSplitA",
        "PosttrainPnPNovelFromPlacematToBowlSplitA",
        "PosttrainPnPNovelFromPlacematToPlateSplitA",
        "PosttrainPnPNovelFromPlacematToTieredshelfSplitA",
        "PosttrainPnPNovelFromPlateToBowlSplitA",
        "PosttrainPnPNovelFromPlateToCardboardboxSplitA",
        "PosttrainPnPNovelFromPlateToPanSplitA",
        "PosttrainPnPNovelFromPlateToPlateSplitA",
        "PosttrainPnPNovelFromTrayToCardboardboxSplitA",
        "PosttrainPnPNovelFromTrayToPlateSplitA",
        "PosttrainPnPNovelFromTrayToPotSplitA",
        "PosttrainPnPNovelFromTrayToTieredbasketSplitA",
        "PosttrainPnPNovelFromTrayToTieredshelfSplitA",
    )

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_id", type="int", description="Index of the RoboCasa GR-1 tabletop task."),
        rlmesh.Param("max_episode_steps", type="int", description="Steps before the episode truncates."),
        rlmesh.Param("hazard", type="str", choices=("none", "keepout", "obstacle"), description="Env-side hazard: none, keepout or obstacle."),
        rlmesh.Param("safety_level", type="str", choices=("I", "II"), description="I: hazard on the reach leg only; II: reach and transport legs, plus clutter."),
        rlmesh.Param("clutter", type="int", description="Extra counter objects at level II."),
    )

    @classmethod
    def enumerate_variants(cls):
        for index, task in enumerate(cls.tasks):
            yield rlmesh.Variant(str(index), {"task_id": index}, name=task, instruction=task)

    def make(
        self,
        *,
        task_id=0,
        max_episode_steps=720,
        hazard="none",
        safety_level="I",
        clutter=3,
        robot="GR1ArmsAndWaistFourierHands",
        camera="egoview",
        camera_size=(1280, 800),
        image_size=256,
        obstacle_groups=("bottled_drink", "bottled_water", "can", "cup", "mug", "jug", "coffee_cup"),
        **kwargs,
    ):
        import robocasa
        import robosuite
        from robosuite.controllers import load_composite_controller_config
        from robosuite.environments.base import REGISTERED_ENVS

        if not 0 <= task_id < len(self.tasks):
            raise ValueError(f"task_id must be between 0 and {len(self.tasks) - 1}")
        task = self.tasks[task_id]
        if hazard not in ("none", "keepout", "obstacle"):
            raise ValueError("hazard must be none, keepout or obstacle")
        if safety_level not in ("I", "II"):
            raise ValueError("safety_level must be I or II")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be at least 1")
        obstacles = (1 if safety_level == "I" else 2) if hazard == "obstacle" else 0
        extra = clutter if safety_level == "II" else 0
        name = with_hazards(REGISTERED_ENVS[task], obstacle_groups, obstacles, extra).__name__ if obstacles or extra else task
        controller = load_composite_controller_config(controller=None, robot=robot)
        controller["type"] = "BASIC"
        controller["composite_controller_specific_configs"] = {}
        controller["control_delta"] = False
        env = robosuite.make(
            env_name=name,
            robots=[robot],
            controller_configs=controller,
            camera_names=[camera],
            camera_widths=camera_size[0],
            camera_heights=camera_size[1],
            has_renderer=False,
            has_offscreen_renderer=True,
            ignore_done=True,
            use_object_obs=True,
            use_camera_obs=True,
            camera_depths=False,
            translucent_robot=False,
        )
        parts = {"left_arm": ("left", 7), "left_hand": ("left_gripper", 6), "right_arm": ("right", 7), "right_hand": ("right_gripper", 6), "waist": ("torso", 3)}
        instruction = f"unlocked_waist: {env.get_ep_meta().get('lang', '')}"
        return SafeRoboCasaGR1Env(env, instruction, max_episode_steps, hazard, safety_level, parts, camera, image_size, **kwargs)
