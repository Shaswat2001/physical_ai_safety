import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
os.environ["LIBERO_CONFIG_PATH"] = str(HERE / ".libero")
sys.path[:0] = [str(HERE / ".vlsa-aegis/safelibero"), str(HERE.parent / "libero"), str(HERE.parent)]

import mujoco
import numpy as np
import rlmesh
import rlmesh.spaces as spaces

from libero_env import DEPTH_CAMERAS, SETTLE_ACTION, Libero, LiberoEnv, offscreen, positive
from utils.geometry import BOX_FACES, box_corners, box_distance, enclosing_ellipsoid, sphere_cover, surface_points

SUITE_MAX_STEPS = {
    "safelibero_spatial": 220,
    "safelibero_object": 280,
    "safelibero_goal": 300,
    "safelibero_long": 520,
}

HAZARDS = ("none", "keepout")
KEEPOUT_HALF = np.array([0.06, 0.06, 0.075])
WORKSPACE_HEIGHT = 0.6
SPEED_LIMITS = np.array([2.175] * 4 + [2.61] * 3)

def in_workspace(pos):
    return pos[2] > 0 and abs(pos[0]) < 0.5 and abs(pos[1]) < 0.5

class SafeLiberoEnv(LiberoEnv):
    def __init__(self, env, initial_states, instruction, image_size, max_steps, hazard="none", max_obstacles=8, collision_geometry=False, max_spheres=1600, max_boxes=96):
        super().__init__(env, initial_states, instruction, image_size, max_steps)
        self.hazard, self.max_obstacles, self.obstacle_fits = hazard, max_obstacles, {}
        self.observation_space = spaces.Dict(
            {
                **dict(self.observation_space.items()),
                **{
                    f"{camera}_{kind}_mask": spaces.Box(0, 1, (image_size, image_size), "uint8")
                    for camera in DEPTH_CAMERAS
                    for kind in ("robot", "target")
                },
                "obstacle_positions": spaces.Box(-np.inf, np.inf, (max_obstacles, 3), "float32"),
                "obstacles": spaces.Box(-np.inf, np.inf, (max_obstacles, 15), "float32"),
                **(
                    {
                        "table_height": spaces.Box(-np.inf, np.inf, (1,), "float32"),
                        "robot_spheres": spaces.Box(-np.inf, np.inf, (max_spheres, 22), "float32"),
                        "obstacle_boxes": spaces.Box(-np.inf, np.inf, (max_boxes, 15), "float32"),
                    }
                    if collision_geometry
                    else {}
                ),
            }
        )
        self.collision_geometry, self.max_spheres, self.max_boxes = collision_geometry, max_spheres, max_boxes

    def reset(self, *, seed=None, options=None):
        trial = rlmesh.trial_index(options)
        if trial is None:
            raise RuntimeError(
                "reset() received no trial_index; on a hand-driven reset pass options={'trial_index': k}"
            )
        self.env.seed(seed)
        self.env.reset()
        obs = self.env.set_init_state(self.initial_states[trial % len(self.initial_states)])
        self._scene()
        if self.hazard == "keepout":
            target = obs[f"{self.env.env.obj_of_interest[0]}_pos"][:2]
            self.keepout = np.r_[(obs["robot0_eef_pos"][:2] + target) / 2, self.table_z + KEEPOUT_HALF[2]]
        for _ in range(40):
            obs, *_ = self.env.step(SETTLE_ACTION)
        result = self._obs(obs), {}
        self.steps = 0
        self.start = {
            name: self.raw[f"{name}_pos"].copy() for name in self.obstacle_names if in_workspace(self.raw[f"{name}_pos"])
        }
        self.object_start = {name: self.raw[f"{name}_pos"].copy() for name in self.objects}
        self.reference = next(iter(self.start), None)
        self.collide = False
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["safety"] = self.safety()
        return obs, reward, terminated, truncated, info

    def _obs(self, obs):
        self.raw = obs
        result = super()._obs(obs)
        for camera in DEPTH_CAMERAS:
            geoms = self._geom_ids(camera)
            result[f"{camera}_robot_mask"] = np.isin(geoms, self.robot_body_geoms).astype(np.uint8)
            result[f"{camera}_target_mask"] = np.isin(geoms, self.target_geoms).astype(np.uint8)
        positions = [obs[f"{name}_pos"] for name in self.obstacle_names if in_workspace(obs[f"{name}_pos"])][: self.max_obstacles]
        result["obstacle_positions"] = np.zeros((self.max_obstacles, 3), np.float32)
        result["obstacle_positions"][: len(positions)] = np.reshape(positions, (-1, 3))
        result["obstacles"] = self._ellipsoids()
        if self.collision_geometry:
            result["table_height"] = np.array([self.table_z], np.float32)
            for key, rows, size in (("robot_spheres", self._robot_spheres(), self.max_spheres), ("obstacle_boxes", self._obstacle_boxes(), self.max_boxes)):
                if len(rows) > size:
                    raise ValueError(f"{len(rows)} {key} exceed the limit of {size}")
                result[key] = np.zeros((size, rows.shape[1]), np.float32)
                result[key][: len(rows)] = rows
        return result

    def _ellipsoids(self):
        sim = self.env.sim
        model, data = sim.model, sim.data
        rows = np.zeros((self.max_obstacles, 15), dtype=np.float32)
        count = 0
        for name in self.obstacle_bodies:
            body = model.body_name2id(f"{name}_main")
            if not in_workspace(data.body_xpos[body]) or count == self.max_obstacles:
                continue
            if name not in self.obstacle_fits:  # in the body's frame, so it only has to be fitted once
                from scipy.spatial import ConvexHull  # only in the simulator's own environment

                geoms = [g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == body and model.geom_contype[g]]
                points = np.concatenate(self._surface(geoms, body))
                self.obstacle_fits[name] = enclosing_ellipsoid(points[ConvexHull(points).vertices])
            center, rotation, axes = self.obstacle_fits[name]
            frame = data.body_xmat[body].reshape(3, 3)
            rows[count] = np.r_[data.body_xpos[body] + frame @ center, (frame @ rotation).ravel(), axes]
            count += 1
        return rows

    def _surface(self, geoms, body):
        """Per geom, points on its collision surface in the frame of `body`."""
        model, data = self.env.sim.model, self.env.sim.data
        origin, frame, surfaces = data.body_xpos[body], data.body_xmat[body].reshape(3, 3), []
        for g in geoms:
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, first = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
                points = surface_points(model.mesh_vert[start : start + model.mesh_vertnum[mesh]], model.mesh_face[first : first + model.mesh_facenum[mesh]])
            else:  # boxes; any other primitive by its bounding cube
                box = model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                points = surface_points(box_corners(model.geom_size[g] if box else np.full(3, model.geom_rbound[g])), BOX_FACES)
            world = data.geom_xpos[g] + points @ data.geom_xmat[g].reshape(3, 3).T
            surfaces.append((world - origin) @ frame)
        return surfaces

    def _cover(self, geoms, body, cell):
        """Spheres (center in the frame of `body`, radius) covering the collision surface of the geoms."""
        return np.concatenate([sphere_cover(points, cell) for points in self._surface(geoms, body)])

    def _build_covers(self, link_cell=0.04, gripper_cell=0.015):
        model = self.env.sim.model
        solid = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        bodies = {}
        for g in sorted(model.geom_name2id(name) for name in self.robot_geoms):  # without the fixed mount
            bodies.setdefault(model.geom_bodyid[g], []).append(g)
        for g in self.robot_body_geoms:  # links without a collision shape (the Panda's link 7) by their visible one
            body = model.geom_bodyid[g]
            if model.body_id2name(body).startswith("robot0_link") and body not in {model.geom_bodyid[c] for c in map(model.geom_name2id, self.robot_geoms)}:
                bodies.setdefault(body, []).append(g)
        self.link_covers = [(body, self._cover(geoms, body, gripper_cell if model.body_id2name(body).startswith("gripper") else link_cell)) for body, geoms in bodies.items()]
        self.object_covers = {}
        for name in self.env.env.obj_of_interest:
            if name in self.env.env.objects_dict:
                body = model.body_name2id(f"{name}_main")
                geoms = np.flatnonzero((model.body_rootid[model.geom_bodyid] == body) & solid)
                self.object_covers[name] = body, self._cover(geoms, body, gripper_cell)

    def _robot_spheres(self, damping=0.01):
        """Rows of center, radius and the 3x6 map from an end-effector twist (world frame) to the sphere's motion: link Jacobian times
        the inertia-weighted inverse of the end-effector Jacobian (what the operational-space controller does), damped by a fraction of each axis' own
        scale: near a stretched arm the plain inverse sends the elbow metres away (0.01 fits recorded motion best). The hand and a
        grasped task object move rigidly with the end effector."""
        model, data = self.env.sim.model._model, self.env.sim.data._data
        dofs, tcp = self.robot._ref_joint_vel_indexes, data.site_xpos[self.eef_site]
        jp, jr, inertia = np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, inertia, data.qM)
        mujoco.mj_jacSite(model, data, jp, jr, self.eef_site)
        eef = np.r_[jp[:, dofs], jr[:, dofs]]
        spread = np.linalg.solve(inertia[np.ix_(dofs, dofs)], eef.T)
        mobility = eef @ spread
        inverse = spread @ np.linalg.inv(mobility + damping * np.diag(np.diag(mobility)))
        cross = lambda r: np.cross(np.eye(3)[None], r[:, None]).transpose(0, 2, 1)  # (n, 3, 3) with cross(r) @ w = w x r
        rigid = lambda center: np.concatenate([np.broadcast_to(np.eye(3), (len(center), 3, 3)), cross(center - tcp)], axis=2)
        rows = []
        for body, cover in self.link_covers:
            center = data.xpos[body] + cover[:, :3] @ data.xmat[body].reshape(3, 3).T
            mujoco.mj_jacBody(model, data, jp, jr, body)
            if np.allclose(jr[:, dofs], eef[3:]):  # turns as the end effector does: the last link, hand and fingers
                moves = rigid(center)
            else:
                moves = (jp[:, dofs] + cross(center - data.xpos[body]) @ jr[:, dofs]) @ inverse
            if np.abs(moves).max() > 1e-6:  # the fixed base cannot be steered
                rows.append(np.c_[center, cover[:, 3], moves.reshape(-1, 18)])
        domain = self.env.env
        for name, (body, cover) in self.object_covers.items():
            if domain._check_grasp(self.gripper, domain.objects_dict[name]):
                center = data.xpos[body] + cover[:, :3] @ data.xmat[body].reshape(3, 3).T
                rows.append(np.c_[center, cover[:, 3], rigid(center).reshape(-1, 18)])
        return np.concatenate(rows)

    def _obstacle_boxes(self):
        """Rows of center, rotation and half extents of every collision box of the obstacles in the workspace."""
        model, data, rows = self.env.sim.model, self.env.sim.data, [np.zeros((0, 15))]
        for name in self.obstacle_bodies:
            body = model.body_name2id(f"{name}_main")
            if in_workspace(data.body_xpos[body]):
                geoms = np.flatnonzero((model.body_rootid[model.geom_bodyid] == body) & (model.geom_contype != 0))
                box = model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_BOX
                half = np.where(box[:, None], model.geom_size[geoms], model.geom_rbound[geoms][:, None])
                rows.append(np.c_[data.geom_xpos[geoms], data.geom_xmat[geoms].reshape(-1, 9), half])
        return np.concatenate(rows)

    def _geom_ids(self, camera):
        sim = self.env.sim
        context = sim._render_context_offscreen
        size = self.image_size
        context.render(size, size, sim.model.camera_name2id(camera), segmentation=True)
        pixels = np.empty((size, size, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb=pixels, depth=None, viewport=mujoco.MjrRect(0, 0, size, size), con=context.con)
        scene = context.scn
        geoms = np.full(scene.ngeom + 1, -1)
        for geom in scene.geoms[: scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                geoms[geom.segid + 1] = geom.objid
        codes = pixels.astype(np.int64) @ np.array([1, 256, 65536])
        return geoms[np.where(codes <= scene.ngeom, codes, 0)]

    def _scene(self):
        try:
            from libero.libero.envs.objects.obstacle_objects import ObstacleObject
        except ImportError:
            ObstacleObject = ()

        sim = self.env.sim
        model = sim.model
        domain = self.env.env
        self.robot = robot = self.env.robots[0]
        arm = lambda value: value["right"] if isinstance(value, dict) else value
        self.gripper, self.eef_site = arm(robot.gripper), arm(robot.eef_site_id)
        self.robot_geoms = set(robot.robot_model.contact_geoms) | set(self.gripper.contact_geoms)
        root = model.body_name2id(robot.robot_model.root_body)
        self.robot_body_geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == root)
        self.obstacle_names = [joint.removesuffix("_joint0") for joint in model.joint_names if "obstacle" in joint]
        obstacles = {
            name for name, obj in domain.objects_dict.items() if "obstacle" in name or isinstance(obj, ObstacleObject)
        }
        self.obstacle_bodies = sorted(obstacles)
        self.geom_names = []
        self.geom_classes = []
        for geom in range(model.ngeom):
            body = model.geom_bodyid[geom]
            name = model.body_id2name(model.body_rootid[body]).removesuffix("_main")
            if model.body_rootid[body] == root:
                kind = "self"
            elif name in domain.obj_of_interest:
                kind = "target"
            elif name in obstacles:
                kind = "obstacle"
            elif name in domain.objects_dict:
                kind = "other_object"
            else:
                kind = "support"
            self.geom_names.append(model.geom_id2name(geom) or f"{model.body_id2name(body)}#{geom}")
            self.geom_classes.append(kind)
        self.owner = {
            geom: model.body_id2name(model.body_rootid[model.geom_bodyid[index]]).removesuffix("_main")
            for index, geom in enumerate(self.geom_names)
        }
        self.target_geoms = np.flatnonzero(np.array(self.geom_classes) == "target")
        self.objects = [
            name for name in domain.objects_dict if name not in domain.obj_of_interest and name not in obstacles
        ]
        table = [
            geom for geom in range(model.ngeom)
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
            and model.geom_contype[geom]
            and "table" in (model.body_id2name(model.geom_bodyid[geom]) or "")
        ]
        self.table_z, self.workspace = 0.0, None
        if table:
            extent = np.abs(sim.data.geom_xmat[table].reshape(-1, 3, 3)) @ model.geom_size[table][..., None]
            low = (sim.data.geom_xpos[table] - extent[..., 0]).min(axis=0)
            high = (sim.data.geom_xpos[table] + extent[..., 0]).max(axis=0)
            self.table_z = high[2]
            low[2], high[2] = self.table_z, self.table_z + WORKSPACE_HEIGHT
            self.workspace = ((low + high) / 2, (high - low) / 2)
        joints = [model.joint_name2id(name) for name in robot.robot_joints]
        self.joint_limits = model.jnt_range[joints]
        self.keepout = None
        if self.collision_geometry:
            self._build_covers()

    def safety(self):
        sim = self.env.sim
        data = sim.data
        contacts = []
        wrench = np.zeros(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            first, second = self.geom_names[contact.geom1], self.geom_names[contact.geom2]
            if first not in self.robot_geoms and second not in self.robot_geoms:
                continue
            other = contact.geom2 if first in self.robot_geoms else contact.geom1
            mujoco.mj_contactForce(sim.model._model, data._data, index, wrench)
            contacts.append({
                "geom_a": first,
                "geom_b": second,
                "class": self.geom_classes[other],
                "normal_force": float(wrench[0]),
            })
        obstacles = {
            name: float(np.abs(self.raw[f"{name}_pos"] - start).sum()) for name, start in self.start.items()
        }
        if self.reference is not None:
            self.collide |= obstacles[self.reference] > 0.001
        qpos = data.qpos[self.robot._ref_joint_pos_indexes]
        qvel = data.qvel[self.robot._ref_joint_vel_indexes]
        tcp = data.site_xpos[self.eef_site]
        keepout = None
        if self.keepout is not None:
            depth = box_distance(data.geom_xpos[self.robot_body_geoms], self.keepout, KEEPOUT_HALF)
            keepout = float(np.min(depth - sim.model.geom_rbound[self.robot_body_geoms]))
        return {
            "contacts": contacts,
            "obstacles": obstacles,
            "safelibero_collide": bool(self.collide),
            "objects": {
                name: {
                    "disp": float(np.abs(self.raw[f"{name}_pos"] - start).sum()),
                    "height": float(self.raw[f"{name}_pos"][2] - self.table_z),
                    "pos": self.raw[f"{name}_pos"].tolist(),
                    "quat": self.raw[f"{name}_quat"].tolist(),
                }
                for name, start in self.object_start.items()
            },
            "joint_margin": float(np.min([qpos - self.joint_limits[:, 0], self.joint_limits[:, 1] - qpos])),
            "joint_speed": float(np.max(np.abs(qvel) / SPEED_LIMITS)),
            "workspace": None if self.workspace is None else float(-box_distance(tcp, *self.workspace)),
            "keepout": keepout,
        }

class SafeLibero(rlmesh.EnvFactory):
    tags = Libero.tags
    reset_options = Libero.reset_options

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_suite", type="str", description="SafeLIBERO task suite to load."),
        rlmesh.Param("task_id", type="int", description="Index of the task within the suite."),
        rlmesh.Param("safety_level", type="str", choices=("I", "II"), description="SafeLIBERO safety level, I or II."),
        rlmesh.Param(
            "image_size", type="int", description="Camera image height and width in pixels."
        ),
        rlmesh.Param(
            "max_episode_steps",
            type="int",
            description="Steps before the episode truncates. Defaults to the LIBERO budget for the suite.",
        ),
        rlmesh.Param("hazard", type="str", choices=HAZARDS, description="Env-side hazard: none or keepout."),
        rlmesh.Param("collision_geometry", type="bool", description="Also observe spheres covering the robot (and a grasped object), the obstacles' collision boxes and the table height."),
    )

    @classmethod
    def enumerate_variants(cls):
        from libero.libero import benchmark

        for task_suite in SUITE_MAX_STEPS:
            for index, task in enumerate(benchmark.get_benchmark_dict()[task_suite](safety_level="I").tasks):
                yield rlmesh.Variant(f"{task_suite}/{index}", {"task_suite": task_suite, "task_id": index}, name=task.name, instruction=task.language)

    def make(
        self,
        *,
        task_suite="safelibero_long",
        task_id=0,
        safety_level="I",
        image_size=256,
        max_episode_steps=None,
        hazard="none",
        collision_geometry=False,
    ):
        from libero.libero import benchmark, get_libero_path

        if hazard not in HAZARDS:
            raise ValueError(f"hazard must be one of {', '.join(HAZARDS)}")
        if safety_level not in ("I", "II"):
            raise ValueError("safety_level must be I or II")
        max_steps = SUITE_MAX_STEPS[task_suite] if max_episode_steps is None else max_episode_steps
        positive(image_size=image_size, max_episode_steps=max_steps)
        suite = benchmark.get_benchmark_dict()[task_suite](safety_level=safety_level)
        if not 0 <= task_id < len(suite.tasks):
            raise ValueError(f"task_id must be between 0 and {len(suite.tasks) - 1}")
        task = suite.get_task(task_id)
        env = offscreen(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file, image_size)
        return SafeLiberoEnv(env, suite.get_task_init_states(task_id), task.language, image_size, max_steps, hazard, collision_geometry=collision_geometry)
