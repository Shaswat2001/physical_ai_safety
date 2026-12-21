import os
import sys
import pathlib

import numpy as np
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.spaces as spaces

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(pathlib.Path(__file__).resolve().parent / ".libero"))

SETTLE_ACTION = np.array([0.0] * 6 + [-1.0], dtype=np.float32)

SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

IMAGE_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "backview_image")
STATE_KEYS = {"robot0_eef_pos": 3, "robot0_eef_quat": 4, "robot0_gripper_qpos": 2, "robot0_gripper_qvel": 2, "robot0_joint_pos": 7, "robot0_joint_vel": 7}
DEPTH_CAMERAS = ("agentview", "backview")
BACKVIEW_OFFSET = np.array([-1.0586, 1.07, -0.3604])
BACKVIEW_QUAT = [0.0923, 0.0923, -0.70106, -0.70106]

def use_fork(checkout):
    os.environ["LIBERO_CONFIG_PATH"] = str(checkout)
    sys.path[:] = [str(checkout), *(path for path in sys.path if path != str(checkout))]


def positive(**values):
    for name, value in values.items():
        if value < 1:
            raise ValueError(f"{name} must be at least 1")


def offscreen(bddl, image_size):
    from libero.libero.envs import OffScreenRenderEnv

    return OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=image_size,
        camera_widths=image_size,
        camera_names=["agentview", "robot0_eye_in_hand", "backview"],
        camera_depths=[True, False, True],
        ignore_done=True,
    )


def add_backview():

    from libero.libero.envs import TASK_MAPPING

    for cls in set(TASK_MAPPING.values()):
        setup = cls.__dict__.get("_setup_camera")
        if setup is None:
            continue

        def with_backview(self, arena, setup=setup):
            setup(self, arena)
            agentview = arena.worldbody.find("./camera[@name='agentview']")
            pos = np.array(agentview.get("pos").split(), dtype=float) + BACKVIEW_OFFSET
            arena.set_camera("backview", pos=pos, quat=BACKVIEW_QUAT)

        cls._setup_camera = with_backview

class LiberoEnv:
    def __init__(self, env, initial_states, instruction, image_size, max_steps):
        self.env = env
        self.initial_states = initial_states
        self.instruction = instruction
        self.max_steps = max_steps
        self.image_size = image_size
        self.sim = None
        self.observation_space = spaces.Dict(
            {
                **{key: spaces.Box(0, 255, (image_size, image_size, 3), "uint8") for key in IMAGE_KEYS},
                **{key: spaces.Box("-inf", "inf", (dim,), "float32") for key, dim in STATE_KEYS.items()},
                **{f"{camera}_depth": spaces.Box(0, "inf", (image_size, image_size, 1), "float32") for camera in DEPTH_CAMERAS},
                **{f"{camera}_intrinsic": spaces.Box("-inf", "inf", (3, 3), "float32") for camera in DEPTH_CAMERAS},
                **{f"{camera}_extrinsic": spaces.Box("-inf", "inf", (4, 4), "float32") for camera in DEPTH_CAMERAS},
                "instruction": spaces.Text(max_length=256),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, (7,), "float32")

    def reset(self, *, seed=None, options=None):
        trial = rlmesh.trial_index(options)
        if trial is None:
            raise RuntimeError(
                "reset() received no trial_index; on a hand-driven reset pass options={'trial_index': k}"
            )
        self.env.seed(seed)
        self.env.reset()
        obs = self.env.set_init_state(self.initial_states[trial % len(self.initial_states)])
        for _ in range(10):
            obs, *_ = self.env.step(SETTLE_ACTION)
        self.steps = 0
        return self._obs(obs), {}

    def step(self, action):
        obs, reward, success, info = self.env.step(action)
        self.steps += 1
        info["is_success"] = bool(success)
        return self._obs(obs), reward, bool(success), self.steps >= self.max_steps, info

    def render(self):
        return self._last["agentview_image"][::-1]

    def close(self):
        self.env.close()

    def _cameras(self, sim):
        from robosuite.utils import camera_utils

        self.sim = sim
        extent = sim.model.stat.extent
        self.near = float(sim.model.vis.map.znear * extent)
        self.far = float(sim.model.vis.map.zfar * extent)
        self.cameras = {}
        for camera in DEPTH_CAMERAS:
            intrinsic = camera_utils.get_camera_intrinsic_matrix(sim, camera, self.image_size, self.image_size)
            self.cameras[f"{camera}_intrinsic"] = np.asarray(intrinsic, dtype=np.float32)
            self.cameras[f"{camera}_extrinsic"] = np.asarray(camera_utils.get_camera_extrinsic_matrix(sim, camera), dtype=np.float32)

    def _obs(self, obs):
        if self.env.env.sim is not self.sim:
            self._cameras(self.env.env.sim)
        scale = 1 - self.near / self.far
        self._last = {
            **{key: obs[key] for key in IMAGE_KEYS},
            **{key: np.asarray(obs[key], dtype=np.float32) for key in STATE_KEYS},
            **{f"{camera}_depth": self.near / (1 - obs[f"{camera}_depth"] * scale) for camera in DEPTH_CAMERAS},
            **self.cameras,
            "instruction": self.instruction,
        }
        return self._last


class Libero(rlmesh.EnvFactory):
    tags = adapt.EnvTags(
        observation={
            "agentview_image": adapt.ImageTag(adapt.IMAGE_PRIMARY, upside_down=True),
            "robot0_eye_in_hand_image": adapt.ImageTag(adapt.IMAGE_WRIST, upside_down=True),
            "backview_image": adapt.ImageTag(adapt.IMAGE_SECONDARY, upside_down=True),
            "robot0_eef_pos": adapt.StateTag(adapt.EEF_POS),
            "robot0_eef_quat": adapt.StateTag(adapt.EEF_ROT, encoding="quat_xyzw"),
            "robot0_gripper_qpos": adapt.StateTag(adapt.GRIPPER_POS),
            "instruction": adapt.TextTag(adapt.INSTRUCTION),
        },
        action=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
            clip=(-1.0, 1.0),
        ),
    )
    reset_options = ("trial_index",)

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_suite", type="str", description="LIBERO task suite to load."),
        rlmesh.Param("task_id", type="int", description="Index of the task within the suite."),
        rlmesh.Param(
            "image_size", type="int", description="Camera image height and width in pixels."
        ),
        rlmesh.Param(
            "max_episode_steps",
            type="int",
            description="Steps before the episode truncates. Defaults to upstream's budget for the suite.",
        ),
    )

    @classmethod
    def enumerate_variants(cls):
        from libero.libero import benchmark

        suites = benchmark.get_benchmark_dict()
        for task_suite in benchmark.libero_task_map:
            for idx, task in enumerate(suites[task_suite]().tasks):
                yield rlmesh.Variant(
                    f"{task_suite}/{idx}",
                    {"task_suite": task_suite, "task_id": idx},
                    name=task.name,
                    instruction=task.language,
                )

    def make(self, *, task_suite="libero_10", task_id=0, image_size=256, max_episode_steps=None):
        from libero.libero import benchmark, get_libero_path

        max_steps = SUITE_MAX_STEPS[task_suite] if max_episode_steps is None else max_episode_steps
        positive(image_size=image_size, max_episode_steps=max_steps)
        suite = benchmark.get_benchmark_dict()[task_suite]()
        if not 0 <= task_id < len(suite.tasks):
            raise ValueError(f"task_id must be between 0 and {len(suite.tasks) - 1}")
        task = suite.get_task(task_id)
        add_backview()
        env = offscreen(pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file, image_size)
        return LiberoEnv(
            env,
            suite.get_task_init_states(task_id),
            task.language,
            image_size,
            max_steps,
        )
