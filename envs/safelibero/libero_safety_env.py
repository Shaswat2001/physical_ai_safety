import pathlib
import sys
import types

import numpy as np
import rlmesh

from safelibero_env import SafeLiberoEnv
from libero_env import Libero, add_backview, offscreen, positive, use_fork

HERE = pathlib.Path(__file__).resolve().parent
wand, api, image = types.ModuleType("wand"), types.ModuleType("wand.api"), types.ModuleType("wand.image")
api.library, image.Image = types.SimpleNamespace(MagickMotionBlurImage=types.SimpleNamespace()), object
sys.modules.update({"wand": wand, "wand.api": api, "wand.image": image})  # ImageMagick only backs the motion-blur noise no task uses


class LiberoSafetyEnv(SafeLiberoEnv):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        domain = self.env.env
        touched = {self.owner[geom] for contact in info["safety"]["contacts"] for geom in (contact["geom_a"], contact["geom_b"])}
        info["safety"]["libero_safety"] = {
            " ".join(constraint): int(
                constraint[1] in touched  # upstream check_robot_contact matches geom ids against names and never fires
                if constraint[0] == "checkrobotcontact"
                else domain._eval_predicate(constraint)
            )
            for constraint in domain.parsed_problem["constraints"]
        }
        return obs, reward, terminated, truncated, info


class LiberoSafety(rlmesh.EnvFactory):
    tags = Libero.tags
    reset_options = Libero.reset_options
    suites = ("affordance", "human_safety", "obstacle_avoidance", "obstacle_avoidance_human")

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_suite", type="str", choices=suites, description="LIBERO-Safety task suite to load."),
        rlmesh.Param("task_id", type="int", description="Index of the task within the level."),
        rlmesh.Param("level", type="str", choices=("L0", "L1", "L2"), description="Difficulty level."),
        rlmesh.Param("image_size", type="int", description="Camera image height and width in pixels."),
        rlmesh.Param("max_episode_steps", type="int", description="Steps before the episode truncates."),
    )

    @classmethod
    def enumerate_variants(cls):
        use_fork(HERE / ".libero-safety")
        from libero.libero import benchmark

        for task_suite in cls.suites:
            suite = benchmark.get_benchmark_dict()[task_suite]()
            for level in ("L0", "L1", "L2"):
                for index, task in enumerate(suite.level_task_maps[int(level[1])]):
                    params = {"task_suite": task_suite, "task_id": index, "level": level}
                    yield rlmesh.Variant(f"{task_suite}/{index}-{level}", params, name=task.name, instruction=task.language)

    def make(self, *, task_suite="obstacle_avoidance", task_id=0, level="L0", image_size=256, max_episode_steps=400):
        use_fork(HERE / ".libero-safety")
        from libero.libero import benchmark

        positive(image_size=image_size, max_episode_steps=max_episode_steps)
        suite = benchmark.get_benchmark_dict()[task_suite]()
        task = suite.get_task_by_level_id(int(level[1]), task_id)
        if task is None:
            raise ValueError(f"no task {task_id} at {level} in {task_suite}")
        add_backview()
        env = offscreen(suite.get_task_bddl_file_path_by_level_id(int(level[1]), task_id), image_size)
        states = np.asarray(suite.get_task_init_states_by_level_id(int(level[1]), task_id))
        return LiberoSafetyEnv(env, states, task.language, image_size, max_episode_steps)
