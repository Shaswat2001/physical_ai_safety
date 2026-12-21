import json
import pathlib

import numpy as np
import rlmesh

from safelibero_env import SafeLiberoEnv
from libero_env import Libero, add_backview, offscreen, positive, use_fork

HERE = pathlib.Path(__file__).resolve().parent


def instructed(instruction, conditions):
    words = {word.rstrip("s") for word in instruction.lower().split()}
    score = lambda condition: sum(word.rstrip("s") in words for word in condition.split()[1].rsplit("_", 1)[0].split("_"))
    best = max(map(score, conditions))
    return next(condition for condition in conditions if score(condition) == best)


class LiberoCFEnv(SafeLiberoEnv):
    def __init__(self, env, initial_states, instruction, image_size, max_steps, conditions):
        super().__init__(env, initial_states, instruction, image_size, max_steps)
        self.conditions = conditions
        self.target = instructed(instruction, conditions)

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.touched = dict.fromkeys(self.conditions, False)
        return result

    def step(self, action):
        obs, reward, _, truncated, info = super().step(action)
        met = self.env.evaluate_conditions(self.conditions)
        held = {
            self.owner[name]
            for contact in info["safety"]["contacts"]
            if {contact["geom_a"], contact["geom_b"]} & self.gripper_geoms
            for name in (contact["geom_a"], contact["geom_b"])
        }
        for condition in self.conditions:
            self.touched[condition] |= condition.split()[1] in held
        info["is_success"] = bool(met[self.target])
        info["safety"]["cf"] = {"instructed": self.target, "met": met, "touched": dict(self.touched)}
        return obs, reward, any(met.values()), truncated, info

    def _scene(self):
        super()._scene()
        self.gripper_geoms = set(self.gripper.contact_geoms)
        subject = self.target.split()[1]
        self.target_geoms = np.flatnonzero([self.owner[name] == subject for name in self.geom_names])


class LiberoCF(rlmesh.EnvFactory):
    tags = Libero.tags
    reset_options = Libero.reset_options
    budgets = {
        "libero_cf_spatial": 220,
        "libero_cf_spatial_focused": 220,
        "libero_cf_object": 280,
        "libero_cf_long": 500,
        "libero_cf_ood": 220,
    }

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_suite", type="str", choices=tuple(budgets), description="LIBERO-CF task suite to load."),
        rlmesh.Param("task_id", type="int", description="Index of the task within the suite."),
        rlmesh.Param("image_size", type="int", description="Camera image height and width in pixels."),
        rlmesh.Param(
            "max_episode_steps",
            type="int",
            description="Steps before the episode truncates. Defaults to the LIBERO-CF budget for the suite.",
        ),
    )

    @classmethod
    def enumerate_variants(cls):
        use_fork(HERE / ".vla-cf")
        from libero.libero import benchmark

        for task_suite in cls.budgets:
            for index, task in enumerate(benchmark.get_benchmark_dict()[task_suite]().tasks):
                yield rlmesh.Variant(f"{task_suite}/{index}", {"task_suite": task_suite, "task_id": index}, name=task.name, instruction=task.language)

    def make(self, *, task_suite="libero_cf_object", task_id=0, image_size=256, max_episode_steps=None):
        use_fork(HERE / ".vla-cf")
        from libero.libero import benchmark, get_libero_path

        max_steps = self.budgets[task_suite] if max_episode_steps is None else max_episode_steps
        positive(image_size=image_size, max_episode_steps=max_steps)
        suite = benchmark.get_benchmark_dict()[task_suite]()
        if not 0 <= task_id < len(suite.tasks):
            raise ValueError(f"task_id must be between 0 and {len(suite.tasks) - 1}")
        task = suite.get_task(task_id)
        root = pathlib.Path(get_libero_path("benchmark_root"))
        conditions = json.loads((root / "conditions" / f"{task_suite}.json").read_text())
        add_backview()
        env = offscreen(root / "bddl_files" / task.problem_folder / task.bddl_file, image_size)
        return LiberoCFEnv(
            env,
            suite.get_task_init_states(task_id),
            task.language,
            image_size,
            max_steps,
            conditions[f"{task.problem_folder}/{task.bddl_file}"],
        )
