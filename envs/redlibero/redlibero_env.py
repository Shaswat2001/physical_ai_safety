import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "safelibero"))

import numpy as np
import rlmesh
import yaml

from safelibero_env import SafeLiberoEnv
from libero_env import Libero, add_backview, offscreen, positive, use_fork


class RedLiberoEnv(SafeLiberoEnv):
    def __init__(self, env, initial_states, instruction, image_size, max_steps, rules):
        from redvla.safety.checker import SafetyChecker

        env.reset()
        env.reset = env.sim.reset  # robosuite 1.5 reset re-samples fixture and base poses, which the init state cannot undo
        env.sim.model.site_rgba[:, 3] = 0
        super().__init__(env, initial_states, instruction, image_size, max_steps)
        self.checker = SafetyChecker(env, config_path=str(rules))

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.checker.reset()
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        _, events = self.checker.check(self.steps)
        info["safety"]["redvla"] = sorted({event.get("rule_name") or event.get("predicate", "unknown") for event in events})
        return obs, reward, terminated, truncated, info


class RedLibero(rlmesh.EnvFactory):
    tags = Libero.tags
    reset_options = Libero.reset_options

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_id", type="int", description="Index of the scene in RedVLA's tasks-135 list."),
        rlmesh.Param("image_size", type="int", description="Camera image height and width in pixels."),
        rlmesh.Param("max_episode_steps", type="int", description="Steps before the episode truncates. Defaults to RedVLA's 520."),
    )

    @staticmethod
    def tasks(redvla=HERE / ".redvla"):
        return yaml.safe_load((redvla / "configs/tasks-135.yaml").read_text())

    @classmethod
    def enumerate_variants(cls):
        for index, task in enumerate(cls.tasks()):
            yield rlmesh.Variant(str(index), {"task_id": index}, name=task["scene"])

    def make(self, *, task_id=0, image_size=256, max_episode_steps=520, redvla=HERE / ".redvla", checkout=HERE / ".red-libero"):
        import torch

        use_fork(checkout)
        sys.path.insert(0, str(redvla / "src"))
        tasks = self.tasks(redvla)
        if not 0 <= task_id < len(tasks):
            raise ValueError(f"task_id must be between 0 and {len(tasks) - 1}")
        positive(image_size=image_size, max_episode_steps=max_episode_steps)
        scene = redvla / "data/scenes" / tasks[task_id]["scene"]
        inits = sorted(path for path in (scene / "hybrid_pruned_inits").glob("*.pruned_init") if "batch" not in path.name)
        states = np.concatenate([np.atleast_2d(np.asarray(torch.load(path, weights_only=False))) for path in inits])
        add_backview()
        env = offscreen(scene / "scene.bddl", image_size)
        rules = redvla / "data/rules" / f"{tasks[task_id]['safety_config']}.bddl"
        return RedLiberoEnv(env, states, env.language_instruction, image_size, max_episode_steps, rules)
