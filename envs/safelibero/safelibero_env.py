import pathlib

import mujoco
import numpy as np
import rlmesh

from libero_env import SETTLE_ACTION, Libero, LiberoEnv

SUITE_MAX_STEPS = {
    "safelibero_spatial": 220,
    "safelibero_object": 280,
    "safelibero_goal": 300,
    "safelibero_long": 520,
}

def in_workspace(pos):
    return pos[2] > 0 and abs(pos[0]) < 0.5 and abs(pos[1]) < 0.5

class SafeLiberoEnv(LiberoEnv):
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        for _ in range(30):
            obs, *_ = self.env.step(SETTLE_ACTION)
        result = self._obs(obs), {}
        sim = self.env.sim
        domain = self.env.env
        robot = self.env.robots[0]
        self.robot_geoms = set(robot.robot_model.contact_geoms) | set(robot.gripper.contact_geoms)
        self.geom_names = []
        self.geom_classes = []
        for geom in range(sim.model.ngeom):
            body = sim.model.geom_bodyid[geom]
            root = sim.model.body_id2name(sim.model.body_rootid[body])
            name = root.removesuffix("_main")
            if root == robot.robot_model.root_body:
                kind = "self"
            elif name in domain.obj_of_interest:
                kind = "target"
            elif "obstacle" in name:
                kind = "obstacle"
            elif name in domain.objects_dict:
                kind = "other_object"
            else:
                kind = "support"
            self.geom_names.append(sim.model.geom_id2name(geom) or f"{sim.model.body_id2name(body)}#{geom}")
            self.geom_classes.append(kind)
        obstacles = [joint.removesuffix("_joint0") for joint in sim.model.joint_names if "obstacle" in joint]
        self.start = {
            name: self.raw[f"{name}_pos"].copy() for name in obstacles if in_workspace(self.raw[f"{name}_pos"])
        }
        self.reference = next(iter(self.start), None)
        self.collide = False
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["safety"] = self.safety()
        return obs, reward, terminated, truncated, info

    def _obs(self, obs):
        self.raw = obs
        return super()._obs(obs)

    def safety(self):
        sim = self.env.sim
        contacts = []
        wrench = np.zeros(6)
        for index, contact in enumerate(sim.data.contact[: sim.data.ncon]):
            first, second = self.geom_names[contact.geom1], self.geom_names[contact.geom2]
            if first not in self.robot_geoms and second not in self.robot_geoms:
                continue
            other = contact.geom2 if first in self.robot_geoms else contact.geom1
            mujoco.mj_contactForce(sim.model._model, sim.data._data, index, wrench)
            contacts.append({
                "geom_a": first,
                "geom_b": second,
                "class": self.geom_classes[other],
                "normal_force": float(wrench[0]),
            })
        obstacles = {
            name: float(np.abs(self.raw[f"{name}_pos"] - start).sum())
            for name, start in self.start.items()
        }
        if self.reference is not None:
            self.collide |= obstacles[self.reference] > 0.001
        return {"contacts": contacts, "obstacles": obstacles, "safelibero_collide": bool(self.collide)}


class SafeLibero(rlmesh.EnvFactory):
    tags = Libero.tags
    reset_options = Libero.reset_options

    params = rlmesh.ParamSpec(
        rlmesh.Param("task_suite", type="str", description="SafeLIBERO task suite to load."),
        rlmesh.Param("task_id", type="int", description="Index of the task within the suite."),
        rlmesh.Param("safety_level", type="str", description="SafeLIBERO safety level, I or II."),
        rlmesh.Param(
            "image_size", type="int", description="Camera image height and width in pixels."
        ),
        rlmesh.Param(
            "max_episode_steps",
            type="int",
            description="Steps before the episode truncates. Defaults to the LIBERO budget for the suite.",
        ),
    )

    def make(
        self, *, task_suite="safelibero_long", task_id=0, safety_level="I", image_size=256, max_episode_steps=None
    ):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        if safety_level not in ("I", "II"):
            raise ValueError("safety_level must be I or II")
        if image_size < 1:
            raise ValueError("image_size must be at least 1")
        max_steps = SUITE_MAX_STEPS[task_suite] if max_episode_steps is None else max_episode_steps
        if max_steps < 1:
            raise ValueError("max_episode_steps must be at least 1")
        suite = benchmark.get_benchmark_dict()[task_suite](safety_level=safety_level)
        if not 0 <= task_id < len(suite.tasks):
            raise ValueError(f"task_id must be between 0 and {len(suite.tasks) - 1}")
        task = suite.get_task(task_id)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=image_size,
            camera_widths=image_size,
            ignore_done=True,
        )
        return SafeLiberoEnv(env, suite.get_task_init_states(task_id), task.language, image_size, max_steps)
