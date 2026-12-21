from contextlib import contextmanager

import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from rlmesh.numpy import Model
import rlmesh.adapters as adapt

def default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def fetch_code(repo, revision):

    def inside(member, path):
        try:
            return tarfile.data_filter(member, path)
        except tarfile.LinkOutsideDestinationError:
            return None

    root = Path.home() / ".cache" / "vla-code" / f"{repo.split('/')[1]}-{revision}"
    if not root.exists():
        with urllib.request.urlopen(f"https://github.com/{repo}/archive/{revision}.tar.gz") as response:
            tarfile.open(fileobj=io.BytesIO(response.read())).extractall(root.parent, filter=inside)
    return root

def libero_action(**gripper):
    return adapt.Action(
        adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
        adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
        adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, **gripper),
    )

def gr1_spec(image, parts=("left_arm", "right_arm", "left_hand", "right_hand", "waist")):
    roles = {
        "left_arm": (adapt.JOINT_POS, adapt.ACTION_JOINT_POS, adapt.LEFT_ARM, 7),
        "right_arm": (adapt.JOINT_POS, adapt.ACTION_JOINT_POS, adapt.RIGHT_ARM, 7),
        "left_hand": (adapt.GRIPPER_POS, adapt.ACTION_GRIPPER, adapt.LEFT_ARM, 6),
        "right_hand": (adapt.GRIPPER_POS, adapt.ACTION_GRIPPER, adapt.RIGHT_ARM, 6),
        "waist": (adapt.JOINT_POS, adapt.ACTION_JOINT_POS, adapt.TORSO, 3),
    }
    return adapt.ModelSpec(
        input={"image": image, **{name: adapt.State(roles[name][0], part=roles[name][2]) for name in parts}, "prompt": adapt.Text(adapt.INSTRUCTION)},
        output=adapt.Action(*(adapt.Actuator(roles[name][1], part=roles[name][2], dim=roles[name][3]) for name in parts)),
    )

def gr1_state(observation, parts=("left_arm", "right_arm", "left_hand", "right_hand", "waist")):
    return np.concatenate([np.concatenate([np.sin(observation[part]), np.cos(observation[part])]) for part in parts])

def unnormalize(actions, stats):
    low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
    mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)))
    actions = np.clip(actions[..., : len(low)], -1, 1)
    return np.where(mask, (actions + 1) / 2 * (high - low) + low, actions).astype(np.float32)

class VLA(Model):
    guide = project = correct = rectify = intervene = None
    steerable = False

    def predict(self, observation):
        return self.predict_chunk(observation)[0]

    def projection(self, real, scale, dt):
        real, scale = np.asarray(real, dtype=np.float64), np.asarray(scale, dtype=np.float64)
        return (self.project(real) - real)[:, :3] / scale[:, :3] / dt

    def correction(self, real, scale, velocity, time, rising=False):
        shift = np.asarray(self.correct(real, scale, float(np.linalg.norm(velocity)), 1 - time if rising else time))
        return -shift if rising else shift

    @contextmanager
    def guiding(self, *patches):
        if self.guide is None and self.project is None and self.correct is None:
            patches = ()
        saved = []
        try:
            for target, name, value in patches:
                saved.append((target, name, getattr(target, name)))
                setattr(target, name, value)
            yield
        finally:
            for target, name, value in reversed(saved):
                setattr(target, name, value)

    @contextmanager
    def intervening(self, module, select=slice(None)):
        def edit(_, args):
            hidden = args[0].clone()
            hidden[:, select] = self.intervene(hidden[:, select])
            return (hidden, *args[1:])

        handle = None
        if self.intervene is not None:
            getattr(self.intervene, "start", lambda: None)()
            handle = module.register_forward_pre_hook(edit)
        try:
            yield
        finally:
            if handle is not None:
                handle.remove()
