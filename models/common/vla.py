from contextlib import contextmanager, suppress

import io
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from rlmesh.numpy import Model
import rlmesh.adapters as adapt

def default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

@contextmanager
def action_noise(noise, dtype=None):
    from unittest import mock

    import torch

    real, used = torch.randn, []

    # only the sampler's draw of the noise's shape is the action noise; other draws (e.g. random projections) stay random
    def randn(*size, **kwargs):
        shape = torch.Size(size[0] if len(size) == 1 and not isinstance(size[0], int) else size or kwargs["size"])
        if shape != noise.shape:
            return real(*size, **kwargs)
        used.append(shape)
        return noise.to(dtype or kwargs.get("dtype") or noise.dtype)

    with mock.patch("torch.randn", randn):
        yield
    if not used:
        raise RuntimeError(f"the sampler never drew noise of shape {tuple(noise.shape)}")

def fetch_code(repo, revision):

    def inside(member, path):
        try:
            return tarfile.data_filter(member, path)
        except tarfile.LinkOutsideDestinationError:
            return None

    root = Path.home() / ".cache" / "vla-code" / f"{repo.split('/')[1]}-{revision}"
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://github.com/{repo}/archive/{revision}.tar.gz") as response, tempfile.TemporaryDirectory(dir=root.parent) as staging:
            tarfile.open(fileobj=io.BytesIO(response.read())).extractall(staging, filter=inside)
            # parallel workers race to fetch the same code; the first rename wins
            with suppress(OSError):
                (Path(staging) / root.name).rename(root)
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
    guide = project = correct = rectify = None
    steerable = False

    def predict(self, observation):
        return self.predict_chunk(observation)[0]

    def attending(self):
        """Context manager that captures attention while open (for a whole run); yields a list of per-call probability arrays
        that `attention_maps` turns into the dict below, one predict at a time."""
        raise NotImplementedError(f"{type(self).__name__} has no attention hook")

    def attention_maps(self, kept):
        raise NotImplementedError(f"{type(self).__name__} has no attention hook")

    def attention(self, observation, noise=None):
        """Attention weights of one predict, for interpretability. Returns a dict with
        "ranges": [(start, end, kind), ...] token ranges of the prefix (kinds cam0, cam1, ..., lang, state),
        "grid": patch grid side of one camera (64 tokens -> 8),
        "prefix": (layers, heads, N, N) float16 weights of the backbone over the prefix,
        and optional action-reader tensors, e.g. "cross": (euler_steps, layers, heads, actions, N)."""
        raise NotImplementedError(f"{type(self).__name__} has no attention hook")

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
