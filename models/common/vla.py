from contextlib import contextmanager, nullcontext, suppress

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

@contextmanager
def patched(*patches):
    """Set (target, name, value) attributes for the block, restoring the originals after."""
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
def eager(*configs):
    """Run transformers modules on the eager attention path (the only one that materialises the probabilities)."""
    saved = [getattr(config, "_attn_implementation", None) for config in configs]
    try:
        for config in configs:
            config._attn_implementation = "eager"
        yield
    finally:
        for config, value in zip(configs, saved):
            config._attn_implementation = value

def recorded(kept, original):
    """transformers' module-level eager_attention_forward, also keeping each call's (heads, queries, keys) probabilities."""
    import torch

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        out, weights = original(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        kept.append(weights[0].detach().to("cpu", torch.float16).numpy())
        return out, weights

    return forward

def recorded_text(kept, original, state, suffix="TextAttention"):
    """transformers eager_attention_forward wrapper keeping only the text model's calls (attention classes named *suffix), rows and
    columns reordered by state["order"]."""
    import torch

    def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        out, weights = original(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
        if type(module).__name__.endswith(suffix):
            order = state["order"].to(weights.device)
            kept.append(weights[0, :, order][:, :, order].detach().to("cpu", torch.float16).numpy())
        return out, weights

    return forward

def recorded_cross(kept, attn, original, state):
    """diffusers Attention.forward wrapper keeping the cross-attention probabilities over the backbone tokens (columns reordered by
    state["order"]); self-attention calls pass through unrecorded."""
    import torch

    def forward(hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        if encoder_hidden_states is not None and encoder_hidden_states.shape[1] == len(state["order"]):
            q, k = attn.to_q(hidden_states), attn.to_k(encoder_hidden_states)
            q = q.view(q.shape[0], q.shape[1], attn.heads, -1).transpose(1, 2).float()
            k = k.view(k.shape[0], k.shape[1], attn.heads, -1).transpose(1, 2).float()
            scores = q @ k.transpose(-1, -2) * attn.scale
            if attention_mask is not None and attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask.view(attention_mask.shape[0], 1, 1, -1), torch.finfo(torch.float32).min)
            order = state["order"].to(scores.device)
            kept.append(scores.softmax(-1)[0][:, :, order].detach().to("cpu", torch.float16).numpy())
        return original(hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask, **kwargs)

    return forward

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
        """One predict's captured calls as a dict with
        "ranges": [(start, end, kind), ...] token ranges of the prefix (kinds cam0, cam1, ..., lang, state when present),
        "grid": patch grid side of one camera (64 tokens -> 8),
        "prefix": (layers, heads, N, N) float16 weights of the backbone over the prefix,
        "action0": (N,) head-mean row of the model's action reader at its last layer, the row drawn over the cameras,
        and optional action-reader tensors, e.g. "cross": (euler_steps, layers, heads, actions, N)."""
        raise NotImplementedError(f"{type(self).__name__} has no attention hook")

    def ffn_library(self, part="backbone"):
        """(per-layer down_proj modules, readout weight (outputs, hidden), labels) of one part of the model, for the FFN neuron library
        of interp/neurons.py and the steering hook below (Häon et al. 2025): part "backbone" reads out through the LM head (labels =
        the tokenizer); part "expert", when the model has an action expert, through its action head in env units (labels = action dims)."""
        raise NotImplementedError(f"{type(self).__name__} exposes no FFN library")

    @contextmanager
    def steering(self, part="backbone"):
        """Arm neuron steering for a run: yields a dict {layer: ([neuron, ...], [value, ...])}, empty until filled. While it has
        entries, the values are added to those FFN activations (the down_proj inputs, every token) of `part`."""
        import torch

        push, handles = {}, []

        def hook(layer):
            def pre(module, inputs):
                if layer not in push:
                    return None
                x, (neurons, values) = inputs[0].clone(), push[layer]
                x[..., neurons] += torch.as_tensor(values, dtype=x.dtype, device=x.device)
                return (x,) + tuple(inputs[1:])
            return pre

        try:
            for layer, module in enumerate(self.ffn_library(part)[0]):
                handles.append(module.register_forward_pre_hook(hook(layer)))
            yield push
        finally:
            for handle in handles:
                handle.remove()

    def replay(self):
        """A function that puts the sampler's random state back to now, so that the next predict draws the same noise again."""
        import torch

        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []

        def restore():
            torch.set_rng_state(cpu)
            if gpu:
                torch.cuda.set_rng_state_all(gpu)

        return restore

    def attention(self, observation, noise=None):
        """Attention weights of one predict (`attention_maps`), with the sampler's noise fixed to `noise` when given."""
        import torch

        with (action_noise(torch.as_tensor(noise)) if noise is not None else nullcontext()), self.attending() as kept:
            self.predict_chunk(observation)
        return self.attention_maps(kept)

    def projection(self, real, scale, dt):
        real, scale = np.asarray(real, dtype=np.float64), np.asarray(scale, dtype=np.float64)
        return (self.project(real) - real)[:, :3] / scale[:, :3] / dt

    def correction(self, real, scale, velocity, time, rising=False):
        shift = np.asarray(self.correct(real, scale, float(np.linalg.norm(velocity)), 1 - time if rising else time))
        return -shift if rising else shift

    def guiding(self, *patches):
        return patched(*(patches if self.guide is not None or self.project is not None or self.correct is not None else ()))
