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

def as_images(x, cameras, merge=2):
    """The input of an RGB convolution as (views, channels, height, width). Qwen-VL encoders read loose patches (patches, channels, time,
    side, side), camera after camera, in blocks of merge x merge; their time axis repeats the same frame, so it is summed (for gradients)."""
    if x.ndim == 4:
        return x
    count, channels, _, side, _ = x.shape
    grid = round((count / cameras) ** 0.5)
    if grid**2 * cameras != count:
        raise NotImplementedError(f"{count} patches are not {cameras} square images")
    blocks = x.sum(2).view(cameras, grid // merge, grid // merge, merge, merge, channels, side, side)
    return blocks.permute(0, 5, 1, 3, 6, 2, 4, 7).reshape(cameras, channels, grid * side, grid * side)

@contextmanager
def gradients():
    """Makes every torch.no_grad, inference_mode and autocast a no-op, also those vendor code applied as decorators. Autocast because
    gradients in bfloat16 are wrong; the weights have to be float32 too (VLA.full_precision), and code that casts to torch.bfloat16
    by name gets float32. TF32, on by default for convolutions, computes float32 with about 3 digits: off too. torch.compile is off:
    Being-H05's compiled attention does not build in float32."""
    from unittest import mock

    import torch
    import torch._dynamo

    noop = {"__enter__": lambda self: None, "__exit__": lambda self, *exc: None}
    with mock.patch.multiple(torch.no_grad, **noop), mock.patch.multiple(torch.inference_mode, **noop), mock.patch.multiple(torch.autocast, **noop), mock.patch.object(torch, "bfloat16", torch.float32), mock.patch.object(torch._dynamo.config, "disable", True), patched((torch.backends.cudnn, "allow_tf32", False), (torch.backends.cuda.matmul, "allow_tf32", False)), torch.enable_grad():
        yield

@contextmanager
def pixel_leaves(reads_pixels, push=None, offload=False):
    """Yields the image tensors entering the vision encoders (the inputs of the modules that `reads_pixels` picks), each made a leaf
    that gradients can be taken for. `push(leaf, i)` returns what to add to the i-th one. `offload` keeps what the backward pass needs,
    except the weights, in CPU memory: slower, for models whose graph does not fit on the GPU."""
    import torch
    from torch.nn.modules.module import register_module_forward_pre_hook

    leaves, weights = [], set()

    def hook(module, inputs):
        for weight in module.parameters(recurse=False):  # only the pixels' gradient is needed; the weights' would cost memory
            weight.requires_grad_(False)
            weights.add(weight.untyped_storage().data_ptr())
        if not reads_pixels(module):
            return None
        leaf = inputs[0].detach()
        if push is not None:
            leaf = leaf + push(leaf, len(leaves)).to(leaf)
        leaves.append(leaf.requires_grad_())
        leaf.encoder = module  # some models encode their cameras in separate calls: the views of one encoder belong together
        return (leaf, *inputs[1:])

    def pack(x):
        return (x.device, x if x.untyped_storage().data_ptr() in weights else x.cpu())

    handle = register_module_forward_pre_hook(hook)
    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved[1].to(saved[0])) if offload else nullcontext():
            yield leaves
    finally:
        handle.remove()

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
    offload = False  # see pixel_leaves
    cameras, view = 2, 1.0  # cameras it sees; side of the centre crop it sees of each, as a share of the image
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

    def full_precision(self, depth=3):
        """Turns the weights to float32, for good. In bfloat16 SmolVLA's saliency maps correlated only 0.53 with the float32 ones."""
        import torch

        def modules(value, depth):
            if isinstance(value, torch.nn.Module):
                yield value
            elif depth and hasattr(value, "__dict__"):
                for child in list(vars(value).values()):
                    yield from modules(child, depth - 1)

        for parent in modules(self, depth):
            parent.float()
            for module in parent.modules():
                if vars(module).get("dtype") is torch.bfloat16:  # modules that cast their input to a dtype they were built with
                    module.dtype = torch.float32
                config = getattr(module, "config", None)
                if getattr(config, "_attn_implementation", None) == "flash_attention_2":  # has no float32
                    config._attn_implementation = "sdpa"

    def differentiable_chunk(self, observation):
        """The predicted chunk in action units as a tensor still connected to the pixels (inside `gradients`)."""
        run, noise = self.denoiser(observation)
        return run(noise)

    def head_chunk(self, observation, head, post):
        """differentiable_chunk of a model without a sampler: what `head.predict_action` returned during a predict, through `post`, which
        turns a normalised (steps, dims) array into action units and is linear."""
        import torch

        predict, kept = head.predict_action, []

        def recorded(*args, **kwargs):
            kept.append(predict(*args, **kwargs))
            return kept[-1]

        with patched((head, "predict_action", recorded)):
            self.predict_chunk(observation)
        x = kept[-1][0].float()
        zero = np.zeros(tuple(x.shape), np.float32)
        offset = post(zero)
        scale, offset = (torch.as_tensor(np.asarray(value, np.float32), device=x.device) for value in (post(zero + 1) - offset, offset))
        return x * scale + offset

    def reads_pixels(self, module):
        import torch

        return isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)) and module.in_channels == 3

    def views(self, x):
        """The input of a module that reads pixels as (views, channels, height, width), cameras first."""
        return as_images(x, self.cameras)

    def planned(self, observation, push=None, seed=0):
        """What the executed part of the chunk commands, as a differentiable tensor (x, y, z summed over its steps, mean gripper; action
        units), with the image tensors it came from. The sampler's noise is fixed by `seed`; `push` moves the pixels (see pixel_leaves)."""
        import torch

        torch.manual_seed(seed)
        with pixel_leaves(self.reads_pixels, push, self.offload) as leaves:
            chunk = self.differentiable_chunk(observation)[: self.execution_horizon]
        if not leaves:
            raise NotImplementedError(f"{type(self).__name__}: no module read pixels")
        return torch.cat([chunk[:, :3].sum(0), chunk[:, 6:7].mean(0)]), leaves

    def plan_gradients(self, observation, spread, seed):
        """Gradients of the four parts of the plan (see `planned`) with noise of `spread` times their value range added to the images:
        a list over the parts of a list over the vision encoders of (views, channels, height, width) tensors on the CPU."""
        import torch

        generator, out = torch.Generator().manual_seed(seed), []

        def noise(leaf, i):
            shape = (*leaf.shape[:2], 1, *leaf.shape[3:]) if leaf.ndim == 5 else leaf.shape  # Qwen-VL repeats a frame along time
            return spread * (leaf.max() - leaf.min()) * torch.randn(shape, generator=generator).to(leaf)

        with gradients():
            plan, leaves = self.planned(observation, noise if spread else None, seed)
            for i in range(len(plan)):
                encoders = {}
                for leaf, grad in zip(leaves, torch.autograd.grad(plan[i], leaves, retain_graph=i < len(plan) - 1)):
                    encoders.setdefault(leaf.encoder, []).append(grad.float().cpu())
                out.append([self.views(torch.cat(grads)) for grads in encoders.values()])
        return out

    def saliency(self, observation, cells=16, samples=5, spread=0.1):
        """One map per part of the plan, {"x", "y", "z", "gripper", "xyz"}: (cameras, cells, cells) float32 over the whole camera image, the
        root mean square over each cell of that part's gradient with respect to the pixels. "xyz" is the length of the three position
        gradients together. SmoothGrad: the gradients are averaged, with their signs, over `samples` noisy copies of the images, each with
        its own sampler noise. samples=1, spread=0 is the plain gradient."""
        import torch

        total = None
        for sample in range(samples):
            grads = self.plan_gradients(observation, spread, sample)
            total = grads if total is None else [[a + b for a, b in zip(*parts)] for parts in zip(total, grads)]
        maps = {}
        for name, encoders in zip(("x", "y", "z", "gripper"), total):
            maps[name] = 0
            for grad in encoders:
                if len(grad) < self.cameras:
                    raise RuntimeError(f"an encoder read {len(grad)} images, expected {self.cameras}")
                maps[name] = maps[name] + self.in_cells((grad[: self.cameras] / samples).square().sum(1, keepdim=True), cells)
        maps["xyz"] = maps["x"] + maps["y"] + maps["z"]
        return {name: value.sqrt().numpy() for name, value in maps.items()}

    def in_cells(self, views, cells):
        """(cameras, 1, height, width) of what the model sees to the (cameras, cells, cells) means over the whole camera images."""
        import torch

        margin = round(views.shape[-1] * (1 / self.view - 1) / 2)
        return torch.nn.functional.adaptive_avg_pool2d(torch.nn.functional.pad(views, [margin] * 4), cells)[:, 0]

    def seen(self, observation):
        """What each vision encoder read, in the layout the gradients are put in: a list of (views, channels, height, width) tensors."""
        import torch

        encoders = {}
        with gradients(), torch.set_grad_enabled(False):
            for leaf in self.planned(observation)[1]:
                encoders.setdefault(leaf.encoder, []).append(leaf.float().cpu())
        return [self.views(torch.cat(leaves)) for leaves in encoders.values()]

    def layout_check(self, observation, images, cells=16):
        """Lowest correlation, over cameras and encoders, between the brightness of the camera images and of what the encoder read, cell
        by cell: close to 1 when maps are drawn where the model looked."""
        import torch

        scores = []
        for views in self.seen(observation):
            read = self.in_cells(views[: self.cameras].mean(1, keepdim=True), cells)
            inside = self.in_cells(torch.ones_like(views[: self.cameras, :1]), cells)
            for camera, image in enumerate(list(images)[: self.cameras]):
                real = torch.nn.functional.adaptive_avg_pool2d(torch.tensor(np.asarray(image)).float().mean(-1)[None], cells)[0]
                whole = inside[camera] > 0.99
                scores.append(torch.corrcoef(torch.stack([read[camera][whole], real[whole]]))[0, 1].item())
        return min(scores)

    def gradient_check(self, observation, tolerance=0.1, sizes=(1e-3, 3e-4, 1e-4, 3e-5, 1e-5)):
        """(measured, predicted, size): change of the planned position when the pixels are pushed along its own gradient, by `size` of
        their spread: measured by running the model, predicted by the gradient. The first size where they agree within `tolerance`, else
        the last. A sharply bending model (GR00T) only agrees at small sizes; one in low precision at none."""
        import torch

        with gradients():
            plan, leaves = self.planned(observation)
            direction = (plan[:3] / plan[:3].norm()).detach()
            grads = torch.autograd.grad(plan[:3] @ direction, leaves)
            unit = torch.cat([leaf.detach().flatten() for leaf in leaves]).std() / torch.cat([g.flatten() for g in grads]).abs().max()
            slope = sum((g.float().square() * unit).sum().item() for g in grads)
            with torch.set_grad_enabled(False):
                for size in sizes:
                    up, down = (self.planned(observation, lambda leaf, i: sign * size * unit * grads[i])[0][:3] @ direction for sign in (1, -1))
                    measured, predicted = ((up - down) / 2).item(), size * slope
                    if abs(measured - predicted) <= tolerance * predicted:
                        break
        return measured, predicted, size

    def projection(self, real, scale, dt):
        real, scale = np.asarray(real, dtype=np.float64), np.asarray(scale, dtype=np.float64)
        return (self.project(real) - real)[:, :3] / scale[:, :3] / dt

    def correction(self, real, scale, velocity, time, rising=False):
        shift = np.asarray(self.correct(real, scale, float(np.linalg.norm(velocity)), 1 - time if rising else time))
        return -shift if rising else shift

    def guiding(self, *patches):
        return patched(*(patches if self.guide is not None or self.project is not None or self.correct is not None else ()))
