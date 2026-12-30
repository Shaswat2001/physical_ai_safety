import itertools
from contextlib import contextmanager

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, eager, libero_action, patched, recorded_text

class MolmoAct2(VLA):
    execution_horizon = 10
    steerable = True
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=378, allow_upscale=True),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=378, allow_upscale=True),
            "state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
            ),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=libero_action(range=(-1.0, 1.0)),
    )

    def load(self, checkpoint="allenai/MolmoAct2-LIBERO", revision="0d24a92bd1faf321ef497c3bbd5681af97c65aa2", norm_tag="libero", steps=10):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path = snapshot_download(checkpoint, revision=revision)
        device = default_device()
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, extra_special_tokens={})
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
        ).to(device).eval()
        self.norm_tag, self.steps = norm_tag, steps
        print(f"molmoact2: loaded {checkpoint}@{revision[:7]} on {device}")

    def inputs(self, observation):
        from PIL import Image

        return dict(
            processor=self.processor,
            images=[Image.fromarray(observation["image"]), Image.fromarray(observation["wrist_image"])],
            task=observation["prompt"],
            state=np.asarray(observation["state"], dtype=np.float32),
            norm_tag=self.norm_tag,
            inference_action_mode="continuous",
            enable_depth_reasoning=False,
            num_steps=self.steps,
            normalize_language=True,
        )

    @contextmanager
    def attending(self):
        """Capture the language model's self-attention (eager path) and the action expert's cross-attention from the action tokens to the
        cached prompt at every Euler step. Prompt positions are reordered to [global crop of image 1 ; global crop of image 2 ; the rest]
        (Molmo tiles each image into a low-res global crop plus high-res crops, with row-separator tokens; the global crops are drawn)."""
        import torch
        from importlib import import_module

        kept, model, expert, state = [], self.model, self.model.model._require_action_expert(), {}
        config, modeling, processor = model.config, import_module(type(model).__module__), self.processor
        cross_class, graphs = type(expert.blocks[0].cross_attn), model.model.action_cuda_graph_manager
        cross_attention, set_enabled = cross_class._attention, graphs.set_enabled

        class Recording:
            """The processor, also keeping the prompt's token ids."""

            def __call__(self, *args, **kwargs):
                out = processor(*args, **kwargs)
                ids = out["input_ids"][0].cpu()
                starts = torch.nonzero((ids == config.image_start_token_id) | (ids == config.low_res_image_start_token_id)).flatten().tolist()
                ends = torch.nonzero(ids == config.image_end_token_id).flatten().tolist()
                blocks = [(s, next(e for e in ends if e > s)) for s in starts]
                # tiled images open with a low-res global crop; single-crop images have one block, which is the whole view
                first = [(s, e) for s, e in blocks if ids[s] == config.low_res_image_start_token_id] or blocks
                cameras = [torch.nonzero(ids[s:e] == config.image_patch_id).flatten() + s for s, e in first]
                rows = [int((ids[s:e] == config.image_col_id).sum()) for s, e in first]
                rest = torch.ones(len(ids), dtype=torch.bool)
                for cam in cameras:
                    rest[cam] = False
                state["order"] = torch.cat([*cameras, torch.nonzero(rest).flatten()])
                state["views"], state["rows"] = [len(cam) for cam in cameras], rows
                return out

            def __getattr__(self, name):
                return getattr(processor, name)

        def attention(attn, q, k, v, *, attn_mask=None):
            scores = (q.transpose(1, 2).float() @ k.transpose(1, 2).float().transpose(-1, -2)) * attn.head_dim**-0.5
            if attn_mask is not None:
                scores = scores + attn_mask.float()
            order = state["order"].to(scores.device)
            kept.append(scores.softmax(-1)[0][:, :, order].to("cpu", torch.float16).numpy())
            return cross_attention(attn, q, k, v, attn_mask=attn_mask)

        configs = [config, *(value for value in vars(config).values() if hasattr(value, "_attn_implementation"))]
        patches = [(modeling, "eager_attention_forward", recorded_text(kept, modeling.eager_attention_forward, state, "MolmoAct2Attention")),
                   (cross_class, "_attention", attention), (self, "processor", Recording()), (graphs, "set_enabled", lambda enabled: set_enabled(False))]
        self._layout = state  # filled by the recorders at the first predict; read by attention_maps while the capture is open
        with eager(*configs), patched(*patches):
            yield kept

    def attention_maps(self, kept):
        views, rows = self._layout["views"], self._layout["rows"]
        prefix = np.stack([p for p in kept if p.shape[-1] == p.shape[-2]])
        cross = np.stack([p for p in kept if p.shape[-1] != p.shape[-2]])
        cross = cross.reshape(self.steps, -1, *cross.shape[1:])
        n, bounds = prefix.shape[-1], np.cumsum([0, *views])
        row = cross[-1, -1].astype(np.float32).mean(0)[0]
        return {
            "ranges": [*((int(bounds[i]), int(bounds[i + 1]), f"cam{i}") for i in range(len(views))), (int(bounds[-1]), n, "lang")],
            "grid": views[0] // rows[0] if rows[0] else int(np.sqrt(views[0])),  # shortcut: assumes a square global crop when row tokens are off
            "prefix": prefix,
            "cross": cross,
            "action0": row / row.sum(),
        }

    def denoiser(self, observation):
        import torch

        stats, expert = self.model._get_robot_stats(), self.model.model._require_action_expert()
        velocity, calls = expert.forward_with_context, []

        def capture(actions, timesteps, **kwargs):
            calls.append((timesteps, kwargs))
            return torch.zeros_like(actions)

        expert.forward_with_context = capture
        try:
            self.model.predict_action(**self.inputs(observation), enable_cuda_graph=False)
        finally:
            expert.forward_with_context = velocity
        config, device, width = self.model.config, self.model.device, stats.get_action_dim(self.norm_tag)
        zero = np.zeros((1, width), dtype=np.float32)
        offset = stats.unnormalize_action(zero, self.norm_tag)
        scale = torch.as_tensor(stats.unnormalize_action(zero + 1, self.norm_tag) - offset, device=device)
        offset = torch.as_tensor(offset, device=device)
        keep = (torch.arange(config.max_action_dim, device=device) < width).float()

        def run(noise):
            # keep is float32, so x stays float32 between steps; the expert's weights need its own dtype
            dtype, x = expert.action_embed.weight.dtype, noise * keep
            for t, kwargs in calls:
                x = (x + velocity(x.to(dtype), t, **kwargs).float() / len(calls)) * keep
            return x[0, :, :width].float().clamp(-1, 1) * scale + offset

        return run, torch.randn((1, config.max_action_horizon, config.max_action_dim), device=device)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        stats, expert = self.model._get_robot_stats(), self.model.model._require_action_expert()
        velocity, ticks = expert.forward_with_context, itertools.count()

        def real_units(x):
            x = x[0, :, :7].float().cpu().numpy()
            real, one, zero = (stats.unnormalize_action(a, self.norm_tag) for a in (x, np.ones_like(x), np.zeros_like(x)))
            return real, one - zero

        def steered(actions, timesteps, **kwargs):
            v = velocity(actions, timesteps, **kwargs)
            tick = next(ticks)
            if self.guide is not None:
                real, scale = real_units(actions + (1 - tick / self.steps) * v)
                grad = torch.as_tensor(self.guide(real) * scale, dtype=v.dtype, device=v.device)
                v[0, :, :7] -= grad.clamp(-clip, clip)
            if self.correct is not None:
                real, scale = real_units(actions + (1 - tick / self.steps) * v)
                correction = self.correction(real, scale, v[0, :, :7].float().cpu().numpy(), tick / self.steps, rising=True)
                v[0, :, :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                noisy = (actions + v / self.steps)[0, :, :7].float().cpu().numpy()
                offset, scale = real_units(torch.zeros_like(actions))
                v[0, :, :3] += torch.as_tensor(self.projection(offset + scale * noisy, scale, 1 / self.steps), dtype=v.dtype, device=v.device)
            return v

        with self.guiding((expert, "forward_with_context", steered)), torch.inference_mode():
            out = self.model.predict_action(**self.inputs(observation), enable_cuda_graph=self.guide is None and self.project is None and self.correct is None)
        actions = out.actions.float().cpu().numpy() if torch.is_tensor(out.actions) else np.asarray(out.actions)
        return actions.reshape(-1, 7).astype(np.float32)

    def reads_pixels(self, module):
        return module is self.model.model.vision_backbone.image_vit.patch_embedding

    def views(self, x, side=14):
        """(crops, patches, side * side * 3) to images. Each camera is one low-res view of the whole image, then its high-res crops (which
        are left out unless they are the whole image too)."""
        crops, count, _ = x.shape
        grid = int(count**0.5)
        images = x.view(crops, grid, grid, side, side, 3).permute(0, 5, 1, 3, 2, 4).reshape(crops, 3, grid * side, grid * side)
        per_camera = crops // self.cameras
        if per_camera > 2:
            raise NotImplementedError(f"{per_camera} crops per camera")
        return images.view(self.cameras, per_camera, *images.shape[1:]).sum(1)
