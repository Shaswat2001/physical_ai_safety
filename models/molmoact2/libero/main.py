import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, libero_action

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
        import itertools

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
