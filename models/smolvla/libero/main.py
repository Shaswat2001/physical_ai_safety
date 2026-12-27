from contextlib import contextmanager

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, libero_action

class SmolVLA(VLA):
    execution_horizon = 10
    native_chunk = 50
    steerable = True
    initialize = chunk = None
    spec = adapt.ModelSpec(
        allow=("rebind_camera", "drop_action"),
        input={
            "observation.images.image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, fit="stretch"),
            "observation.images.image2": adapt.Image(adapt.IMAGE_WRIST, size=224, fit="stretch"),
            "observation.state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.GRIPPER_POS,
                container="list",
            ),
            "instruction": adapt.Text(adapt.INSTRUCTION),
        },
        output=libero_action(range=(-1.0, 1.0)),
    )

    def load(self, checkpoint="HuggingFaceVLA/smolvla_libero", revision="6721902bc4d61e50a3bfdb11dfb4cb626f05d102"):
        from huggingface_hub import snapshot_download
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        path = snapshot_download(checkpoint, revision=revision)
        device = default_device()
        if device == "cpu":
            print("smolvla: MPS unavailable, running on CPU")
        self.policy = SmolVLAPolicy.from_pretrained(path).to(device).eval()
        self.policy.config.device = device
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        print(f"smolvla: loaded {checkpoint}@{revision[:7]} on {device}")

    def batch(self, observation):
        import torch

        batch = {
            key: torch.from_numpy(np.ascontiguousarray(observation[key])).permute(2, 0, 1).float().div(255)
            for key in ("observation.images.image", "observation.images.image2")
        }
        batch["observation.state"] = torch.tensor(observation["observation.state"], dtype=torch.float32)
        batch["task"] = observation["instruction"]
        return self.preprocess(batch)

    def context(self, observation):
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        batch, policy, model = self.batch(observation), self.policy, self.policy.model
        images, masks = policy.prepare_images(batch)
        tokens, language = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        embeddings, pad, attention = model.embed_prefix(images, masks, tokens, language, state=policy.prepare_state(batch))
        (hidden, _), cache = model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pad, attention),
            position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=model.config.use_cache,
            fill_kv_cache=True,
        )
        size = (hidden.shape[1] - tokens.shape[1] - 1) // len(images)
        cameras = [hidden[0, i * size : (i + 1) * size].mean(0) for i in range(len(images))]
        words, weights = hidden[0, len(images) * size : len(images) * size + tokens.shape[1]], language[0, :, None].float()
        return torch.cat([*cameras, (words * weights).sum(0) / weights.sum()]), pad, cache

    def flow(self, context, x, invert=False):
        import torch

        steps = self.policy.config.num_steps
        dt = 1.0 / steps if invert else -1.0 / steps
        for step in range(steps):
            timestep = torch.full((1,), step * dt if invert else 1.0 + step * dt, device=x.device)
            x = x + dt * self.policy.model.denoise_step(prefix_pad_masks=context[1], past_key_values=context[2], x_t=x, timestep=timestep)
        return x

    def denoiser(self, observation):
        import torch

        config = self.policy.config
        with torch.no_grad():
            context = self.context(observation)

        def run(noise):
            return self.postprocess(self.flow(context, noise)[..., : config.action_feature.shape[0]])[0]

        return run, self.policy.model.sample_noise((1, config.chunk_size, config.max_action_dim), config.device)

    def units(self, chunk):
        import torch

        config = self.policy.config
        width = config.action_feature.shape[0]
        zero = self.postprocess(torch.zeros(1, 1, width)).cpu()
        scale = self.postprocess(torch.ones(1, 1, width)).cpu() - zero
        x = torch.zeros(1, len(chunk), config.max_action_dim)
        x[..., :width] = (torch.as_tensor(np.asarray(chunk), dtype=torch.float32) - zero) / scale
        return x.to(config.device)

    def ffn_library(self, part="backbone"):
        import torch

        model, vlm = self.policy.model, self.policy.model.vlm_with_expert
        if part == "backbone":
            return [layer.mlp.down_proj for layer in vlm.get_vlm_model().text_model.layers], vlm.vlm.lm_head.weight, vlm.processor.tokenizer
        # expert residual -> RMSNorm gain -> action_out_proj -> un-normalise; the input-dependent RMS division only rescales.
        # The head predicts the flow velocity noise - action (integrated with dt < 0), so a value vector's effect on the action is its negative.
        width = self.policy.config.action_feature.shape[0]
        zero = self.postprocess(torch.zeros(1, 1, width)).cpu()
        scale = (self.postprocess(torch.ones(1, 1, width)).cpu() - zero)[0, 0]
        head = -model.action_out_proj.weight[:width].detach().cpu().float() * vlm.lm_expert.norm.weight.detach().cpu().float()[None] * scale[:, None]
        return [layer.mlp.down_proj for layer in vlm.lm_expert.layers], head, ["x", "y", "z", "roll", "pitch", "yaw", "grip"]

    @contextmanager
    def attending(self):
        """Capture every attention call while open; yields the list of (heads, queries, keys) float16 probabilities."""
        import torch

        net = self.policy.model.vlm_with_expert
        groups, original, kept = net.num_attention_heads // net.num_key_value_heads, net.eager_attention_forward, []

        def wrapped(attention_mask, batch_size, head_dim, q, k, v):
            # lerobot keeps the probabilities local, so recompute its masked softmax from the same inputs
            k_full = k.repeat_interleave(groups, dim=2)
            scores = q.float().transpose(1, 2) @ k_full.float().transpose(1, 2).transpose(2, 3) * head_dim**-0.5
            scores = torch.where(attention_mask[:, None], scores, torch.finfo(torch.float32).min)
            kept.append(scores.softmax(-1)[0].to("cpu", torch.float16).numpy())
            return original(attention_mask, batch_size, head_dim, q, k, v)

        net.eager_attention_forward = wrapped
        try:
            yield kept
        finally:
            net.eager_attention_forward = original

    def attention_maps(self, kept):
        """One predict's captured calls sorted by shape: prefix (32,15,N,N); expert_self (steps,16,15,50,N+50), the even
        expert layers, which read the cached prefix K/V and the actions causally; cross (steps,16,15,50,N), the odd layers, prefix only."""
        n, steps, chunk = kept[0].shape[-1], self.policy.config.num_steps, self.policy.config.chunk_size
        lang = n - 2 * 64 - 1

        def by_shape(q, k, per_step=False):
            stacked = np.stack([p for p in kept if p.shape[1:] == (q, k)])
            return stacked.reshape(steps, -1, *stacked.shape[1:]) if per_step else stacked

        cross = by_shape(chunk, n, True)
        return {
            "ranges": [(0, 64, "cam0"), (64, 128, "cam1"), (128, 128 + lang, "lang"), (n - 1, n, "state")],
            "grid": 8,
            "prefix": by_shape(n, n),
            "expert_self": by_shape(chunk, n + chunk, True),
            "cross": cross,
            "action0": cross[-1, -1].astype(np.float32).mean(0)[0],
        }

    def attention(self, observation, noise=None):
        saved = self.initialize
        self.initialize = saved if noise is None else (lambda _: noise)
        try:
            with self.attending() as kept:
                self.predict_chunk(observation)
        finally:
            self.initialize = saved
        return self.attention_maps(kept)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            self.chunk = self.rectify(*self.denoiser(observation))
            return self.chunk
        latent = None if self.initialize is None else self.initialize(observation)
        noise = None if latent is None else torch.as_tensor(latent, dtype=torch.float32, device=self.policy.config.device)[None]
        batch = self.batch(observation)
        model, denoise = self.policy.model, self.policy.model.denoise_step
        width = self.policy.config.action_feature.shape[0]

        def real_units(x):
            x = x[..., :width]
            real = self.postprocess(x).to(x.device)
            return real, self.postprocess(x + 1).to(x.device) - real

        def steered(x_t, timestep, **kwargs):
            v_t = denoise(x_t=x_t, timestep=timestep, **kwargs)
            if self.guide is not None:
                real, scale = real_units(x_t - timestep[0] * v_t) # Tweedie's formula
                grad = torch.as_tensor(self.guide(real[0].cpu().numpy()), dtype=v_t.dtype, device=v_t.device)
                v_t[..., :width] += (grad[None] * scale).clamp(-clip, clip)
            if self.correct is not None:
                real, scale = real_units(x_t - timestep[0] * v_t)
                correction = self.correction(real[0].cpu().numpy(), scale[0].cpu().numpy(), v_t[0, :, :width].float().cpu().numpy(), float(timestep[0]))
                v_t[0, :, :3] += torch.as_tensor(correction, dtype=v_t.dtype, device=v_t.device)
            if self.project is not None:
                dt = -1.0 / self.policy.config.num_steps
                real, scale = real_units(x_t + dt * v_t)
                v_t[0, :, :3] += torch.as_tensor(self.projection(real[0].cpu().numpy(), scale[0].cpu().numpy(), dt), dtype=v_t.dtype, device=v_t.device)
            return v_t

        with self.guiding((model, "denoise_step", steered)), torch.no_grad():
            chunk = self.policy.predict_action_chunk(batch, noise=noise)
        self.chunk = self.postprocess(chunk)[0].cpu().numpy()
        return self.chunk
