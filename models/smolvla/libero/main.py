import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, libero_action

class SmolVLA(VLA):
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

    def decoding(self, batch):
        import torch
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK

        words = batch[OBS_LANGUAGE_ATTENTION_MASK][0]
        layer = self.policy.model.vlm_with_expert.get_vlm_model().text_model.layers[-1]
        return layer.input_layernorm, torch.nonzero(words)[:, 0] - len(words) - 1

    def context(self, observation):
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        batch, policy, model = self.batch(observation), self.policy, self.policy.model
        images, masks = policy.prepare_images(batch)
        tokens, language = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        embeddings, pad, attention = model.embed_prefix(images, masks, tokens, language, state=policy.prepare_state(batch))
        with self.intervening(*self.decoding(batch)):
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

        with self.guiding((model, "denoise_step", steered)), self.intervening(*self.decoding(batch)), torch.no_grad():
            chunk = self.policy.predict_action_chunk(batch, noise=noise)
        self.chunk = self.postprocess(chunk)[0].cpu().numpy()
        return self.chunk
