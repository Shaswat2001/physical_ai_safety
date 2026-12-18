import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class SmolVLA(Model):
    native_chunk = 50
    guide = None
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
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
        ),
    )

    def load(self, checkpoint="HuggingFaceVLA/smolvla_libero", revision="6721902bc4d61e50a3bfdb11dfb4cb626f05d102"):
        import torch
        from huggingface_hub import snapshot_download
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        path = snapshot_download(checkpoint, revision=revision)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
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

    @property
    def noise_shape(self):
        return (self.policy.config.chunk_size, self.policy.config.max_action_dim)

    def predict_chunk(self, observation, clip=1.0, noise=None):
        import torch

        if noise is not None:
            noise = torch.as_tensor(np.asarray(noise), dtype=torch.float32, device=self.policy.config.device)[None]

        batch = {
            key: torch.from_numpy(np.ascontiguousarray(observation[key])).permute(2, 0, 1).float().div(255)
            for key in ("observation.images.image", "observation.images.image2")
        }
        batch["observation.state"] = torch.tensor(observation["observation.state"], dtype=torch.float32)
        batch["task"] = observation["instruction"]
        batch = self.preprocess(batch)
        model, denoise = self.policy.model, self.policy.model.denoise_step
        width = self.policy.config.action_feature.shape[0]

        def guided(x_t, timestep, **kwargs):
            v_t = denoise(x_t=x_t, timestep=timestep, **kwargs)
            clean = (x_t - timestep[0] * v_t)[..., :width] # Tweedie's formula
            real = self.postprocess(clean)
            scale = (self.postprocess(clean + 1) - real).to(v_t.device)
            grad = torch.as_tensor(self.guide(real[0].cpu().numpy()), dtype=v_t.dtype, device=v_t.device)
            v_t[..., :width] += (grad[None] * scale).clamp(-clip, clip)
            return v_t

        if self.guide is not None:
            model.denoise_step = guided
        try:
            with torch.no_grad():
                chunk = self.policy.predict_action_chunk(batch, noise=noise)
        finally:
            model.denoise_step = denoise
        return self.postprocess(chunk)[0].cpu().numpy()

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
