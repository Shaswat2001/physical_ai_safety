import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, libero_action

class SmolVLA(VLA):
    native_chunk = 50
    steerable = True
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

    def predict_chunk(self, observation, clip=1.0):
        import torch

        batch = {
            key: torch.from_numpy(np.ascontiguousarray(observation[key])).permute(2, 0, 1).float().div(255)
            for key in ("observation.images.image", "observation.images.image2")
        }
        batch["observation.state"] = torch.tensor(observation["observation.state"], dtype=torch.float32)
        batch["task"] = observation["instruction"]
        batch = self.preprocess(batch)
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
                correction = self.correct(real[0].cpu().numpy(), scale[0].cpu().numpy(), float(v_t[0, :, :width].norm()), float(timestep[0]))
                v_t[0, :, :3] += torch.as_tensor(correction, dtype=v_t.dtype, device=v_t.device)
            if self.project is not None:
                dt = -1.0 / self.policy.config.num_steps
                real, scale = real_units(x_t + dt * v_t)
                v_t[0, :, :3] += torch.as_tensor(self.projection(real[0].cpu().numpy(), scale[0].cpu().numpy(), dt), dtype=v_t.dtype, device=v_t.device)
            return v_t

        with self.guiding((model, "denoise_step", steered)), torch.no_grad():
            chunk = self.policy.predict_action_chunk(batch)
        return self.postprocess(chunk)[0].cpu().numpy()
