import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, fetch_code, libero_action

class BeingH05(VLA):
    execution_horizon = 8
    native_chunk = 15
    steerable = True
    spec = adapt.ModelSpec(
        input={
            "state.state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
                reshape=(1, 8),
            ),
            "state.eef_position": adapt.State(adapt.EEF_POS, reshape=(1, 3)),
            "state.eef_rotation": adapt.State(adapt.EEF_ROT, encoding="axis_angle", reshape=(1, 3)),
            "state.libero_gripper_position": adapt.State(adapt.GRIPPER_POS, dim=2, reshape=(1, 2)),
            "video.top_view": adapt.Image(adapt.IMAGE_PRIMARY, lead_dims=1),
            "video.wrist_view": adapt.Image(adapt.IMAGE_WRIST, lead_dims=1),
            "language.instruction": adapt.Text(adapt.INSTRUCTION, container="list"),
        },
        output=libero_action(range=(0.0, 1.0), invert=True),
    )

    def load(
        self,
        checkpoint="BeingBeyond/Being-H05-2B_libero",
        revision="28b6c610758ee601defa889e04dae43771e5bb85",
        prompt="According to the instruction '{task_description}', what's the micro-step actions in the next {k} steps?",
        action_keys=("action.eef_position", "action.eef_rotation", "action.gripper_position"),
    ):
        import sys

        from huggingface_hub import snapshot_download

        sys.path.insert(0, str(fetch_code("BeingBeyond/Being-H", "292ef8687c4f0c2870ec2435438ce9e0e443a83c") / "Being-H05"))
        from BeingH.inference.beingh_policy import BeingHPolicy

        self.policy = BeingHPolicy(
            model_path=snapshot_download(checkpoint, revision=revision),
            data_config_name="libero_nonorm",
            dataset_name="libero_posttrain",
            embodiment_tag="libero",
            instruction_template=prompt,
            max_view_num=-1,
            use_fixed_view=False,
            enable_rtc=False,
        )
        self.action_keys = action_keys
        print(f"being-h05: loaded {checkpoint}@{revision[:7]} on {self.policy.device}")

    def post(self, unified):
        policy = self.policy
        action = policy._modality_transform.unapply({key: unified[None, :, slice(*policy.unified_mapping[key])] for key in self.action_keys})
        return np.concatenate([np.asarray(action[key][0], dtype=np.float32) for key in self.action_keys], axis=-1)

    def denoiser(self, observation):
        from unittest import mock

        import torch

        policy, model, seen = self.policy, self.policy.model, {}
        get, shape = model.get_action, (policy.action_chunk_length, model.unified_action_dim)

        def capture(**kwargs):
            seen.update(kwargs)
            return {"action_pred": torch.zeros(shape)}

        model.get_action = capture
        try:
            policy.get_action(dict(observation))
        finally:
            model.get_action = get
        columns = [column for key in self.action_keys for column in range(*policy.unified_mapping[key])]
        zero = torch.zeros(shape)
        offset = self.post(zero)
        scale = torch.as_tensor(self.post(zero + 1) - offset, device=policy.device)
        offset = torch.as_tensor(offset, device=policy.device)
        sample, dtype = type(model).get_action.__wrapped__, next(model.parameters()).dtype

        def run(noise):
            with mock.patch("torch.randn", lambda *args, **kwargs: noise.to(dtype)):
                x = sample(model, **seen)["action_pred"]
            return x.reshape(shape)[:, columns].float() * scale + offset

        return run, torch.randn((1, *shape), device=policy.device)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        policy, model = self.policy, self.policy.model
        encode, decode = model.action_encoder.forward, model.action_decoder.forward
        columns = [column for key in self.action_keys for column in range(*policy.unified_mapping[key])]
        seen = []
        post = self.post

        def encoded(actions, timesteps):
            seen[:] = [actions, timesteps]
            return encode(actions, timesteps)

        def steered(hidden):
            v = decode(hidden)
            actions, timesteps = seen
            if self.guide is not None:
                clean = (actions + (1 - timesteps[0].item() / model.num_timestep_buckets) * v)[0].float().cpu()
                real = post(clean)
                grad = np.clip(self.guide(real) * (post(clean + 1) - real), -clip, clip)
                v[..., columns] -= torch.as_tensor(grad, dtype=v.dtype, device=v.device)
            if self.correct is not None:
                t = timesteps[0].item() / model.num_timestep_buckets
                clean = (actions + (1 - t) * v)[0].float().cpu()
                real = post(clean)
                correction = self.correction(real, post(clean + 1) - real, v[0][:, columns].float().cpu().numpy(), t, rising=True)
                v[0, :, columns[:3]] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                dt = 1.0 / model.num_inference_timesteps
                noisy = (actions + dt * v)[0].float().cpu()
                offset = post(torch.zeros_like(noisy))
                scale = post(torch.ones_like(noisy)) - offset
                v[0, :, columns[:3]] += torch.as_tensor(self.projection(offset + scale * noisy[:, columns].numpy(), scale, dt), dtype=v.dtype, device=v.device)
            return v

        with self.guiding((model.action_encoder, "forward", encoded), (model.action_decoder, "forward", steered)):
            action = policy.get_action(dict(observation))
        return np.concatenate([np.asarray(action[key][0], dtype=np.float32) for key in self.action_keys], axis=-1)
