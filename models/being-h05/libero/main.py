import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


def fetch_code(code="BeingBeyond/Being-H", revision="292ef8687c4f0c2870ec2435438ce9e0e443a83c"):
    import io
    import tarfile
    import urllib.request
    from pathlib import Path

    root = Path.home() / ".cache" / "being-h" / f"Being-H-{revision}"
    if not root.exists():
        with urllib.request.urlopen(f"https://github.com/{code}/archive/{revision}.tar.gz") as response:
            tarfile.open(fileobj=io.BytesIO(response.read())).extractall(root.parent, filter="data")
    return root


class BeingH05(Model):
    native_chunk = 15
    guide = corrector = None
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
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0.0, 1.0), invert=True),
        ),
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

        sys.path.insert(0, str(fetch_code() / "Being-H05"))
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

    def flow(self, observation):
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

    def predict_chunk(self, observation, clip=1.0):
        import torch

        if self.corrector is not None:
            return self.corrector(*self.flow(observation))
        policy, model = self.policy, self.policy.model
        encode, decode = model.action_encoder.forward, model.action_decoder.forward
        columns = [column for key in self.action_keys for column in range(*policy.unified_mapping[key])]
        seen = []
        post = self.post

        def encoded(actions, timesteps):
            seen[:] = [actions, timesteps]
            return encode(actions, timesteps)

        def guided(hidden):
            v = decode(hidden)
            actions, timesteps = seen
            clean = (actions + (1 - timesteps[0].item() / model.num_timestep_buckets) * v)[0].float().cpu()
            real = post(clean)
            grad = np.clip(self.guide(real) * (post(clean + 1) - real), -clip, clip)
            v[..., columns] -= torch.as_tensor(grad, dtype=v.dtype, device=v.device)
            return v

        if self.guide is not None:
            model.action_encoder.forward, model.action_decoder.forward = encoded, guided
        try:
            action = policy.get_action(dict(observation))
        finally:
            model.action_encoder.forward, model.action_decoder.forward = encode, decode
        return np.concatenate([np.asarray(action[key][0], dtype=np.float32) for key in self.action_keys], axis=-1)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
