import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class Gr00tN17(Model):
    native_chunk = 16
    guide = corrector = None
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=256, fit="pad"),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=256, fit="pad"),
            "state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
            ),
            "instruction": adapt.Text(adapt.INSTRUCTION),
        },
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0.0, 1.0), invert=True, binary=True),
        ),
    )

    def load(
        self,
        suite="libero_10",
        suites=("libero_10", "libero_spatial", "libero_object", "libero_goal"),
        checkpoint="nvidia/GR00T-N1.7-LIBERO",
        revision="2ea293aa20ba7cf5bbf3ba17a5fbcb1a01cbfe21",
        backbone="nvidia/Cosmos-Reason2-2B",
        backbone_revision="9ce19a195e423419c349abfc86fd07178b230561",
        state_slices={"x": (0, 1), "y": (1, 2), "z": (2, 3), "roll": (3, 4), "pitch": (4, 5), "yaw": (5, 6), "gripper": (6, 8)},
    ):
        import os
        import tempfile
        from pathlib import Path

        from gr00t.policy import Gr00tPolicy
        from huggingface_hub import snapshot_download

        if suite not in suites:
            raise ValueError(f"suite must be one of {suites}")
        path = snapshot_download(checkpoint, revision=revision, allow_patterns=f"{suite}/*")
        store = Path(tempfile.mkdtemp())
        (store / backbone).parent.mkdir()
        (store / backbone).symlink_to(snapshot_download(backbone, revision=backbone_revision))
        os.chdir(store)
        self.policy = Gr00tPolicy(embodiment_tag="libero_sim", model_path=f"{path}/{suite}", device="cuda")
        config = self.policy.modality_configs
        self.action_keys = list(config["action"].modality_keys)
        self.language_key = config["language"].modality_keys[0]
        self.state_slices = {key: slice(*bounds) for key, bounds in state_slices.items()}
        print(f"gr00t-n1.7: loaded {checkpoint}/{suite}@{revision[:7]} on cuda")

    def on_episode_end(self):
        self.policy.reset()

    def batch(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        return {
            "video": {key: np.asarray(observation[key], dtype=np.uint8)[None, None] for key in ("image", "wrist_image")},
            "state": {key: state[None, None, part] for key, part in self.state_slices.items()},
            "language": {self.language_key: [[observation["instruction"]]]},
        }

    def flow(self, observation):
        from unittest import mock

        import torch

        batch, model, seen = self.batch(observation), self.policy.model, {}
        head, get = model.action_head, model.get_action

        def capture(inputs, options=None):
            seen.update(inputs=inputs)
            return {"action_pred": torch.zeros(1, head.config.action_horizon, head.action_dim)}

        model.get_action = capture
        try:
            self.policy.get_action(batch)
        finally:
            model.get_action = get
        with torch.no_grad():
            backbone_inputs, action_inputs = model.prepare_input(seen["inputs"])
            backbone_output = model.backbone(backbone_inputs)
            features = head._encode_features(backbone_output, action_inputs)
        sample, dtype = type(head).get_action_with_features.__wrapped__, features.backbone_features.dtype
        zero = np.zeros((1, head.config.action_horizon, head.action_dim), dtype=np.float32)
        offset = self.post(zero, batch)
        scale = torch.as_tensor(self.post(zero + 1, batch) - offset, device=model.device)
        offset = torch.as_tensor(offset, device=model.device)

        def run(noise):
            with mock.patch("torch.randn", lambda *args, **kwargs: noise.to(dtype)):
                x = sample(head, features.backbone_features, features.state_features, action_inputs.embodiment_id, backbone_output, action_inputs)["action_pred"]
            return x[0, : offset.shape[0], : offset.shape[1]].float().clamp(-1, 1) * scale + offset

        return run, torch.randn(zero.shape, device=model.device)

    def post(self, actions, batch):
        action = self.policy.processor.decode_action(actions, self.policy.embodiment_tag, batch["state"])
        return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def predict_chunk(self, observation, clip=1.0):
        import torch

        if self.corrector is not None:
            return self.corrector(*self.flow(observation))
        batch = self.batch(observation)
        head = self.policy.model.action_head
        encode, decode = head.action_encoder.forward, head.action_decoder.forward
        seen = {}

        def post(actions):
            return self.post(actions, batch)

        def recorded(actions, timesteps, *args):
            seen["x"], seen["t"] = actions, timesteps[0].item() / head.num_timestep_buckets
            return encode(actions, timesteps, *args)

        def guided(*args):
            pred = decode(*args)
            v = pred[:, -head.action_horizon :]
            clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
            scale = post(np.ones_like(clean)) - post(np.zeros_like(clean))
            grad = torch.as_tensor((self.guide(post(clean)) * scale).clip(-clip, clip), dtype=v.dtype, device=v.device)
            v[:, : grad.shape[0], : grad.shape[1]] -= grad
            return pred

        if self.guide is not None:
            head.action_encoder.forward, head.action_decoder.forward = recorded, guided
        try:
            action, _ = self.policy.get_action(batch)
        finally:
            head.action_encoder.forward, head.action_decoder.forward = encode, decode
        return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
