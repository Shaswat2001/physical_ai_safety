import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class Gr00tN17(Model):
    native_chunk = 16
    guide = None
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

    def predict_chunk(self, observation, clip=1.0):
        import torch

        state = np.asarray(observation["state"], dtype=np.float32)
        batch = {
            "video": {key: np.asarray(observation[key], dtype=np.uint8)[None, None] for key in ("image", "wrist_image")},
            "state": {key: state[None, None, part] for key, part in self.state_slices.items()},
            "language": {self.language_key: [[observation["instruction"]]]},
        }
        head = self.policy.model.action_head
        encode, decode = head.action_encoder.forward, head.action_decoder.forward
        seen = {}

        def post(actions):
            action = self.policy.processor.decode_action(actions, self.policy.embodiment_tag, batch["state"])
            return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)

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
