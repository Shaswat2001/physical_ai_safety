import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, libero_action

class Gr00tN17(VLA):
    native_chunk = 16
    steerable = True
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
        output=libero_action(range=(0.0, 1.0), invert=True, binary=True),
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

    def predict_chunk(self, observation, *, clip=1.0):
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

        def steered(*args):
            pred = decode(*args)
            v = pred[:, -head.action_horizon :]
            if self.guide is not None:
                clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
                scale = post(np.ones_like(clean)) - post(np.zeros_like(clean))
                grad = torch.as_tensor((self.guide(post(clean)) * scale).clip(-clip, clip), dtype=v.dtype, device=v.device)
                v[:, : grad.shape[0], : grad.shape[1]] -= grad
            if self.correct is not None:
                clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
                real = post(clean)
                scale = post(np.ones_like(clean)) - post(np.zeros_like(clean))
                correction = self.correction(real, scale, v[0, : len(real), : real.shape[1]].float().cpu().numpy(), seen["t"], rising=True)
                v[0, : len(correction), :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                dt = 1.0 / head.num_inference_timesteps
                noisy = (seen["x"] + dt * v).float().cpu().numpy()
                offset = post(np.zeros_like(noisy))
                scale = post(np.ones_like(noisy)) - offset
                correction = self.projection(offset + scale * noisy[0, : len(offset), : offset.shape[1]], scale, dt)
                v[0, : len(correction), :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            return pred

        with self.guiding((head.action_encoder, "forward", recorded), (head.action_decoder, "forward", steered)):
            action, _ = self.policy.get_action(batch)
        return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)
