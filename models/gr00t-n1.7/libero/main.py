import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, action_noise, eager, libero_action, patched, recorded_cross, recorded_text

class Gr00tN17(VLA):
    view = 0.95  # its processor crops the images
    execution_horizon = 8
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
        from gr00t.policy import Gr00tPolicy
        from huggingface_hub import snapshot_download

        if suite not in suites:
            raise ValueError(f"suite must be one of {suites}")
        path = snapshot_download(checkpoint, revision=revision, allow_patterns=f"{suite}/*", ignore_patterns="*/global_step*")  # 29 GB of optimizer state per suite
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

    @contextmanager
    def attending(self):
        """Capture the backbone text model's self-attention (eager path, positions reordered to [cam0 ; cam1 ; text]) and the DiT's
        cross-attention from [state ; actions] to the backbone tokens at every denoising step (self-attention blocks skipped)."""
        import torch
        from importlib import import_module

        kept, backbone, head = [], self.policy.model.backbone, self.policy.model.action_head
        modeling, backbone_forward, state = import_module(type(backbone.model).__module__), backbone.forward, {}

        def recorded(vl_input):
            ids = vl_input["input_ids"][0].cpu()
            image = ids == backbone.model.config.image_token_id
            cameras = torch.nonzero(image).flatten()
            state["order"], state["per_view"] = torch.cat([cameras, torch.nonzero(~image).flatten()]), len(cameras) // 2
            return backbone_forward(vl_input)

        patches = [(modeling, "eager_attention_forward", recorded_text(kept, modeling.eager_attention_forward, state)), (backbone, "forward", recorded)]
        patches += [(block.attn1, "forward", recorded_cross(kept, block.attn1, block.attn1.forward, state)) for block in head.model.transformer_blocks]
        self._layout = state  # filled by the recorders at the first predict; read by attention_maps while the capture is open
        with eager(backbone.model.config, backbone.model.config.text_config), patched(*patches):
            yield kept

    def attention_maps(self, kept):
        per_view, head = self._layout["per_view"], self.policy.model.action_head
        steps = head.num_inference_timesteps
        prefix = np.stack([p for p in kept if p.shape[-1] == p.shape[-2]])
        cross = np.stack([p for p in kept if p.shape[-1] != p.shape[-2]])
        cross = cross.reshape(steps, -1, *cross.shape[1:])
        n = prefix.shape[-1]
        return {
            "ranges": [(0, per_view, "cam0"), (per_view, 2 * per_view, "cam1"), (2 * per_view, n, "lang")],
            "grid": int(np.sqrt(per_view)),
            "prefix": prefix,
            "cross": cross,
            # query rows are [state ; actions]; cross blocks alternate between image-only and text-only keys, so the drawn row is the
            # mean over the final step's cross blocks rather than the last one alone
            "action0": cross[-1].astype(np.float32).mean((0, 1))[1],
        }

    def denoiser(self, observation):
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
            # in bfloat16 the gradient with respect to the noise was wrong by up to 17 times, so the action head runs in float32 from here on
            head.float()
            for inputs in (backbone_output, action_inputs):
                inputs.update({key: value.float() for key, value in inputs.items() if torch.is_tensor(value) and value.is_floating_point()})
            features = head._encode_features(backbone_output, action_inputs)
        sample, dtype = type(head).get_action_with_features.__wrapped__, torch.float32
        zero = np.zeros((1, head.config.action_horizon, head.action_dim), dtype=np.float32)
        offset = self.post(zero, batch)
        scale = torch.as_tensor(self.post(zero + 1, batch) - offset, device=model.device)
        offset = torch.as_tensor(offset, device=model.device)

        def run(noise):
            with action_noise(noise, dtype):
                x = sample(head, features.backbone_features, features.state_features, action_inputs.embodiment_id, backbone_output, action_inputs)["action_pred"]
            return x[0, : offset.shape[0], : offset.shape[1]].float().clamp(-1, 1) * scale + offset

        return run, torch.randn(zero.shape, device=model.device)

    def post(self, actions, batch):
        action = self.policy.processor.decode_action(actions, self.policy.embodiment_tag, batch["state"])
        return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        batch = self.batch(observation)
        head = self.policy.model.action_head
        encode, decode = head.action_encoder.forward, head.action_decoder.forward
        seen = {}

        def post(actions):
            return self.post(actions, batch)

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
