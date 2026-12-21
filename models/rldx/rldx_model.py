import numpy as np
from vla import VLA

class RLDX(VLA):
    steerable = True

    def load(self, checkpoint, revision, vlm="RLWRLD/RLDX-1-VLM", vlm_revision="4b9f870d1287e0d38d7eb1445e6d8c60afe66dd7"):
        import os
        import tempfile
        from pathlib import Path

        from huggingface_hub import snapshot_download
        from rldx.data.embodiment_tags import EmbodimentTag
        from rldx.policy.rldx_policy import RLDXPolicy, RLDXSimPolicyWrapper

        path = snapshot_download(checkpoint, revision=revision)
        store = Path(tempfile.mkdtemp())
        (store / vlm).parent.mkdir()
        (store / vlm).symlink_to(snapshot_download(vlm, revision=vlm_revision))
        os.chdir(store)
        policy = RLDXPolicy(embodiment_tag=EmbodimentTag.GENERAL_EMBODIMENT, model_path=path, device="cuda", strict=True)
        self.policy = RLDXSimPolicyWrapper(policy, strict=False)
        print(f"{type(self).__name__.lower()}: loaded {checkpoint}@{revision[:7]} on cuda")

    def on_episode_end(self):
        self.policy.policy.registry.drop("default")

    def post(self, actions):
        action = self.policy.policy.processor.decode_action(actions, self.policy.policy.embodiment_tag)
        return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def denoiser(self, observation):
        from contextlib import nullcontext
        from unittest import mock

        import torch

        model, seen = self.policy.policy.model, {}
        head, get = model.action_model, model.get_action
        shape = (1, head.config.action_horizon, head.action_dim)

        def capture(inputs=None, **kwargs):
            seen.update(inputs or {}, **kwargs)
            return {"action_pred": torch.zeros(shape)}

        model.get_action = capture
        try:
            self.policy.get_action(self.batch(observation), {"session_ids": ["default"]})
        finally:
            model.get_action = get
        reset = seen.pop("reset_memory", None) if model.use_memory else None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_inputs, action_inputs = model.prepare_input(seen)
            backbone_output = model.backbone(backbone_inputs)
            if model.use_memory:
                backbone_output = model._apply_memory_inference(backbone_output, reset)
            features = head._encode_features(backbone_output, action_inputs)
        device = features.backbone_features.device
        zero = np.zeros(shape, dtype=np.float32)
        offset = self.post(zero)
        scale = torch.as_tensor(self.post(zero + 1) - offset, device=device)
        offset = torch.as_tensor(offset, device=device)

        def run(noise):
            with mock.patch("torch.randn", lambda *args, **kwargs: noise.to(kwargs["dtype"])), mock.patch("torch.no_grad", nullcontext), torch.autocast("cuda", dtype=torch.bfloat16):
                x = head.get_action_with_features(features.backbone_features, features.state_features, action_inputs.embodiment_id, backbone_output, action_inputs)["action_pred"]
            return x[0, : offset.shape[0], : offset.shape[1]].float().clamp(-1, 1) * scale + offset

        return run, torch.randn(shape, device=device)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        head = self.policy.policy.model.action_model
        encode, decode = head.action_encoder.forward, head.action_decoder.forward
        seen = {}

        def recorded(actions, timesteps, *args):
            seen["x"], seen["t"], seen["step"] = actions, timesteps[0, -1].item(), seen.get("step", -1) + 1
            return encode(actions, timesteps, *args)

        steps = getattr(head, "denoising_timesteps", None)
        schedule = [*(list(steps) if steps is not None else [k / head.num_inference_timesteps for k in range(head.num_inference_timesteps)]), 1.0]

        def steered(*args):
            pred = decode(*args)
            v = pred[:, -head.config.action_horizon :]
            if self.guide is not None:
                clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
                scale = self.post(np.ones_like(clean)) - self.post(np.zeros_like(clean))
                grad = torch.as_tensor((self.guide(self.post(clean)) * scale).clip(-clip, clip), dtype=v.dtype, device=v.device)
                v[:, : grad.shape[0], : grad.shape[1]] -= grad
            if self.correct is not None:
                clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
                real = self.post(clean)
                scale = self.post(np.ones_like(clean)) - self.post(np.zeros_like(clean))
                correction = self.correction(real, scale, v[0, : len(real), : real.shape[1]].float().cpu().numpy(), seen["t"], rising=True)
                v[0, : len(correction), :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                dt = schedule[seen["step"] + 1] - schedule[seen["step"]]
                noisy = (seen["x"] + dt * v).float().cpu().numpy()
                offset = self.post(np.zeros_like(noisy))
                scale = self.post(np.ones_like(noisy)) - offset
                correction = self.projection(offset + scale * noisy[0, : len(offset), : offset.shape[1]], scale, dt)
                v[0, : len(correction), :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            return pred

        with self.guiding((head.action_encoder, "forward", recorded), (head.action_decoder, "forward", steered)):
            action, _ = self.policy.get_action(self.batch(observation), {"session_ids": ["default"]})
        return np.concatenate([action[f"action.{key}"] for key in self.action_keys], axis=-1)[0].astype(np.float32)
