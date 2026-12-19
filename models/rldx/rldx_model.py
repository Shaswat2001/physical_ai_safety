import numpy as np
from rlmesh.numpy import Model


class RLDX(Model):
    guide = corrector = None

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

    def flow(self, observation):
        from contextlib import nullcontext
        from unittest import mock

        import torch

        head, seen = self.policy.policy.model.action_model, {}
        sample = head.get_action_with_features

        def capture(**kwargs):
            seen.update(kwargs)
            return sample(**kwargs)

        head.get_action_with_features = capture
        try:
            self.policy.get_action(self.batch(observation), {"session_ids": ["default"]})
        finally:
            head.get_action_with_features = sample
        device, shape = seen["backbone_features"].device, (1, head.config.action_horizon, head.action_dim)
        zero = np.zeros(shape, dtype=np.float32)
        offset = self.post(zero)
        scale = torch.as_tensor(self.post(zero + 1) - offset, device=device)
        offset = torch.as_tensor(offset, device=device)

        def run(noise):
            with mock.patch("torch.randn", lambda *args, **kwargs: noise.to(kwargs["dtype"])), mock.patch("torch.no_grad", nullcontext):
                x = sample(**seen)["action_pred"]
            return x[0, : offset.shape[0], : offset.shape[1]].float().clamp(-1, 1) * scale + offset

        return run, torch.randn(shape, device=device)

    def predict_chunk(self, observation, clip=1.0):
        import torch

        if self.corrector is not None:
            return self.corrector(*self.flow(observation))
        head = self.policy.policy.model.action_model
        encode, decode = head.action_encoder.forward, head.action_decoder.forward
        seen = {}

        def recorded(actions, timesteps, *args):
            seen["x"], seen["t"] = actions, timesteps[0, -1].item()
            return encode(actions, timesteps, *args)

        def guided(*args):
            pred = decode(*args)
            v = pred[:, -head.config.action_horizon :]
            clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
            scale = self.post(np.ones_like(clean)) - self.post(np.zeros_like(clean))
            grad = torch.as_tensor((self.guide(self.post(clean)) * scale).clip(-clip, clip), dtype=v.dtype, device=v.device)
            v[:, : grad.shape[0], : grad.shape[1]] -= grad
            return pred

        if self.guide is not None:
            head.action_encoder.forward, head.action_decoder.forward = recorded, guided
        try:
            action, _ = self.policy.get_action(self.batch(observation), {"session_ids": ["default"]})
        finally:
            head.action_encoder.forward, head.action_decoder.forward = encode, decode
        return np.concatenate([action[f"action.{key}"] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
