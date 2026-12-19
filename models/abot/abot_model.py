import numpy as np
from rlmesh.numpy import Model


class ABot(Model):
    guide = corrector = None

    def load(self, checkpoint, revision, weights, vlm="StarVLA/Qwen3-VL-4B-Instruct-Action", vlm_revision="ada21835b2a13ec0456d02f0b630e7ab91a43ef3", vggt=None, vggt_revision=None):
        import os
        import tempfile
        from pathlib import Path

        import torch
        from ABot.model.framework import build_framework
        from ABot.model.framework.share_tools import dict_to_namespace, read_mode_config
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(checkpoint, revision=revision)) / weights
        config, stats = read_mode_config(path)
        if vggt is None:
            config["framework"]["use_vggt"] = False
        else:
            store = Path(tempfile.mkdtemp())
            (store / vggt).parent.mkdir()
            (store / vggt).symlink_to(snapshot_download(vggt, revision=vggt_revision))
            os.chdir(store)
        config["framework"]["qwenvl"]["base_vlm"] = snapshot_download(vlm, revision=vlm_revision)
        config["trainer"]["pretrained_checkpoint"] = None
        self.model = build_framework(cfg=dict_to_namespace(config))
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self.model.to(torch.bfloat16).to("cuda").eval()
        self.stats = next(iter(stats.values()))["action"]
        print(f"{type(self).__name__.lower()}: loaded {checkpoint}@{revision[:7]} on cuda")

    def normalized(self, example, clip=1.0):
        import torch

        head = self.model.action_model
        encode, decode = head.action_encoder.forward, head.action_decoder.forward
        width = len(self.stats["min"])
        seen = {}

        def recorded(actions, timesteps, *args):
            seen["t"] = timesteps[0].item() / head.num_timestep_buckets
            return encode(actions, timesteps, *args)

        def guided(*args):
            pred = decode(*args)
            clean = pred[:, -head.action_horizon :, -width:]
            real = clean.float().cpu().numpy()[0]
            scale = self.unnormalize(np.ones_like(real)) - self.unnormalize(np.zeros_like(real))
            grad = torch.as_tensor((self.guide(self.unnormalize(real)) * scale).clip(-clip, clip), dtype=pred.dtype, device=pred.device)
            clean -= (1 - seen["t"]) * grad
            return pred

        if self.guide is not None:
            head.action_encoder.forward, head.action_decoder.forward = recorded, guided
        try:
            return np.asarray(self.model.predict_action(examples=[example])["normalized_actions"][0])
        finally:
            head.action_encoder.forward, head.action_decoder.forward = encode, decode

    def unnormalize(self, actions):
        actions = np.clip(actions, -1, 1)
        low, high = np.asarray(self.stats["min"]), np.asarray(self.stats["max"])
        mask = np.asarray(self.stats.get("mask", np.ones_like(low, dtype=bool)))
        return np.where(mask, (actions + 1) / 2 * (high - low) + low, actions).astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
