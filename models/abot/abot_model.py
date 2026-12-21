import numpy as np
from vla import VLA, unnormalize

class ABot(VLA):
    steerable = True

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
            seen["x"], seen["t"] = actions, timesteps[0].item() / head.num_timestep_buckets
            return encode(actions, timesteps, *args)

        def steered(*args):
            pred = decode(*args)
            clean = pred[:, -head.action_horizon :, -width:]
            scale = self.unnormalize(np.ones(clean.shape[1:])) - self.unnormalize(np.zeros(clean.shape[1:]))
            if self.guide is not None:
                grad = torch.as_tensor((self.guide(self.unnormalize(clean.float().cpu().numpy()[0])) * scale).clip(-clip, clip), dtype=pred.dtype, device=pred.device)
                clean -= (1 - seen["t"]) * grad
            if self.correct is not None:
                velocity = (clean - seen["x"][:, :, -width:]) / (1 - seen["t"])
                correction = self.correction(self.unnormalize(clean.float().cpu().numpy()[0]), scale, velocity[0].float().cpu().numpy(), seen["t"], rising=True)
                clean[0, :, :3] += (1 - seen["t"]) * torch.as_tensor(correction, dtype=pred.dtype, device=pred.device)
            if self.project is not None:
                dt, x = 1.0 / head.num_inference_timesteps, seen["x"][:, :, -width:]
                noisy = (x + dt * (clean - x) / (1 - seen["t"])).float().cpu().numpy()[0]
                clean[0, :, :3] += (1 - seen["t"]) * torch.as_tensor(self.projection(self.unnormalize(np.zeros_like(noisy)) + scale * noisy, scale, dt), dtype=pred.dtype, device=pred.device)
            return pred

        with self.guiding((head.action_encoder, "forward", recorded), (head.action_decoder, "forward", steered)):
            return np.asarray(self.model.predict_action(examples=[example])["normalized_actions"][0])

    def unnormalize(self, actions):
        return unnormalize(actions, self.stats)
