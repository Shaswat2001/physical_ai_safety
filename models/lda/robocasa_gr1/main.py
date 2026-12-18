import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class LDA(Model):
    native_chunk = 16
    guide = None
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="area", stack=2, stride=5),
            "left_arm": adapt.State(adapt.JOINT_POS, part=adapt.LEFT_ARM),
            "right_arm": adapt.State(adapt.JOINT_POS, part=adapt.RIGHT_ARM),
            "left_hand": adapt.State(adapt.GRIPPER_POS, part=adapt.LEFT_ARM),
            "right_hand": adapt.State(adapt.GRIPPER_POS, part=adapt.RIGHT_ARM),
            "waist": adapt.State(adapt.JOINT_POS, part=adapt.TORSO),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.LEFT_ARM, dim=7),
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.RIGHT_ARM, dim=7),
            adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.LEFT_ARM, dim=6),
            adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.RIGHT_ARM, dim=6),
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.TORSO, dim=3),
        ),
    )

    def load(
        self,
        checkpoint="Wayer2/LDA-robocasa",
        revision="811d14d8c22d3e98021c035948118143f53dd312",
        weights="LDA-robocasa.pt",
        vlm="Qwen/Qwen3-VL-4B-Instruct",
        vlm_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        encoder="facebook/dinov3-vits16-pretrain-lvd1689m",
        encoder_revision="114c1379950215c8b35dfcd4e90a5c251dde0d32",
        embodiment_id=24,
    ):
        import tempfile
        from pathlib import Path

        import torch
        from huggingface_hub import snapshot_download
        from lda.model.framework.base_framework import baseframework
        from omegaconf import OmegaConf

        source = Path(snapshot_download(checkpoint, revision=revision))
        staged = Path(tempfile.mkdtemp())
        (staged / "checkpoints").mkdir()
        (staged / "checkpoints" / weights).symlink_to(source / weights)
        (staged / "dataset_statistics.json").symlink_to(source / "dataset_statistics.json")
        (staged / "encoders").mkdir()
        (staged / "encoders" / encoder.split("/")[1]).symlink_to(snapshot_download(encoder, revision=encoder_revision))
        config = OmegaConf.load(source / "config.yaml")
        config.framework.qwenvl.base_vlm = snapshot_download(vlm, revision=vlm_revision)
        config.framework.action_model.vision_encoder_path = str(staged / "encoders")
        OmegaConf.save(config, staged / "config.yaml")
        self.model = baseframework.from_pretrained(str(staged / "checkpoints" / weights)).to(torch.bfloat16).to("cuda").eval()
        self.stats = next(iter(self.model.norm_stats.values()))["action"]
        self.embodiment_id = embodiment_id
        print(f"lda: loaded {checkpoint}@{revision[:7]} on cuda")

    def predict_chunk(self, observation, *, parts=("left_arm", "right_arm", "left_hand", "right_hand", "waist"), clip=1.0):
        import torch

        state = np.concatenate([np.concatenate([np.sin(observation[part]), np.cos(observation[part])]) for part in parts])
        example = {
            "image": list(np.asarray(observation["image"])),
            "lang": observation["prompt"],
            "state": np.stack([state, state]).astype(np.float32),
            "embodiment_id": self.embodiment_id,
        }
        low, high = np.asarray(self.stats["min"]), np.asarray(self.stats["max"])
        mask = np.asarray(self.stats.get("mask", np.ones_like(low, dtype=bool)))
        head, step = self.model.action_model, {}
        encode, decode = head.action_encoder.forward, head.action_decoder.forward

        def post(raw):
            actions = np.clip(raw[:, : len(low)], -1, 1)
            return np.where(mask, (actions + 1) / 2 * (high - low) + low, actions).astype(np.float32)

        def encoded(actions, timesteps, *args):
            step.update(x=actions, t=timesteps[0] / head.num_timestep_buckets)
            return encode(actions, timesteps, *args)

        def guided(hidden, *args):
            pred = decode(hidden, *args)
            v = pred[:, -step["x"].shape[1] :]
            clean = (step["x"].float() + (1 - step["t"]) * v.float())[0].cpu().numpy()
            grad = self.guide(post(clean)) * np.where(mask, (high - low) / 2, 1)
            v[..., : len(low)] -= torch.as_tensor(grad, dtype=v.dtype, device=v.device).clamp(-clip, clip)
            return pred

        if self.guide is not None:
            head.action_encoder.forward, head.action_decoder.forward = encoded, guided
        try:
            return post(np.asarray(self.model.predict_action(examples=[example])["normalized_actions"][0]))
        finally:
            head.action_encoder.forward, head.action_decoder.forward = encode, decode

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
