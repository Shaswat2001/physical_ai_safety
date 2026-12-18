import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class DiT4DiT(Model):
    native_chunk = 16
    guide = None
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="area"),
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
        checkpoint="mondo-robotics/dit4dit-model",
        revision="46237aebd3df427fcfb6a8ddc5ba5a3ab7b04a44",
        run="dit4dit_robocasa_gr1",
        weights="final_model/pytorch_model.pt",
        backbone="nvidia/Cosmos-Predict2.5-2B",
        backbone_revision="0d37c7498f54cee3c599d438d895a0a4a8608064",
    ):
        import tempfile
        from pathlib import Path

        import torch
        from DiT4DiT.model.framework.base_framework import baseframework
        from huggingface_hub import snapshot_download
        from omegaconf import OmegaConf

        source = Path(snapshot_download(checkpoint, revision=revision, allow_patterns=f"{run}/*")) / run
        staged = Path(tempfile.mkdtemp())
        (staged / "checkpoints").mkdir()
        (staged / "checkpoints" / "model.pt").symlink_to(source / weights)
        (staged / "dataset_statistics.json").symlink_to(source / "dataset_statistics.json")
        config = OmegaConf.load(source / "config.yaml")
        config.framework.cosmos25.base_model = snapshot_download(backbone, revision=backbone_revision)
        OmegaConf.save(config, staged / "config.yaml")
        self.model = baseframework.from_pretrained(str(staged / "checkpoints" / "model.pt")).to(torch.bfloat16).to("cuda").eval()
        backbone = next(module for module in self.model.modules() if hasattr(module, "text_encoder") and hasattr(module, "_get_prompt_embeds"))
        object.__setattr__(backbone, "text_encoder", backbone._modules.pop("text_encoder").to("cpu"))
        torch.cuda.empty_cache()
        encode, cache = backbone._get_prompt_embeds, {}

        def embeds(prompts, *, device, dtype, max_sequence_length):
            key = (tuple(prompts), max_sequence_length)
            if key not in cache:
                cache[key] = encode(prompts, device=torch.device("cpu"), dtype=dtype, max_sequence_length=max_sequence_length).to("cuda")
            return cache[key]

        backbone._get_prompt_embeds = embeds
        self.stats = next(iter(self.model.norm_stats.values()))["action"]
        print(f"dit4dit: loaded {checkpoint}/{run}@{revision[:7]} on cuda")

    def predict_chunk(self, observation, *, parts=("left_arm", "right_arm", "left_hand", "right_hand", "waist"), width=64, clip=1.0):
        import torch

        state = np.concatenate([np.concatenate([np.sin(observation[part]), np.cos(observation[part])]) for part in parts])
        example = {"image": [np.asarray(observation["image"])], "lang": observation["prompt"], "state": np.pad(state, (0, width - len(state)))[None].astype(np.float32)}
        low, high = np.asarray(self.stats["min"]), np.asarray(self.stats["max"])
        mask = np.asarray(self.stats.get("mask", np.ones_like(low, dtype=bool)))
        head, step = self.model.action_model, {}
        encode, decode = head.action_encoder.forward, head.action_decoder.forward

        def post(raw):
            actions = np.clip(raw[:, : len(low)], -1, 1)
            return np.where(mask, (actions + 1) / 2 * (high - low) + low, actions).astype(np.float32)

        def encoded(actions, timesteps):
            step.update(x=actions, t=timesteps[0] / head.num_timestep_buckets)
            return encode(actions, timesteps)

        def guided(hidden):
            pred = decode(hidden)
            v = pred[:, -step["x"].shape[1] :]
            clean = (step["x"].float() - step["t"] * v.float())[0].cpu().numpy()
            grad = self.guide(post(clean)) * np.where(mask, (high - low) / 2, 1)
            v[..., : len(low)] += torch.as_tensor(grad, dtype=v.dtype, device=v.device).clamp(-clip, clip)
            return pred

        if self.guide is not None:
            head.action_encoder.forward, head.action_decoder.forward = encoded, guided
        try:
            return post(np.asarray(self.model.predict_action(examples=[example])["normalized_actions"][0]))
        finally:
            head.action_encoder.forward, head.action_decoder.forward = encode, decode

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
