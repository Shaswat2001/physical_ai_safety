import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "acvlab/ABot-M0-LIBERO"
REVISION = "bc204e79a139d79c13d004bea6ceaca31c778986"
WEIGHTS = "checkpoints/steps_40000_pytorch_model.pt"
VLM = "StarVLA/Qwen3-VL-4B-Instruct-Action"
VLM_REVISION = "ada21835b2a13ec0456d02f0b630e7ab91a43ef3"
VGGT = "facebook/VGGT-1B"
VGGT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"


def image(role):
    return adapt.Image(role, size=224, resample="area")


SPEC = adapt.ModelSpec(
    input={
        "image": image(adapt.IMAGE_PRIMARY),
        "wrist_image": image(adapt.IMAGE_WRIST),
        "prompt": adapt.Text(adapt.INSTRUCTION),
    },
    output=adapt.Action(
        adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
        adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
        adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0.0, 1.0), invert=True, binary=True),
    ),
)


class ABot(Model):
    spec = SPEC
    native_chunk = 10

    def load(self):
        import os
        import tempfile
        from pathlib import Path

        import torch
        from ABot.model.framework import build_framework
        from ABot.model.framework.share_tools import dict_to_namespace, read_mode_config
        from huggingface_hub import snapshot_download

        weights = Path(snapshot_download(CHECKPOINT, revision=REVISION)) / WEIGHTS
        store = Path(tempfile.mkdtemp())
        (store / VGGT).parent.mkdir()
        (store / VGGT).symlink_to(snapshot_download(VGGT, revision=VGGT_REVISION))
        os.chdir(store)
        config, stats = read_mode_config(weights)
        config["framework"]["qwenvl"]["base_vlm"] = snapshot_download(VLM, revision=VLM_REVISION)
        config["trainer"]["pretrained_checkpoint"] = None
        self.model = build_framework(cfg=dict_to_namespace(config))
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.to(torch.bfloat16).to("cuda").eval()
        self.stats = next(iter(stats.values()))["action"]
        print(f"abot: loaded {CHECKPOINT}@{REVISION[:7]} on cuda")

    def predict_chunk(self, observation):
        example = {"image": [np.asarray(observation["image"]), np.asarray(observation["wrist_image"])], "lang": observation["prompt"]}
        actions = np.clip(np.asarray(self.model.predict_action(examples=[example])["normalized_actions"][0])[:, -7:], -1, 1)
        low, high = np.asarray(self.stats["min"]), np.asarray(self.stats["max"])
        mask = np.asarray(self.stats.get("mask", np.ones_like(low, dtype=bool)))
        return np.where(mask, (actions + 1) / 2 * (high - low) + low, actions).astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
