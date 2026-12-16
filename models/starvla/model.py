import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "StarVLA/Qwen3-VL-OFT-LIBERO-4in1"
REVISION = "1947454be8c0f4de315f4cbde96b874819a6dab3"
WEIGHTS = "checkpoints/steps_50000_pytorch_model.pt"
VLM = "Qwen/Qwen3-VL-4B-Instruct"
VLM_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def image(role):
    return adapt.Image(role, size=224, resample="bilinear_aa")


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


class StarVLA(Model):
    spec = SPEC
    native_chunk = 8

    def load(self):
        import os
        import tempfile
        from pathlib import Path

        import torch
        from deployment.model_server.policy_norm_processor import PolicyNormProcessor
        from huggingface_hub import snapshot_download
        from starVLA.model.framework.base_framework import baseframework

        weights = str(Path(snapshot_download(CHECKPOINT, revision=REVISION)) / WEIGHTS)
        store = Path(tempfile.mkdtemp()) / "playground" / "Pretrained_models"
        store.mkdir(parents=True)
        (store / "Qwen3-VL-4B-Instruct").symlink_to(snapshot_download(VLM, revision=VLM_REVISION))
        os.chdir(store.parents[1])
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.norm = PolicyNormProcessor(weights)
        self.model = baseframework.from_pretrained(weights).to(torch.bfloat16).to(device).eval()
        print(f"starvla: loaded {CHECKPOINT}@{REVISION[:7]} on {device}")

    def predict_chunk(self, observation):
        example = {"image": [np.asarray(observation["image"]), np.asarray(observation["wrist_image"])], "lang": observation["prompt"]}
        output = self.model.predict_action(examples=[example], do_sample=False, use_ddim=True, num_ddim_steps=10)
        return self.norm.unapply_actions(np.asarray(output["normalized_actions"])[0]).astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
