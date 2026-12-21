import numpy as np
import rlmesh.adapters as adapt
from vla import libero_action

from starvla_model import StarVLA

class StarVLALibero(StarVLA):
    execution_horizon = 8
    native_chunk = 8
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="bilinear_aa"),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=224, resample="bilinear_aa"),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=libero_action(range=(0.0, 1.0), invert=True, binary=True),
    )

    def load(
        self,
        checkpoint="StarVLA/Qwen3-VL-OFT-LIBERO-4in1",
        revision="1947454be8c0f4de315f4cbde96b874819a6dab3",
        weights="checkpoints/steps_50000_pytorch_model.pt",
        vlm="Qwen/Qwen3-VL-4B-Instruct",
        vlm_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        ddim_steps=10,
    ):
        super().load(checkpoint, revision, weights, vlm, vlm_revision)
        self.ddim_steps = ddim_steps

    def predict_chunk(self, observation):
        example = {"image": [np.asarray(observation["image"]), np.asarray(observation["wrist_image"])], "lang": observation["prompt"]}
        return self.actions(example, do_sample=False, use_ddim=True, num_ddim_steps=self.ddim_steps)
