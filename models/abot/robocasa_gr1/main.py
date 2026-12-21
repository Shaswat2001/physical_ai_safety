import numpy as np
import rlmesh.adapters as adapt
from vla import gr1_spec, gr1_state

from abot_model import ABot

class ABotGR1(ABot):
    execution_horizon = 12
    native_chunk = 16
    spec = gr1_spec(adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="area"))

    def load(
        self,
        checkpoint="acvlab/ABot-M0-Robocasa",
        revision="3aca7318a068176ebb9de180cf9900ea16828205",
        weights="checkpoints/steps_50000_pytorch_model.pt",
        parts=("left_arm", "right_arm", "left_hand", "right_hand", "waist"),
    ):
        super().load(checkpoint, revision, weights)
        self.parts = parts

    def predict_chunk(self, observation, *, clip=1.0):
        state = gr1_state(observation, self.parts)
        example = {"image": [np.asarray(observation["image"])], "lang": observation["prompt"], "state": state[None].astype(np.float32)}
        return self.unnormalize(self.normalized(example, clip))
