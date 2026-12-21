import numpy as np
import rlmesh.adapters as adapt
from vla import gr1_spec

from rldx_model import RLDX

class RLDXGR1(RLDX):
    execution_horizon = 16
    native_chunk = 16
    spec = gr1_spec(adapt.Image(adapt.IMAGE_PRIMARY, stack=4, stride=2), ("left_arm", "left_hand", "right_arm", "right_hand", "waist"))

    def load(
        self,
        checkpoint="RLWRLD/RLDX-1-FT-GR1",
        revision="7666697afcf0d3fcaecafb37f662771f28ed8644",
        parts=("left_arm", "left_hand", "right_arm", "right_hand", "waist"),
    ):
        super().load(checkpoint, revision)
        self.action_keys = parts

    def batch(self, observation):
        return {
            "video.ego_view": np.asarray(observation["image"])[None],
            **{f"state.{part}": np.asarray(observation[part], dtype=np.float32)[None, None] for part in self.action_keys},
            "annotation.human.coarse_action": [observation["prompt"]],
        }
