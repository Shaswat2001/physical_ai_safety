import numpy as np
import rlmesh.adapters as adapt

from rldx_model import RLDX


class RLDXGR1(RLDX):
    native_chunk = 16
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, stack=4, stride=2),
            "left_arm": adapt.State(adapt.JOINT_POS, part=adapt.LEFT_ARM),
            "left_hand": adapt.State(adapt.GRIPPER_POS, part=adapt.LEFT_ARM),
            "right_arm": adapt.State(adapt.JOINT_POS, part=adapt.RIGHT_ARM),
            "right_hand": adapt.State(adapt.GRIPPER_POS, part=adapt.RIGHT_ARM),
            "waist": adapt.State(adapt.JOINT_POS, part=adapt.TORSO),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.LEFT_ARM, dim=7),
            adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.LEFT_ARM, dim=6),
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.RIGHT_ARM, dim=7),
            adapt.Actuator(adapt.ACTION_GRIPPER, part=adapt.RIGHT_ARM, dim=6),
            adapt.Actuator(adapt.ACTION_JOINT_POS, part=adapt.TORSO, dim=3),
        ),
    )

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
