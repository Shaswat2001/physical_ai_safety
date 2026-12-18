import numpy as np
import rlmesh.adapters as adapt

from abot_model import ABot


class ABotGR1(ABot):
    native_chunk = 16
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
        checkpoint="acvlab/ABot-M0-Robocasa",
        revision="3aca7318a068176ebb9de180cf9900ea16828205",
        weights="checkpoints/steps_50000_pytorch_model.pt",
        parts=("left_arm", "right_arm", "left_hand", "right_hand", "waist"),
    ):
        super().load(checkpoint, revision, weights)
        self.parts = parts

    def predict_chunk(self, observation, clip=1.0):
        state = np.concatenate([np.concatenate([np.sin(observation[part]), np.cos(observation[part])]) for part in self.parts])
        example = {"image": [np.asarray(observation["image"])], "lang": observation["prompt"], "state": state[None].astype(np.float32)}
        return self.unnormalize(self.normalized(example, clip))
