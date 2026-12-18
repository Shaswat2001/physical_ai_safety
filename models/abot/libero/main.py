import numpy as np
import rlmesh.adapters as adapt

from abot_model import ABot


class ABotLibero(ABot):
    native_chunk = 10
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="area"),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=224, resample="area"),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0.0, 1.0), invert=True, binary=True),
        ),
    )

    def load(
        self,
        checkpoint="acvlab/ABot-M0-LIBERO",
        revision="bc204e79a139d79c13d004bea6ceaca31c778986",
        weights="checkpoints/steps_40000_pytorch_model.pt",
        vggt="facebook/VGGT-1B",
        vggt_revision="860abec7937da0a4c03c41d3c269c366e82abdf9",
    ):
        super().load(checkpoint, revision, weights, vggt=vggt, vggt_revision=vggt_revision)

    def predict_chunk(self, observation, clip=1.0):
        example = {"image": [np.asarray(observation["image"]), np.asarray(observation["wrist_image"])], "lang": observation["prompt"]}
        return self.unnormalize(self.normalized(example, clip)[:, -7:])
