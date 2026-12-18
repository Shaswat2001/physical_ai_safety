import numpy as np
import rlmesh.adapters as adapt

from rldx_model import RLDX


class RLDXLibero(RLDX):
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, stack=4, stride=2),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, stack=4, stride=2),
            "state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
            ),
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
        checkpoint="RLWRLD/RLDX-1-FT-LIBERO",
        revision="b1c3b9fe1a1f270b17ffdcc53531cebc5766d8c5",
        state_slices={"x": (0, 1), "y": (1, 2), "z": (2, 3), "roll": (3, 4), "pitch": (4, 5), "yaw": (5, 6), "gripper": (6, 8)},
    ):
        super().load(checkpoint, revision)
        self.state_slices = {key: slice(*bounds) for key, bounds in state_slices.items()}
        self.action_keys = list(self.state_slices)

    def batch(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        return {
            "video.image": np.asarray(observation["image"])[None],
            "video.wrist_image": np.asarray(observation["wrist_image"])[None],
            **{f"state.{key}": state[None, None, part] for key, part in self.state_slices.items()},
            "annotation.human.action.task_description": [observation["prompt"]],
        }

    def post(self, actions):
        action = self.policy.policy.processor.decode_action(actions, self.policy.policy.embodiment_tag)
        return np.concatenate([action["eef_pos_delta"], action["eef_rot_delta"], 1.0 - action["gripper_close"]], axis=-1)[0].astype(np.float32)
