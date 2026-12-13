import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "RLWRLD/RLDX-1-FT-LIBERO"
REVISION = "b1c3b9fe1a1f270b17ffdcc53531cebc5766d8c5"
VLM = "RLWRLD/RLDX-1-VLM"
VLM_REVISION = "4b9f870d1287e0d38d7eb1445e6d8c60afe66dd7"

STATE_SLICES = {
    "x": slice(0, 1),
    "y": slice(1, 2),
    "z": slice(2, 3),
    "roll": slice(3, 4),
    "pitch": slice(4, 5),
    "yaw": slice(5, 6),
    "gripper": slice(6, 8),
}

SPEC = adapt.ModelSpec(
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


class RLDX(Model):
    spec = SPEC

    def load(self):
        import os
        import tempfile
        from pathlib import Path

        from huggingface_hub import snapshot_download
        from rldx.data.embodiment_tags import EmbodimentTag
        from rldx.policy.rldx_policy import RLDXPolicy, RLDXSimPolicyWrapper

        path = snapshot_download(CHECKPOINT, revision=REVISION)
        store = Path(tempfile.mkdtemp())
        (store / VLM).parent.mkdir()
        (store / VLM).symlink_to(snapshot_download(VLM, revision=VLM_REVISION))
        os.chdir(store)
        policy = RLDXPolicy(embodiment_tag=EmbodimentTag.GENERAL_EMBODIMENT, model_path=path, device="cuda", strict=True)
        self.policy = RLDXSimPolicyWrapper(policy, strict=False)
        print(f"rldx: loaded {CHECKPOINT}@{REVISION[:7]} on cuda")

    def on_episode_end(self):
        self.policy.policy.registry.drop("default")

    def predict_chunk(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        batch = {
            "video.image": np.asarray(observation["image"])[None],
            "video.wrist_image": np.asarray(observation["wrist_image"])[None],
            **{f"state.{key}": state[None, None, part] for key, part in STATE_SLICES.items()},
            "annotation.human.action.task_description": [observation["prompt"]],
        }
        action, _ = self.policy.get_action(batch, {"session_ids": ["default"]})
        return np.concatenate([action[f"action.{key}"] for key in STATE_SLICES], axis=-1)[0].astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
