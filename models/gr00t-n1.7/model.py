import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "nvidia/GR00T-N1.7-LIBERO"
REVISION = "2ea293aa20ba7cf5bbf3ba17a5fbcb1a01cbfe21"
SUITE = "libero_10"
BACKBONE = "nvidia/Cosmos-Reason2-2B"
BACKBONE_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"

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
        "image": adapt.Image(adapt.IMAGE_PRIMARY, size=256, fit="pad"),
        "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=256, fit="pad"),
        "state": adapt.Concat(
            adapt.EEF_POS,
            adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
            adapt.State(adapt.GRIPPER_POS, dim=2),
        ),
        "instruction": adapt.Text(adapt.INSTRUCTION),
    },
    output=adapt.Action(
        adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
        adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
        adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0.0, 1.0), invert=True, binary=True),
    ),
)


class Gr00tN17(Model):
    spec = SPEC
    native_chunk = 16

    def load(self):
        import os
        import tempfile
        from pathlib import Path

        from gr00t.policy import Gr00tPolicy
        from huggingface_hub import snapshot_download

        path = snapshot_download(CHECKPOINT, revision=REVISION, allow_patterns=f"{SUITE}/*")
        store = Path(tempfile.mkdtemp())
        (store / BACKBONE).parent.mkdir()
        (store / BACKBONE).symlink_to(snapshot_download(BACKBONE, revision=BACKBONE_REVISION))
        os.chdir(store)
        self.policy = Gr00tPolicy(embodiment_tag="libero_sim", model_path=f"{path}/{SUITE}", device="cuda")
        config = self.policy.modality_configs
        self.action_keys = list(config["action"].modality_keys)
        self.language_key = config["language"].modality_keys[0]
        print(f"gr00t-n1.7: loaded {CHECKPOINT}/{SUITE}@{REVISION[:7]} on cuda")

    def on_episode_end(self):
        self.policy.reset()

    def predict_chunk(self, observation):
        state = np.asarray(observation["state"], dtype=np.float32)
        batch = {
            "video": {key: np.asarray(observation[key], dtype=np.uint8)[None, None] for key in ("image", "wrist_image")},
            "state": {key: state[None, None, part] for key, part in STATE_SLICES.items()},
            "language": {self.language_key: [[observation["instruction"]]]},
        }
        action, _ = self.policy.get_action(batch)
        return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
