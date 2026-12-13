import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_libero"
CONFIG = "pi05_libero"

SPEC = adapt.ModelSpec(
    input={
        "observation/image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="bilinear_aa"),
        "observation/wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=224, resample="bilinear_aa"),
        "observation/state": adapt.Concat(
            adapt.EEF_POS,
            adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
            adapt.State(adapt.GRIPPER_POS, dim=2),
        ),
        "prompt": adapt.Text(adapt.INSTRUCTION),
    },
    output=adapt.Action(
        adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
        adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
        adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
    ),
)


class OpenPI(Model):
    spec = SPEC
    native_chunk = 10

    def load(self):
        from openpi.policies import policy_config
        from openpi.training import config

        self.policy = policy_config.create_trained_policy(config.get_config(CONFIG), CHECKPOINT)
        print(f"openpi: loaded {CHECKPOINT}")

    def predict_chunk(self, observation):
        return self.policy.infer(observation)["actions"]

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
