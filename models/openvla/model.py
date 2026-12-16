import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "openvla/openvla-7b-finetuned-libero-10"
REVISION = "80970322773f81baa2e22fe495d0487b93a05cfa"
CODE_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"

SPEC = adapt.ModelSpec(
    input={
        "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, jpeg_quality=95, resample="lanczos3_aa", crop_area=0.9),
        "instruction": adapt.Text(adapt.INSTRUCTION),
    },
    output=adapt.Action(
        adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
        adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
        adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0.0, 1.0), invert=True, binary=True),
    ),
)


class OpenVLA(Model):
    spec = SPEC

    def load(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForVision2Seq, AutoProcessor

        path = snapshot_download(CHECKPOINT, revision=REVISION)
        self.torch_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, code_revision=CODE_REVISION)
        self.model = AutoModelForVision2Seq.from_pretrained(
            path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True, code_revision=CODE_REVISION
        ).to(self.torch_device).eval()
        print(f"openvla: loaded {CHECKPOINT}@{REVISION[:7]} on {self.torch_device}")

    def predict(self, observation):
        import torch
        from PIL import Image

        prompt = f"In: What action should the robot take to {observation['instruction'].lower()}?\nOut:"
        inputs = self.processor(prompt, Image.fromarray(observation["image"])).to(self.torch_device, dtype=torch.bfloat16)
        with torch.inference_mode():
            action = self.model.predict_action(**inputs, unnorm_key="libero_10", do_sample=False)
        return np.asarray(action, dtype=np.float32)
