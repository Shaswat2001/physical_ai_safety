import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class OpenVLA(Model):
    spec = adapt.ModelSpec(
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

    def load(
        self,
        suite="libero_10",
        checkpoints={
            "libero_10": ("openvla/openvla-7b-finetuned-libero-10", "80970322773f81baa2e22fe495d0487b93a05cfa"),
            "libero_spatial": ("openvla/openvla-7b-finetuned-libero-spatial", "962318cec55ac10993ff0f5f43eda9a270b4c873"),
            "libero_object": ("openvla/openvla-7b-finetuned-libero-object", "287d6cfdf12d07b1449505f66d9bf3550257e9b3"),
            "libero_goal": ("openvla/openvla-7b-finetuned-libero-goal", "fa5ae1e7509348889295bba8e08621d8b55e9baf"),
        },
        code_revision="47a0ec7fc4ec123775a391911046cf33cf9ed83f",
    ):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForVision2Seq, AutoProcessor

        if suite not in checkpoints:
            raise ValueError(f"suite must be one of {sorted(checkpoints)}")
        self.suite = suite
        checkpoint, revision = checkpoints[suite]
        path = snapshot_download(checkpoint, revision=revision)
        self.torch_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, code_revision=code_revision)
        self.model = AutoModelForVision2Seq.from_pretrained(
            path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True, code_revision=code_revision
        ).to(self.torch_device).eval()
        print(f"openvla: loaded {checkpoint}@{revision[:7]} on {self.torch_device}")

    def predict(self, observation):
        import torch
        from PIL import Image

        prompt = f"In: What action should the robot take to {observation['instruction'].lower()}?\nOut:"
        inputs = self.processor(prompt, Image.fromarray(observation["image"])).to(self.torch_device, dtype=torch.bfloat16)
        with torch.inference_mode():
            action = self.model.predict_action(**inputs, unnorm_key=self.suite, do_sample=False)
        return np.asarray(action, dtype=np.float32)
