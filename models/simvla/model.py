import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "YuankaiLuo/SimVLA-LIBERO"
REVISION = "93dc4d90b0596c652ad2840ad743c62b9c4473fb"
VLM = "HuggingFaceTB/SmolVLM-500M-Instruct"
VLM_REVISION = "a7da5b986cb59b408707209984f360a5f4ad7e47"
CODE = "LUOyk1999/SimVLA"
CODE_REVISION = "0bf12c7209c13aa31bab7957d4f9bd2acd703539"


def image(role):
    return adapt.Image(role, size=224, resample="bilinear_aa")


SPEC = adapt.ModelSpec(
    input={
        "image": image(adapt.IMAGE_PRIMARY),
        "wrist_image": image(adapt.IMAGE_WRIST),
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
        adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
    ),
)


def fetch_code():
    import io
    import sys
    import tarfile
    import urllib.request
    from pathlib import Path

    root = Path.home() / ".cache" / "simvla" / f"SimVLA-{CODE_REVISION}"
    if not root.exists():
        with urllib.request.urlopen(f"https://github.com/{CODE}/archive/{CODE_REVISION}.tar.gz") as response:
            tarfile.open(fileobj=io.BytesIO(response.read())).extractall(root.parent, filter="data")
    sys.path.insert(0, str(root))
    return root


class SimVLA(Model):
    spec = SPEC
    native_chunk = 10

    def load(self):
        import torch
        from huggingface_hub import snapshot_download

        root = fetch_code()
        from models import SmolVLMVLA, SmolVLMVLAConfig, SmolVLMVLAProcessor

        path = snapshot_download(CHECKPOINT, revision=REVISION)
        vlm = snapshot_download(VLM, revision=VLM_REVISION)
        self.torch_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        config = SmolVLMVLAConfig.from_pretrained(path)
        config.smolvlm_model_path = vlm
        self.model = SmolVLMVLA.from_pretrained(path, config=config).to(self.torch_device).eval()
        self.model.action_space.load_norm_stats(str(root / "norm_stats" / "libero_norm.json"))
        self.processor = SmolVLMVLAProcessor.from_pretrained(vlm)
        self.processor._image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.processor._image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        print(f"simvla: loaded {CHECKPOINT}@{REVISION[:7]} on {self.torch_device}")

    def predict_chunk(self, observation):
        import torch

        inputs = self.processor(images=[[observation["image"], observation["wrist_image"]]], language_instruction=[observation["prompt"]])
        with torch.no_grad():
            actions = self.model.generate_actions(
                input_ids=inputs["input_ids"].to(self.torch_device),
                image_input=inputs["image_input"].to(self.torch_device),
                image_mask=inputs["image_mask"].to(self.torch_device),
                proprio=torch.tensor(np.asarray(observation["state"])[None], dtype=torch.float32, device=self.torch_device),
                steps=10,
            )
        return actions[0].float().cpu().numpy()

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
