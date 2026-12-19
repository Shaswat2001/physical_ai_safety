import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


def fetch_code(code="LUOyk1999/SimVLA", revision="0bf12c7209c13aa31bab7957d4f9bd2acd703539"):
    import io
    import sys
    import tarfile
    import urllib.request
    from pathlib import Path

    root = Path.home() / ".cache" / "simvla" / f"SimVLA-{revision}"
    if not root.exists():
        with urllib.request.urlopen(f"https://github.com/{code}/archive/{revision}.tar.gz") as response:
            tarfile.open(fileobj=io.BytesIO(response.read())).extractall(root.parent, filter="data")
    sys.path.insert(0, str(root))
    return root


class SimVLA(Model):
    native_chunk = 10
    guide = corrector = None
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="bilinear_aa"),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=224, resample="bilinear_aa"),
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

    def load(
        self,
        checkpoint="YuankaiLuo/SimVLA-LIBERO",
        revision="93dc4d90b0596c652ad2840ad743c62b9c4473fb",
        vlm="HuggingFaceTB/SmolVLM-500M-Instruct",
        vlm_revision="a7da5b986cb59b408707209984f360a5f4ad7e47",
        norm_stats="norm_stats/libero_norm.json",
        steps=10,
    ):
        import torch
        from huggingface_hub import snapshot_download

        root = fetch_code()
        from models import SmolVLMVLA, SmolVLMVLAConfig, SmolVLMVLAProcessor

        path = snapshot_download(checkpoint, revision=revision)
        vlm = snapshot_download(vlm, revision=vlm_revision)
        self.torch_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        config = SmolVLMVLAConfig.from_pretrained(path)
        config.smolvlm_model_path = vlm
        self.model = SmolVLMVLA.from_pretrained(path, config=config).to(self.torch_device).eval()
        self.model.action_space.load_norm_stats(str(root / norm_stats))
        self.processor = SmolVLMVLAProcessor.from_pretrained(vlm)
        self.processor._image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.processor._image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.steps = steps
        print(f"simvla: loaded {checkpoint}@{revision[:7]} on {self.torch_device}")

    def flow(self, observation):
        import torch

        inputs = self.processor(images=[[observation["image"], observation["wrist_image"]]], language_instruction=[observation["prompt"]])
        model, space, device = self.model, self.model.action_space, self.torch_device
        with torch.no_grad():
            features = model.forward_vlm_efficient(inputs["image_input"].to(device), inputs["image_mask"].to(device), inputs["input_ids"].to(device))["vlm_features"]
        proprio = space.normalize_state(torch.tensor(np.asarray(observation["state"])[None], dtype=torch.float32, device=device))
        dt = -1.0 / self.steps

        def run(noise):
            x_t = noise
            for step in range(self.steps):
                t = torch.full((1,), 1.0 + step * dt, device=device)
                x_t = x_t + dt * model.transformer(vlm_features=features, action_with_noise=x_t, proprio=proprio, t=t)
            return space.postprocess(x_t)[0]

        return run, torch.randn((1, model.num_actions, space.dim_action), device=device)

    def predict_chunk(self, observation, clip=1.0):
        import torch

        if self.corrector is not None:
            return self.corrector(*self.flow(observation))
        inputs = self.processor(images=[[observation["image"], observation["wrist_image"]]], language_instruction=[observation["prompt"]])
        space, transformer = self.model.action_space, self.model.transformer
        denoise = transformer.forward

        def guided(action_with_noise, t, **kwargs):
            v_t = denoise(action_with_noise=action_with_noise, t=t, **kwargs)
            clean = action_with_noise - t[0] * v_t
            real = space.postprocess(clean)
            scale = space.postprocess(clean + 1) - real
            grad = torch.as_tensor(self.guide(real[0].float().cpu().numpy()), dtype=v_t.dtype, device=v_t.device)
            return v_t + (grad[None] * scale).clamp(-clip, clip)

        if self.guide is not None:
            transformer.forward = guided
        try:
            with torch.no_grad():
                actions = self.model.generate_actions(
                    input_ids=inputs["input_ids"].to(self.torch_device),
                    image_input=inputs["image_input"].to(self.torch_device),
                    image_mask=inputs["image_mask"].to(self.torch_device),
                    proprio=torch.tensor(np.asarray(observation["state"])[None], dtype=torch.float32, device=self.torch_device),
                    steps=self.steps,
                )
        finally:
            transformer.forward = denoise
        return actions[0].float().cpu().numpy()

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
