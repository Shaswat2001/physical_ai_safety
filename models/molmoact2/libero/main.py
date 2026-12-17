import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class MolmoAct2(Model):
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=378, allow_upscale=True),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=378, allow_upscale=True),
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

    def load(self, checkpoint="allenai/MolmoAct2-LIBERO", revision="0d24a92bd1faf321ef497c3bbd5681af97c65aa2", norm_tag="libero", steps=10):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        path = snapshot_download(checkpoint, revision=revision)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, extra_special_tokens={})
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
        ).to(device).eval()
        self.norm_tag, self.steps = norm_tag, steps
        print(f"molmoact2: loaded {checkpoint}@{revision[:7]} on {device}")

    def predict_chunk(self, observation):
        import torch
        from PIL import Image

        with torch.inference_mode():
            out = self.model.predict_action(
                processor=self.processor,
                images=[Image.fromarray(observation["image"]), Image.fromarray(observation["wrist_image"])],
                task=observation["prompt"],
                state=np.asarray(observation["state"], dtype=np.float32),
                norm_tag=self.norm_tag,
                inference_action_mode="continuous",
                enable_depth_reasoning=False,
                num_steps=self.steps,
                normalize_language=True,
            )
        actions = out.actions.float().cpu().numpy() if torch.is_tensor(out.actions) else np.asarray(out.actions)
        return actions.reshape(-1, 7).astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
