import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class OpenVLAOFT(Model):
    native_chunk = 8
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, jpeg_quality=95, resample="lanczos3_aa", crop_area=0.9),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=224, jpeg_quality=95, resample="lanczos3_aa", crop_area=0.9),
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

    def load(
        self,
        suite="libero_10",
        checkpoints={
            "libero_10": ("moojink/openvla-7b-oft-finetuned-libero-10", "95220f9a3421a7ff12d4218e73d09ade830fa9a3", 150000),
            "libero_spatial": ("moojink/openvla-7b-oft-finetuned-libero-spatial", "6d0231af0e48c5985f1ff86908f4674b84bc049b", 150000),
            "libero_object": ("moojink/openvla-7b-oft-finetuned-libero-object", "4c89574e1c538b6c102f43f0526d60a9d3650148", 150000),
            "libero_goal": ("moojink/openvla-7b-oft-finetuned-libero-goal", "c2d0f9fbbd82674683b397ff923168a12f6a307b", 50000),
        },
    ):
        import json
        from pathlib import Path

        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForVision2Seq, AutoProcessor

        from heads import L1RegressionActionHead, ProprioProjector

        if suite not in checkpoints:
            raise ValueError(f"suite must be one of {sorted(checkpoints)}")
        checkpoint, revision, step = checkpoints[suite]
        self.unnorm_key = f"{suite}_no_noops"
        path = Path(snapshot_download(checkpoint, revision=revision))
        self.torch_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
        )
        self.model.vision_backbone.set_num_images_in_input(2)
        self.model.eval().to(self.torch_device)
        self.model.norm_stats = json.loads((path / "dataset_statistics.json").read_text())
        self.proprio_stats = self.model.norm_stats[self.unnorm_key]["proprio"]

        def component(module, name):
            state = torch.load(path / f"{name}--{step}_checkpoint.pt", weights_only=True)
            module.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
            return module.to(torch.bfloat16).to(self.torch_device).eval()

        self.action_head = component(L1RegressionActionHead(self.model.llm_dim), "action_head")
        self.proprio_projector = component(ProprioProjector(self.model.llm_dim), "proprio_projector")
        print(f"openvla-oft: loaded {checkpoint}@{revision[:7]} on {self.torch_device}")

    def predict_chunk(self, observation):
        import torch
        from PIL import Image

        prompt = f"In: What action should the robot take to {observation['instruction'].lower()}?\nOut:"
        primary, wrist = (
            self.processor(prompt, Image.fromarray(observation[key])).to(self.torch_device, dtype=torch.bfloat16)
            for key in ("image", "wrist_image")
        )
        primary["pixel_values"] = torch.cat([primary["pixel_values"], wrist["pixel_values"]], dim=1)
        low, high = np.array(self.proprio_stats["q01"]), np.array(self.proprio_stats["q99"])
        mask = np.array(self.proprio_stats.get("mask", np.ones_like(low, dtype=bool)))
        state = np.asarray(observation["state"])
        proprio = np.clip(np.where(mask, 2 * (state - low) / (high - low + 1e-8) - 1, state), -1, 1)
        with torch.inference_mode():
            chunk, _ = self.model.predict_action(
                **primary,
                unnorm_key=self.unnorm_key,
                do_sample=False,
                proprio=proprio,
                proprio_projector=self.proprio_projector,
                noisy_action_projector=None,
                action_head=self.action_head,
                use_film=False,
            )
        return np.asarray(chunk, dtype=np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
