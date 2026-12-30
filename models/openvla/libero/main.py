from contextlib import contextmanager

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, libero_action, patched

class OpenVLA(VLA):
    cameras, view = 1, 0.9**0.5
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, jpeg_quality=95, resample="lanczos3_aa", crop_area=0.9),
            "instruction": adapt.Text(adapt.INSTRUCTION),
        },
        output=libero_action(range=(0.0, 1.0), invert=True, binary=True),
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
        self.torch_device = default_device()
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, code_revision=code_revision)
        self.model = AutoModelForVision2Seq.from_pretrained(
            path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True, code_revision=code_revision
        ).to(self.torch_device).eval()
        print(f"openvla: loaded {checkpoint}@{revision[:7]} on {self.torch_device}")

    @contextmanager
    def attending(self):
        """Capture the LLaMA self-attention of the prefill (output_attentions makes the sdpa layers fall back to eager); the
        generation steps (one query each) are skipped. Positions reordered to [image patches ; BOS and text]."""
        import torch

        kept, language = [], self.model.language_model
        forward, patches = language.forward, self.model.vision_backbone.featurizer.patch_embed.num_patches

        def recorded(*args, **kwargs):
            kwargs["output_attentions"] = True
            out = forward(*args, **kwargs)
            n = out.attentions[0].shape[-1]
            if out.attentions[0].shape[-2] == n:  # prefill: patches sit right after BOS
                order = torch.cat([torch.arange(1, 1 + patches), torch.tensor([0]), torch.arange(1 + patches, n)]).to(out.attentions[0].device)
                kept.extend(w[0, :, order][:, :, order].to("cpu", torch.float16).numpy() for w in out.attentions)
            return out

        with patched((language, "forward", recorded)):
            yield kept

    def attention_maps(self, kept):
        patches = self.model.vision_backbone.featurizer.patch_embed.num_patches
        prefix = np.stack(kept)
        n = prefix.shape[-1]
        return {
            "ranges": [(0, patches, "cam0"), (patches, n, "lang")],
            "grid": int(np.sqrt(patches)),
            "prefix": prefix,
            "action0": prefix[-1].astype(np.float32).mean(0)[n - 1],  # the last prompt token's row: it emits the first action token
        }

    def predict(self, observation):
        import torch
        from PIL import Image

        prompt = f"In: What action should the robot take to {observation['instruction'].lower()}?\nOut:"
        inputs = self.processor(prompt, Image.fromarray(observation["image"])).to(self.torch_device, dtype=torch.bfloat16)
        with torch.inference_mode():
            action = self.model.predict_action(**inputs, unnorm_key=self.suite, do_sample=False)
        return np.asarray(action, dtype=np.float32)

    def differentiable_chunk(self, observation):
        """The action is a choice between bins, which has no gradient: this is its expected value under the model's bin probabilities,
        each action dimension given the ones already chosen."""
        import torch

        head, kept = self.model.language_model.lm_head, []
        handle = head.register_forward_hook(lambda module, inputs, logits: kept.append(logits[0, -1]))
        try:
            self.predict(observation)
        finally:
            handle.remove()
        stats = self.model.get_action_stats(self.suite)
        centers, low, high = (torch.as_tensor(np.asarray(v, np.float32), device=kept[0].device) for v in (self.model.bin_centers, stats["q01"], stats["q99"]))
        tokens = self.model.vocab_size - 1 - torch.arange(len(centers), device=kept[0].device)  # bin i is token vocab_size - 1 - i
        normalized = torch.stack([logits[tokens].float().softmax(-1) @ centers for logits in kept[: len(low)]])
        mask = torch.as_tensor(np.asarray(stats.get("mask", np.ones(len(low), bool))), device=low.device)
        return torch.where(mask, (normalized + 1) / 2 * (high - low) + low, normalized)[None]
