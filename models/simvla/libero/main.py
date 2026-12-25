import sys
from contextlib import contextmanager

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, eager, fetch_code, libero_action, patched, recorded

class SimVLA(VLA):
    execution_horizon = 5
    native_chunk = 10
    steerable = True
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
        output=libero_action(range=(-1.0, 1.0)),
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

        root = fetch_code("LUOyk1999/SimVLA", "0bf12c7209c13aa31bab7957d4f9bd2acd703539")
        sys.path.insert(0, str(root))
        from models import SmolVLMVLA, SmolVLMVLAConfig, SmolVLMVLAProcessor

        path = snapshot_download(checkpoint, revision=revision)
        vlm = snapshot_download(vlm, revision=vlm_revision)
        self.torch_device = default_device()
        config = SmolVLMVLAConfig.from_pretrained(path)
        config.smolvlm_model_path = vlm
        self.model = SmolVLMVLA.from_pretrained(path, config=config).to(self.torch_device).eval()
        self.model.action_space.load_norm_stats(str(root / norm_stats))
        self.processor = SmolVLMVLAProcessor.from_pretrained(vlm)
        self.processor._image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.processor._image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.steps = steps
        print(f"simvla: loaded {checkpoint}@{revision[:7]} on {self.torch_device}")

    @contextmanager
    def attending(self):
        """Capture the SmolVLM text model's self-attention (LLaMA eager path) and the action transformer's self-attention over
        [actions ; prefix] at every Euler step; yields the list of (heads, queries, keys) float16 probabilities."""
        import torch
        from transformers.models.llama import modeling_llama

        kept, attention = [], type(self.model.transformer.blocks[0].attn)
        original = attention.forward

        def forward(attn, x):
            b, t, _ = x.shape
            q, k, _ = attn.qkv(x).reshape(b, t, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            q, k = attn.q_norm(q), attn.k_norm(k)
            kept.append(((q.float() @ k.float().transpose(-2, -1)) * attn.scale).softmax(-1)[0].to("cpu", torch.float16).numpy())
            return original(attn, x)

        text = self.model.vlm.model.text_model
        with eager(text.config), patched((modeling_llama, "eager_attention_forward", recorded(kept, modeling_llama.eager_attention_forward)), (attention, "forward", forward)):
            yield kept

    def attention_maps(self, kept):
        """prefix (layers, heads, N, N) over [view tokens ; text]; expert_self (steps, depth, heads, A+N, A+N) over [actions ; prefix];
        cross = its action rows over the prefix columns."""
        config, chunk, steps = self.model.vlm.config, self.model.num_actions, self.steps
        n = kept[0].shape[-1]
        per_view = (self.processor.image_size // config.vision_config.patch_size) ** 2 // config.scale_factor**2
        expert = np.stack([p for p in kept if p.shape[-1] == n + chunk])
        expert = expert.reshape(steps, -1, *expert.shape[1:])
        cross = expert[..., :chunk, chunk:]
        row = cross[-1, -1].astype(np.float32).mean(0)[0]
        return {
            "ranges": [(0, per_view, "cam0"), (per_view, 2 * per_view, "cam1"), (2 * per_view, n, "lang")],
            "grid": int(np.sqrt(per_view)),
            "prefix": np.stack([p for p in kept if p.shape[-1] == n]),
            "expert_self": expert,
            "cross": cross,
            "action0": row / row.sum(),  # the expert row also covers the action tokens; the share over the prefix is what is drawn
        }

    def denoiser(self, observation):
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

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        inputs = self.processor(images=[[observation["image"], observation["wrist_image"]]], language_instruction=[observation["prompt"]])
        space, transformer = self.model.action_space, self.model.transformer
        denoise = transformer.forward

        def real_units(x):
            real = space.postprocess(x)
            return real, space.postprocess(x + 1) - real

        def steered(action_with_noise, t, **kwargs):
            v_t = denoise(action_with_noise=action_with_noise, t=t, **kwargs)
            if self.guide is not None:
                real, scale = real_units(action_with_noise - t[0] * v_t)
                grad = torch.as_tensor(self.guide(real[0].float().cpu().numpy()), dtype=v_t.dtype, device=v_t.device)
                v_t = v_t + (grad[None] * scale).clamp(-clip, clip)
            if self.correct is not None:
                real, scale = real_units(action_with_noise - t[0] * v_t)
                correction = self.correction(real[0].float().cpu().numpy(), scale[0].float().cpu().numpy(), v_t[0, :, : real.shape[-1]].float().cpu().numpy(), float(t[0]))
                v_t = v_t.clone()
                v_t[0, :, :3] += torch.as_tensor(correction, dtype=v_t.dtype, device=v_t.device)
            if self.project is not None:
                dt = -1.0 / self.steps
                real, scale = real_units(action_with_noise + dt * v_t)
                v_t = v_t.clone()
                v_t[0, :, :3] += torch.as_tensor(self.projection(real[0].float().cpu().numpy(), scale[0].float().cpu().numpy(), dt), dtype=v_t.dtype, device=v_t.device)
            return v_t

        with self.guiding((transformer, "forward", steered)), torch.no_grad():
            actions = self.model.generate_actions(
                input_ids=inputs["input_ids"].to(self.torch_device),
                image_input=inputs["image_input"].to(self.torch_device),
                image_mask=inputs["image_mask"].to(self.torch_device),
                proprio=torch.tensor(np.asarray(observation["state"])[None], dtype=torch.float32, device=self.torch_device),
                steps=self.steps,
            )
        return actions[0].float().cpu().numpy()
