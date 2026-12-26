from contextlib import contextmanager

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, default_device, eager, libero_action, patched

class XiaomiRobotics0(VLA):
    execution_horizon = 10
    steerable = True
    spec = adapt.ModelSpec(
        input={
            "base": adapt.Image(adapt.IMAGE_PRIMARY),
            "wrist_left": adapt.Image(adapt.IMAGE_WRIST),
            "state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
                pad_to=32,
            ),
            "language": adapt.Text(adapt.INSTRUCTION),
        },
        output=libero_action(range=(-1.0, 1.0)),
    )

    def load(
        self,
        checkpoint="XiaomiRobotics/Xiaomi-Robotics-0-LIBERO",
        revision="fc04bbdcc53e498695cfad95d1199091396ef55b",
        robot_type="libero_all",
        prompt=(
            "<|im_start|>user\nThe following observations are captured from multiple views.\n"
            "# Base View\n<|vision_start|><|image_pad|><|vision_end|>\n"
            "# Left-Wrist View\n<|vision_start|><|image_pad|><|vision_end|>\n"
            "Generate robot actions for the task:\n{} /no_cot<|im_end|>\n<|im_start|>assistant\n<cot></cot><|im_end|>\n"
        ),
        steps=5,
    ):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        path = snapshot_download(checkpoint, revision=revision)
        device = default_device()
        self.model = AutoModel.from_pretrained(
            path, trust_remote_code=True, attn_implementation="eager", dtype=torch.bfloat16
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, use_fast=False)
        self.robot_type, self.prompt, self.steps = robot_type, prompt, steps
        self.rng = np.random.default_rng()
        print(f"xiaomi-robotics-0: loaded {checkpoint}@{revision[:7]} on {device}")

    def inputs(self, observation):
        import torch

        device, dtype = self.model.device, self.model.dtype
        prompt = self.prompt.format(observation["language"].capitalize() + ".")
        inputs = self.processor(
            text=[prompt], images=[observation["base"], observation["wrist_left"]], padding=True, return_tensors="pt"
        ).to(device)
        state = torch.from_numpy(np.asarray(observation["state"])).to(device, dtype).view(1, 1, -1)
        mask = self.processor.get_action_mask(self.robot_type).to(device, dtype)
        return inputs, state, mask

    @contextmanager
    def attending(self):
        """Capture the Qwen3-VL text model's self-attention (eager path, positions reordered to [base ; wrist ; text]) and the DiT's
        attention from [sink ; state ; actions] over [the VLM's cached prefix ; itself] at every Euler step."""
        import torch
        from importlib import import_module

        kept, model = [], self.model
        modeling = import_module(type(model).__module__)
        attention = type(next(m for m in model.dit.modules() if type(m).__name__ == "Attention"))
        text_forward, dit_forward, inputs, state = modeling.eager_attention_forward, attention.forward, self.inputs, {}

        def recorded(observation):
            out = inputs(observation)
            ids = out[0]["input_ids"][0].cpu()
            image = ids == model.vlm.config.image_token_id
            cameras = torch.nonzero(image).flatten()
            state["order"], state["per_view"] = torch.cat([cameras, torch.nonzero(~image).flatten()]), len(cameras) // 2
            return out

        def text(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            out, weights = text_forward(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
            if type(module).__name__ == "Qwen3VLTextAttention":
                order = state["order"].to(weights.device)
                kept.append(weights[0, :, order][:, :, order].to("cpu", torch.float16).numpy())
            return out, weights

        def dit(attn, hidden_state, past_key_values, position_embeds, attn_mask=None):
            b, q_len, _ = hidden_state.size()
            q, k, _ = attn.qkv_proj(hidden_state).view(b, q_len, 3, attn.num_heads, attn.head_dim).unbind(2)
            q, k = attn.q_norm(q).transpose(1, 2), attn.k_norm(k).transpose(1, 2)
            q, k = modeling.apply_rotary_pos_emb(q, k, *position_embeds)
            k = torch.cat([modeling.repeat_kv(past_key_values[0], attn.num_key_value_groups), k], dim=-2)
            scores = (q.float() @ k.float().transpose(-1, -2)) * attn.head_dim**-0.5
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, torch.finfo(torch.float32).min)
            n = past_key_values[0].shape[-2]
            order = torch.cat([state["order"].to(scores.device), torch.arange(n, k.shape[-2], device=scores.device)])
            kept.append(scores.softmax(-1)[0][:, :, order].to("cpu", torch.float16).numpy())
            return dit_forward(attn, hidden_state, past_key_values, position_embeds, attn_mask)

        self._layout = state  # filled by the recorders at the first predict; read by attention_maps while the capture is open
        with eager(model.vlm.config.text_config), patched((modeling, "eager_attention_forward", text), (attention, "forward", dit), (self, "inputs", recorded)):
            yield kept

    def attention_maps(self, kept):
        per_view, actions, steps = self._layout["per_view"], self.model.config.action_length, self.steps
        prefix = np.stack([p for p in kept if p.shape[-1] == p.shape[-2]])
        n = prefix.shape[-1]
        dit = np.stack([p for p in kept if p.shape[-1] != p.shape[-2]])
        dit = dit.reshape(steps, -1, *dit.shape[1:])
        cross = dit[..., -actions:, :n]
        row = cross[-1, -1].astype(np.float32).mean(0)[0]
        return {
            "ranges": [(0, per_view, "cam0"), (per_view, 2 * per_view, "cam1"), (2 * per_view, n, "lang")],
            "grid": int(np.sqrt(per_view)),
            "prefix": prefix,
            "expert_self": dit,
            "cross": cross,
            "action0": row / row.sum(),  # the DiT row also covers sink, state and action tokens; the share over the prefix is drawn
        }

    def denoiser(self, observation):
        import torch

        inputs, state, mask = self.inputs(observation)
        model, denoise, seen = self.model, self.model.dit_forward, {}

        def capture(noisy_action, t, **kwargs):
            seen.update(kwargs)
            return torch.zeros_like(noisy_action)

        model.dit_forward = capture
        try:
            model(**inputs, state=state, action_mask=mask, seed=0, num_steps=1)
        finally:
            model.dit_forward = denoise

        def run(noise):
            x = noise.to(model.dtype)
            for step in range(self.steps):
                t = torch.full((1, 1, 1), step / self.steps, device=x.device, dtype=x.dtype)
                x = x + denoise(noisy_action=x, t=t, **seen) / self.steps
            return self.processor.decode_action(x, robot_type=self.robot_type)[0, :, :7]

        return run, torch.randn(mask.shape, device=model.device)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        inputs, state, mask = self.inputs(observation)
        model, denoise = self.model, self.model.dit_forward

        def real_units(x):
            real = self.processor.decode_action(x.float(), robot_type=self.robot_type)[..., :7]
            return real, self.processor.decode_action(x.float() + 1, robot_type=self.robot_type)[..., :7] - real

        def steered(noisy_action, t, **kwargs):
            v = denoise(noisy_action=noisy_action, t=t, **kwargs)
            if self.guide is not None:
                real, scale = real_units(noisy_action + (1 - t) * v)
                grad = torch.as_tensor(self.guide(real[0].cpu().numpy()), dtype=scale.dtype, device=v.device)
                v[..., :7] -= (grad[None] * scale).clamp(-clip, clip).to(v.dtype)
            if self.correct is not None:
                real, scale = real_units(noisy_action + (1 - t) * v)
                correction = self.correction(real[0].cpu().numpy(), scale[0].cpu().numpy(), v[0, :, :7].float().cpu().numpy(), float(t.reshape(-1)[0]), rising=True)
                v[0, :, :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                noisy = (noisy_action + v / self.steps).float()
                offset, scale = real_units(torch.zeros_like(noisy))
                real = offset + scale * noisy[..., :7]
                v[0, :, :3] += torch.as_tensor(self.projection(real[0].cpu().numpy(), scale[0].cpu().numpy(), 1 / self.steps), dtype=v.dtype, device=v.device)
            return v

        with self.guiding((model, "dit_forward", steered)), torch.no_grad():
            outputs = self.model(**inputs, state=state, action_mask=mask, seed=int(self.rng.integers(2**31)), num_steps=self.steps)
        return self.processor.decode_action(outputs.actions, robot_type=self.robot_type).float().cpu().numpy()[0, :, :7]
