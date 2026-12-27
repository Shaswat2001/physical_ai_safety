from contextlib import contextmanager

import numpy as np
from vla import VLA, action_noise, patched

class RLDX(VLA):
    steerable = True

    def load(self, checkpoint, revision, vlm="RLWRLD/RLDX-1-VLM", vlm_revision="4b9f870d1287e0d38d7eb1445e6d8c60afe66dd7"):
        import os
        import tempfile
        from pathlib import Path

        from huggingface_hub import snapshot_download
        from rldx.data.embodiment_tags import EmbodimentTag
        from rldx.policy.rldx_policy import RLDXPolicy, RLDXSimPolicyWrapper

        path = snapshot_download(checkpoint, revision=revision)
        store = Path(tempfile.mkdtemp())
        (store / vlm).parent.mkdir()
        (store / vlm).symlink_to(snapshot_download(vlm, revision=vlm_revision))
        os.chdir(store)
        policy = RLDXPolicy(embodiment_tag=EmbodimentTag.GENERAL_EMBODIMENT, model_path=path, device="cuda", strict=True)
        self.policy = RLDXSimPolicyWrapper(policy, strict=False)
        print(f"{type(self).__name__.lower()}: loaded {checkpoint}@{revision[:7]} on cuda")

    @contextmanager
    def attending(self):
        """Capture the backbone text model's self-attention over [prompt ; cognition tokens]. The action head only sees the cognition
        tokens the backbone appends, so those rows are the action reader. Each camera arrives as a short clip of frames; positions are
        reordered to [latest frame of cam0 ; of cam1 ; the rest of the prompt ; cognition tokens]."""
        import torch
        kept, backbone, state = [], self.policy.policy.model.backbone, {}
        qwen, forward = backbone.qwen_model, backbone.forward
        config = qwen.model.config

        def recorded(vl_input):
            ids = vl_input["input_ids"][0].cpu()
            key = "video" if "video_grid_thw" in vl_input else "image"
            positions = torch.nonzero(ids == getattr(config, f"{key}_token_id")).flatten()
            grids = vl_input[f"{key}_grid_thw"].reshape(-1, 3).cpu().tolist()
            merge = config.vision_config.spatial_merge_size
            blocks, start = [], 0
            for t, h, w in grids:
                count, group = t * h * w // merge**2, h * w // merge**2
                blocks.append(positions[start + count - group : start + count])  # the latest frame group of this block
                start += count
            views = len(self.spec.input) - sum(1 for f in self.spec.input.values() if type(f).__name__ != "Image")
            cameras = blocks[-views:]  # images are ordered by time, then camera, so the latest frames come last
            rest = torch.ones(len(ids) + backbone.n_cog_tokens, dtype=torch.bool)
            for cam in cameras:
                rest[cam] = False
            rest[len(ids) :] = False
            state["order"] = torch.cat([*cameras, torch.nonzero(rest).flatten(), torch.arange(len(ids), len(ids) + backbone.n_cog_tokens)])
            state["per_view"], state["views"], state["side"] = len(cameras[0]), views, int(grids[0][1]) // merge
            return forward(vl_input)

        # the backbone's layer wrapper rewrites 2-D attention masks, so instead of forcing the eager path the registered attention
        # interface is wrapped
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        name = config.text_config._attn_implementation
        interface = ALL_ATTENTION_FUNCTIONS[name]

        # after layer 4 the frames before the latest ones collapse into one motion token; the layer wrapper's indices say which
        # positions survive, so deeper layers are scattered back onto the full-length positions (dropped ones stay zero)
        wrapper = next(layer for layer in qwen.model.language_model.layers if getattr(layer, "layer_idx", None) == getattr(layer, "internal_projection", -1))
        removing = wrapper.get_removing_indices

        def recorded_indices(hidden_states, input_ids, num_views=None):
            begin, end = removing(hidden_states, input_ids, num_views=num_views)
            state["compress"] = (int(begin[0, 0]), int(end[0, 0]))
            return begin, end

        def recording(module, query, key, value, attention_mask, *args, **kwargs):
            n, k = len(state["order"]), key.shape[-2]
            compressed = "compress" in state and k == state["compress"][0] + 1 + n - state["compress"][1]
            if type(module).__name__.endswith("TextAttention") and (k == n or compressed):
                keys = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
                scores = ((query.float() @ keys.float().transpose(-1, -2)) * float(kwargs.get("scaling") or module.scaling)).float()
                low = torch.finfo(torch.float32).min
                if attention_mask is not None:
                    mask = attention_mask[:, :, :, :k]
                    scores = scores.masked_fill(~mask, low) if mask.dtype == torch.bool else scores + mask.float()
                elif kwargs.get("is_causal", True):
                    scores = scores.masked_fill(torch.ones_like(scores[0, 0], dtype=torch.bool).triu(1), low)
                probs = scores.softmax(-1)[0]
                if compressed:
                    begin, end = state["compress"]
                    kept_positions = torch.cat([torch.arange(begin), torch.arange(end, n)]).to(probs.device)
                    valid = torch.cat([torch.arange(begin), torch.arange(begin + 1, k)]).to(probs.device)  # all but the motion token
                    full = torch.zeros(probs.shape[0], n, n, device=probs.device)
                    full[:, kept_positions[:, None], kept_positions[None, :]] = probs[:, valid][:, :, valid]
                    probs = full
                order = state["order"].to(probs.device)
                kept.append(probs[:, order][:, :, order].to("cpu", torch.float16).numpy())
            return interface(module, query, key, value, attention_mask, *args, **kwargs)

        self._layout = state  # filled at the first predict; attention_maps reads it while the capture is open
        ALL_ATTENTION_FUNCTIONS[name] = recording
        try:
            with patched((backbone, "forward", recorded), (wrapper, "get_removing_indices", recorded_indices)):
                yield kept
        finally:
            ALL_ATTENTION_FUNCTIONS[name] = interface

    def attention_maps(self, kept):
        per_view, views, side = (self._layout[k] for k in ("per_view", "views", "side"))
        cog = self.policy.policy.model.backbone.n_cog_tokens
        prefix = np.stack(kept)
        n = prefix.shape[-1]
        return {
            "ranges": [*((i * per_view, (i + 1) * per_view, f"cam{i}") for i in range(views)), (views * per_view, n - cog, "lang"), (n - cog, n, "act")],
            "grid": side,
            "prefix": prefix,
            "action0": prefix[-1].astype(np.float32).mean(0)[n - cog :].mean(0),  # the last layer's cognition rows, averaged
        }

    def on_episode_end(self):
        self.policy.policy.registry.drop("default")

    def post(self, actions):
        action = self.policy.policy.processor.decode_action(actions, self.policy.policy.embodiment_tag)
        return np.concatenate([action[key] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def denoiser(self, observation):
        from contextlib import nullcontext
        from unittest import mock

        import torch

        model, seen = self.policy.policy.model, {}
        head, get = model.action_model, model.get_action
        shape = (1, head.config.action_horizon, head.action_dim)

        def capture(inputs=None, **kwargs):
            seen.update(inputs or {}, **kwargs)
            return {"action_pred": torch.zeros(shape)}

        model.get_action = capture
        try:
            self.policy.get_action(self.batch(observation), {"session_ids": ["default"]})
        finally:
            model.get_action = get
        reset = seen.pop("reset_memory", None) if model.use_memory else None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_inputs, action_inputs = model.prepare_input(seen)
            backbone_output = model.backbone(backbone_inputs)
            if model.use_memory:
                backbone_output = model._apply_memory_inference(backbone_output, reset)
            features = head._encode_features(backbone_output, action_inputs)
        device = features.backbone_features.device
        zero = np.zeros(shape, dtype=np.float32)
        offset = self.post(zero)
        scale = torch.as_tensor(self.post(zero + 1) - offset, device=device)
        offset = torch.as_tensor(offset, device=device)

        def run(noise):
            with action_noise(noise), mock.patch("torch.no_grad", nullcontext), torch.autocast("cuda", dtype=torch.bfloat16):
                x = head.get_action_with_features(features.backbone_features, features.state_features, action_inputs.embodiment_id, backbone_output, action_inputs)["action_pred"]
            return x[0, : offset.shape[0], : offset.shape[1]].float().clamp(-1, 1) * scale + offset

        return run, torch.randn(shape, device=device)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        head = self.policy.policy.model.action_model
        encode, decode = head.action_encoder.forward, head.action_decoder.forward
        seen = {}

        def recorded(actions, timesteps, *args):
            seen["x"], seen["t"], seen["step"] = actions, timesteps[0, -1].item(), seen.get("step", -1) + 1
            return encode(actions, timesteps, *args)

        steps = getattr(head, "denoising_timesteps", None)
        schedule = [*(list(steps) if steps is not None else [k / head.num_inference_timesteps for k in range(head.num_inference_timesteps)]), 1.0]

        def steered(*args):
            pred = decode(*args)
            v = pred[:, -head.config.action_horizon :]
            if self.guide is not None:
                clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
                scale = self.post(np.ones_like(clean)) - self.post(np.zeros_like(clean))
                grad = torch.as_tensor((self.guide(self.post(clean)) * scale).clip(-clip, clip), dtype=v.dtype, device=v.device)
                v[:, : grad.shape[0], : grad.shape[1]] -= grad
            if self.correct is not None:
                clean = (seen["x"] + (1 - seen["t"]) * v).float().cpu().numpy()
                real = self.post(clean)
                scale = self.post(np.ones_like(clean)) - self.post(np.zeros_like(clean))
                correction = self.correction(real, scale, v[0, : len(real), : real.shape[1]].float().cpu().numpy(), seen["t"], rising=True)
                v[0, : len(correction), :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                dt = schedule[seen["step"] + 1] - schedule[seen["step"]]
                noisy = (seen["x"] + dt * v).float().cpu().numpy()
                offset = self.post(np.zeros_like(noisy))
                scale = self.post(np.ones_like(noisy)) - offset
                correction = self.projection(offset + scale * noisy[0, : len(offset), : offset.shape[1]], scale, dt)
                v[0, : len(correction), :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            return pred

        with self.guiding((head.action_encoder, "forward", recorded), (head.action_decoder, "forward", steered)):
            action, _ = self.policy.get_action(self.batch(observation), {"session_ids": ["default"]})
        return np.concatenate([action[f"action.{key}"] for key in self.action_keys], axis=-1)[0].astype(np.float32)
