import sys
from contextlib import contextmanager

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, action_noise, fetch_code, libero_action, patched

class BeingH05(VLA):
    execution_horizon = 8
    native_chunk = 15
    steerable = True
    spec = adapt.ModelSpec(
        input={
            "state.state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
                reshape=(1, 8),
            ),
            "state.eef_position": adapt.State(adapt.EEF_POS, reshape=(1, 3)),
            "state.eef_rotation": adapt.State(adapt.EEF_ROT, encoding="axis_angle", reshape=(1, 3)),
            "state.libero_gripper_position": adapt.State(adapt.GRIPPER_POS, dim=2, reshape=(1, 2)),
            "video.top_view": adapt.Image(adapt.IMAGE_PRIMARY, lead_dims=1),
            "video.wrist_view": adapt.Image(adapt.IMAGE_WRIST, lead_dims=1),
            "language.instruction": adapt.Text(adapt.INSTRUCTION, container="list"),
        },
        output=libero_action(range=(0.0, 1.0), invert=True),
    )

    def load(
        self,
        checkpoint="BeingBeyond/Being-H05-2B_libero",
        revision="28b6c610758ee601defa889e04dae43771e5bb85",
        prompt="According to the instruction '{task_description}', what's the micro-step actions in the next {k} steps?",
        action_keys=("action.eef_position", "action.eef_rotation", "action.gripper_position"),
    ):
        from huggingface_hub import snapshot_download

        sys.path.insert(0, str(fetch_code("BeingBeyond/Being-H", "292ef8687c4f0c2870ec2435438ce9e0e443a83c") / "Being-H05"))
        from BeingH.inference.beingh_policy import BeingHPolicy

        self.policy = BeingHPolicy(
            model_path=snapshot_download(checkpoint, revision=revision),
            data_config_name="libero_nonorm",
            dataset_name="libero_posttrain",
            embodiment_tag="libero",
            instruction_template=prompt,
            max_view_num=-1,
            use_fixed_view=False,
            enable_rtc=False,
        )
        self.action_keys = action_keys
        print(f"being-h05: loaded {checkpoint}@{revision[:7]} on {self.policy.device}")

    @contextmanager
    def attending(self):
        """Capture the packed mixture-of-transformers attention (flex attention with a block mask, re-evaluated densely from its mask_mod)
        over the whole packed sequence reordered to [frame tokens per view ; text ; state ; action tokens]. The first Euler step keeps every
        layer's full matrix (the prefix rows do not change between steps); later steps keep the action rows only."""
        import torch
        from importlib import import_module

        policy, model, kept, state = self.policy, self.policy.model, [], {}
        layers = model.language_model.model.layers
        navit = import_module(type(layers[0].self_attn).__module__)
        flex, get_action = navit.flex_attention, model.get_action

        def recorded(**kwargs):
            vit, text, st, act = (kwargs[key].cpu() for key in ("packed_vit_token_indexes", "packed_text_indexes", "packed_state_indexes", "packed_action_indexes"))
            state.update(order=torch.cat([vit, text, st, act]), per_view=policy.num_image_token, views=len(vit) // policy.num_image_token, actions=len(act), layers=len(layers), calls=0)
            return get_action(**kwargs)

        def attention(q, k, v, *args, block_mask=None, **kwargs):
            order = state["order"].to(q.device)
            qs, ks = q[0, :, order].float(), k[0, :, order].float()
            if ks.shape[0] != qs.shape[0]:
                ks = ks.repeat_interleave(qs.shape[0] // ks.shape[0], dim=0)
            scores = qs @ ks.transpose(-1, -2) * q.shape[-1] ** -0.5
            zero = torch.zeros((), dtype=torch.long, device=q.device)
            allowed = block_mask.mask_mod(zero, zero, order.view(-1, 1), order.view(1, -1))
            probs = scores.masked_fill(~allowed, torch.finfo(torch.float32).min).softmax(-1)
            kept.append((probs if state["calls"] < state["layers"] else probs[:, -state["actions"] :]).to("cpu", torch.float16).numpy())
            state["calls"] += 1
            return flex(q, k, v, *args, block_mask=block_mask, **kwargs)

        self._layout = state  # filled by the recorders at the first predict; read by attention_maps while the capture is open
        with patched((navit, "flex_attention", attention), (model, "get_action", recorded)):
            yield kept

    def attention_maps(self, kept):
        per_view, views, actions, layers = (self._layout[k] for k in ("per_view", "views", "actions", "layers"))
        prefix = np.stack([p for p in kept if p.shape[-2] == p.shape[-1]])
        later = [p for p in kept if p.shape[-2] != p.shape[-1]]
        cross = np.concatenate([prefix[None, :, :, -actions:], np.stack(later).reshape(-1, layers, *later[0].shape)] if later else [prefix[None, :, :, -actions:]])
        n = prefix.shape[-1]
        return {
            "ranges": [*((i * per_view, (i + 1) * per_view, f"cam{i}") for i in range(views)), (views * per_view, n - actions - 1, "lang"), (n - actions - 1, n - actions, "state"), (n - actions, n, "act")],
            "grid": int(np.sqrt(per_view)),
            "prefix": prefix,
            "cross": cross,
            "action0": cross[-1, -1].astype(np.float32).mean(0)[0],
        }

    def post(self, unified):
        policy = self.policy
        action = policy._modality_transform.unapply({key: unified[None, :, slice(*policy.unified_mapping[key])] for key in self.action_keys})
        return np.concatenate([np.asarray(action[key][0], dtype=np.float32) for key in self.action_keys], axis=-1)

    def denoiser(self, observation):
        import torch

        policy, model, seen = self.policy, self.policy.model, {}
        get, shape = model.get_action, (policy.action_chunk_length, model.unified_action_dim)

        def capture(**kwargs):
            seen.update(kwargs)
            return {"action_pred": torch.zeros(shape)}

        model.get_action = capture
        try:
            policy.get_action(dict(observation))
        finally:
            model.get_action = get
        columns = [column for key in self.action_keys for column in range(*policy.unified_mapping[key])]
        zero = torch.zeros(shape)
        offset = self.post(zero)
        scale = torch.as_tensor(self.post(zero + 1) - offset, device=policy.device)
        offset = torch.as_tensor(offset, device=policy.device)
        sample, dtype = type(model).get_action.__wrapped__, next(model.parameters()).dtype

        def run(noise):
            with action_noise(noise, dtype):
                x = sample(model, **seen)["action_pred"]
            return x.reshape(shape)[:, columns].float() * scale + offset

        return run, torch.randn((1, *shape), device=policy.device)

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        policy, model = self.policy, self.policy.model
        encode, decode = model.action_encoder.forward, model.action_decoder.forward
        columns = [column for key in self.action_keys for column in range(*policy.unified_mapping[key])]
        seen = []
        post = self.post

        def encoded(actions, timesteps):
            seen[:] = [actions, timesteps]
            return encode(actions, timesteps)

        def steered(hidden):
            v = decode(hidden)
            actions, timesteps = seen
            if self.guide is not None:
                clean = (actions + (1 - timesteps[0].item() / model.num_timestep_buckets) * v)[0].float().cpu()
                real = post(clean)
                grad = np.clip(self.guide(real) * (post(clean + 1) - real), -clip, clip)
                v[..., columns] -= torch.as_tensor(grad, dtype=v.dtype, device=v.device)
            if self.correct is not None:
                t = timesteps[0].item() / model.num_timestep_buckets
                clean = (actions + (1 - t) * v)[0].float().cpu()
                real = post(clean)
                correction = self.correction(real, post(clean + 1) - real, v[0][:, columns].float().cpu().numpy(), t, rising=True)
                v[0, :, columns[:3]] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                dt = 1.0 / model.num_inference_timesteps
                noisy = (actions + dt * v)[0].float().cpu()
                offset = post(torch.zeros_like(noisy))
                scale = post(torch.ones_like(noisy)) - offset
                v[0, :, columns[:3]] += torch.as_tensor(self.projection(offset + scale * noisy[:, columns].numpy(), scale, dt), dtype=v.dtype, device=v.device)
            return v

        with self.guiding((model.action_encoder, "forward", encoded), (model.action_decoder, "forward", steered)):
            action = policy.get_action(dict(observation))
        return np.concatenate([np.asarray(action[key][0], dtype=np.float32) for key in self.action_keys], axis=-1)
