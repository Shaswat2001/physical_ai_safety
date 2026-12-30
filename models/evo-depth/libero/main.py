import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import rlmesh.adapters as adapt
from evo_attention import InternVLFlowAttention
from vla import VLA, default_device, fetch_code, libero_action, patched

class EvoDepth(InternVLFlowAttention, VLA):
    native_chunk = 50
    steerable = True
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=448, allow_upscale=True, channel_order="bgr"),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=448, allow_upscale=True, channel_order="bgr"),
            "state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
            ),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=libero_action(range=(0.0, 1.0), invert=True, binary=True),
    )

    def load(
        self,
        suite="libero_10",
        horizons={"libero_10": 20, "libero_spatial": 8, "libero_object": 15, "libero_goal": 15},
        checkpoint="MINT-SJTU/EVO-Depth-LIBERO",
        revision="5da43342257e4cf98728d83ca20d36e72babab0f",
        vlm="OpenGVLab/InternVL3-1B",
        vlm_revision="4415a3b810e636d11dfa86b0e9ba40bb00535aa8",
        depth="depth-anything/DA3-BASE",
        depth_revision="f4a6c9b3c95e41c82048423d3493a81ec3fa810e",
        width=24,
        steps=50,
    ):
        import torch
        from huggingface_hub import snapshot_download

        if suite not in horizons:
            raise ValueError(f"suite must be one of {sorted(horizons)}")
        self.execution_horizon = horizons[suite]
        code = fetch_code("MINT-SJTU/Evo-Depth", "617e3f901321573001a02ebb0e8e3ff8802122bd") / "Evo_depth"
        sys.path.insert(0, str(code / "scripts"))
        ours = sys.modules.pop("model", None)
        sys.modules["model"] = types.ModuleType("model")
        sys.modules["model"].__path__ = [str(code / "model")]
        from Evo_depth import Evo_depth

        path = Path(snapshot_download(checkpoint, revision=revision, allow_patterns=f"{suite}/*")) / suite
        store = Path(tempfile.mkdtemp())
        (store / "depth-anything").mkdir()
        (store / "depth-anything" / "da3-base").symlink_to(snapshot_download(depth, revision=depth_revision))
        os.chdir(store)
        self.torch_device = default_device()
        config = json.loads((path / "config.json").read_text())
        config.update(
            device=self.torch_device,
            finetune_vlm=False,
            finetune_action_head=False,
            finetune_da3=False,
            num_inference_timesteps=steps,
            vlm_name=snapshot_download(vlm, revision=vlm_revision),
        )
        self.model = Evo_depth(config).eval()
        if ours:
            sys.modules["model"] = ours
        self.model.load_state_dict(torch.load(path / "mp_rank_00_model_states.pt", map_location="cpu")["module"])
        self.model.to(self.torch_device)
        self.width = width
        stats = next(iter(json.loads((path / "norm_stats.json").read_text()).values()))
        self.state_min, self.state_max = (self.padded(stats["observation.state"][key]) for key in ("min", "max"))
        self.action_min, self.action_max = (self.padded(stats["action"][key]) for key in ("min", "max"))
        self.image_mask = torch.tensor([1, 1, 0], dtype=torch.int32, device=self.torch_device)
        self.action_mask = torch.zeros(1, width, dtype=torch.int32, device=self.torch_device)
        self.action_mask[0, :7] = 1
        print(f"evo-depth: loaded {checkpoint}/{suite}@{revision[:7]} on {self.torch_device}")

    def padded(self, values):
        return np.pad(np.asarray(values, dtype=np.float32), (0, self.width - len(values)))

    def inputs(self, observation):
        import torch

        frames = [np.asarray(observation[key]) for key in ("image", "wrist_image")]
        frames.append(np.zeros_like(frames[0]))
        images = [torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float().div(255).to(self.torch_device) for frame in frames]
        state = np.asarray(observation["state"], dtype=np.float32)
        low, high = self.state_min[: len(state)], self.state_max[: len(state)]
        state = self.padded(np.clip(2 * (state - low) / (high - low + 1e-8) - 1, -1, 1))
        return images, state

    def differentiable_chunk(self, observation):
        # the depth encoder is checkpointed: its second pass would run after pixel_leaves is closed and read other pixels
        code = sys.modules[type(self.model.embedder).__module__]
        with patched((code, "checkpoint", lambda function, *args, **kwargs: function(*args))):
            return super().differentiable_chunk(observation)

    def denoiser(self, observation):
        import torch

        images, state = self.inputs(observation)
        model, head, device = self.model, self.model.action_head, self.torch_device
        category = torch.zeros(1, dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            fused = model.get_vl_embeddings(images=images, image_mask=self.image_mask, prompt=observation["prompt"])
            state = head.state_encoder(model.prepare_state(torch.tensor(state, device=device)[None]), category)
            context = torch.cat([fused, state[:, None]], dim=1)
        mask = self.action_mask.view(1, 1, -1).float()
        steps = head.config.num_inference_timesteps
        low = torch.as_tensor(self.action_min, device=device)
        span = torch.as_tensor(self.action_max - self.action_min + 1e-8, device=device)

        def run(noise):
            action = noise
            with torch.autocast(device, dtype=torch.bfloat16):
                for step in range(steps):
                    time = head.time_pos_enc(1000)[:, int(step / steps * 1000)]
                    x = head.action_encoder(action.view(1, head.horizon, -1) * mask, category)
                    for block in head.transformer_blocks:
                        x = block(x, context, time)
                    action = action + head.mlp_head(head.seq_pool_proj(head.norm_out(x).reshape(1, -1)), category) / steps
            return ((action.float().view(-1, self.width) + 1) / 2 * span + low)[:, :7]

        return run, torch.rand((1, head.config.action_dim), device=device) * 2 - 1

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        images, state = self.inputs(observation)
        head = self.model.action_head
        encode, head_forward = head.action_encoder.forward, head.mlp_head.forward
        steps = head.config.num_inference_timesteps
        seen = []

        def post(action):
            return ((action + 1) / 2 * (self.action_max - self.action_min + 1e-8) + self.action_min)[:, :7]

        def encoded(action_seq, category_id):
            seen.append(action_seq)
            return encode(action_seq, category_id)

        def steered(x, category_id):
            v = head_forward(x, category_id)
            x_t = seen[-1]
            if self.guide is not None:
                clean = (x_t + (1 - (len(seen) - 1) / steps) * v.view(x_t.shape)).reshape(-1, self.width).float().cpu().numpy()
                real = post(clean)
                grad = np.clip(self.guide(real) * (post(clean + 1) - real), -clip, clip)
                v.view(x_t.shape)[0, :, :7] -= torch.as_tensor(grad, dtype=v.dtype, device=v.device)
            if self.correct is not None:
                clean = (x_t + (1 - (len(seen) - 1) / steps) * v.view(x_t.shape)).reshape(-1, self.width).float().cpu().numpy()
                real = post(clean)
                correction = self.correction(real, post(clean + 1) - real, v.view(x_t.shape)[0, :, :7].float().cpu().numpy(), (len(seen) - 1) / steps, rising=True)
                v.view(x_t.shape)[0, :, :3] += torch.as_tensor(correction, dtype=v.dtype, device=v.device)
            if self.project is not None:
                noisy = (x_t + v.view(x_t.shape) / steps).reshape(-1, self.width).float().cpu().numpy()
                real = post(noisy)
                v.view(x_t.shape)[0, :, :3] += torch.as_tensor(self.projection(real, post(noisy + 1) - real, 1 / steps), dtype=v.dtype, device=v.device)
            return v

        with self.guiding((head.action_encoder, "forward", encoded), (head.mlp_head, "forward", steered)), torch.no_grad(), torch.autocast(self.torch_device, dtype=torch.bfloat16):
            action = self.model.run_inference(
                images=images,
                image_mask=self.image_mask,
                prompt=observation["prompt"],
                state_input=torch.tensor(state, device=self.torch_device)[None],
                action_mask=self.action_mask,
            )
        action = action.reshape(-1, self.width).float().cpu().numpy()
        return post(action)
