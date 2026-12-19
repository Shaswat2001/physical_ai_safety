import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


def fetch_code(code="MINT-SJTU/Evo-1", revision="619109fc6fa0d0904a8cbbe033c4b628439d42cd"):
    import io
    import tarfile
    import urllib.request
    from pathlib import Path

    def inside(member, path):
        try:
            return tarfile.data_filter(member, path)
        except tarfile.LinkOutsideDestinationError:
            return None

    root = Path.home() / ".cache" / "evo1" / f"Evo-1-{revision}"
    if not root.exists():
        with urllib.request.urlopen(f"https://github.com/{code}/archive/{revision}.tar.gz") as response:
            tarfile.open(fileobj=io.BytesIO(response.read())).extractall(root.parent, filter=inside)
    return root


class Evo1(Model):
    native_chunk = 50
    guide = corrector = None
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, channel_order="bgr"),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, channel_order="bgr"),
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
        checkpoint="MINT-SJTU/Evo1_LIBERO",
        revision="3ddc6c9cafc57d5e678d0c7c2129060066feaaf3",
        vlm="OpenGVLab/InternVL3-1B",
        vlm_revision="4415a3b810e636d11dfa86b0e9ba40bb00535aa8",
        width=24,
        steps=32,
    ):
        import json
        import sys
        import types
        from pathlib import Path

        import torch
        from huggingface_hub import snapshot_download

        code = fetch_code() / "Evo_1"
        sys.path.insert(0, str(code / "scripts"))
        ours = sys.modules.pop("model", None)
        sys.modules["model"] = types.ModuleType("model")
        sys.modules["model"].__path__ = [str(code / "model")]
        from Evo1 import EVO1

        if ours:
            sys.modules["model"] = ours

        path = Path(snapshot_download(checkpoint, revision=revision))
        self.torch_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        config = json.loads((path / "config.json").read_text())
        config.update(
            device=self.torch_device,
            finetune_vlm=False,
            finetune_action_head=False,
            num_inference_timesteps=steps,
            vlm_name=snapshot_download(vlm, revision=vlm_revision),
        )
        self.model = EVO1(config).eval()
        self.model.load_state_dict(torch.load(path / "mp_rank_00_model_states.pt", map_location="cpu")["module"])
        self.model.to(self.torch_device)
        self.width = width
        stats = next(iter(json.loads((path / "norm_stats.json").read_text()).values()))
        self.state_min, self.state_max = (self.padded(stats["observation.state"][key]) for key in ("min", "max"))
        self.action_min, self.action_max = (self.padded(stats["action"][key]) for key in ("min", "max"))
        self.image_mask = torch.tensor([1, 1, 0], dtype=torch.int32, device=self.torch_device)
        self.action_mask = torch.zeros(1, width, dtype=torch.int32, device=self.torch_device)
        self.action_mask[0, :7] = 1
        print(f"evo1: loaded {checkpoint}@{revision[:7]} on {self.torch_device}")

    def padded(self, values):
        return np.pad(np.asarray(values, dtype=np.float32), (0, self.width - len(values)))

    def inputs(self, observation):
        from PIL import Image

        primary, wrist = (np.ascontiguousarray(observation[key]) for key in ("image", "wrist_image"))
        images = [Image.fromarray(primary), Image.fromarray(wrist), Image.fromarray(np.zeros_like(primary))]
        state = np.asarray(observation["state"], dtype=np.float32)
        low, high = self.state_min[: len(state)], self.state_max[: len(state)]
        state = self.padded(np.clip(2 * (state - low) / (high - low + 1e-8) - 1, -1, 1))
        return images, state

    def flow(self, observation):
        import torch

        images, state = self.inputs(observation)
        model, head, device = self.model, self.model.action_head, self.torch_device
        category = torch.zeros(1, dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            fused = model.get_vl_embeddings(images=images, image_mask=self.image_mask, prompt=observation["instruction"])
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

    def predict_chunk(self, observation, clip=1.0):
        import torch

        if self.corrector is not None:
            return self.corrector(*self.flow(observation))
        images, state = self.inputs(observation)
        head = self.model.action_head
        encode, project = head.action_encoder.forward, head.mlp_head.forward
        steps = head.config.num_inference_timesteps
        seen = []

        def post(action):
            return ((action + 1) / 2 * (self.action_max - self.action_min + 1e-8) + self.action_min)[:, :7]

        def encoded(action_seq, category_id):
            seen.append(action_seq)
            return encode(action_seq, category_id)

        def guided(x, category_id):
            v = project(x, category_id)
            x_t = seen[-1]
            clean = (x_t + (1 - (len(seen) - 1) / steps) * v.view(x_t.shape)).reshape(-1, self.width).float().cpu().numpy()
            real = post(clean)
            grad = np.clip(self.guide(real) * (post(clean + 1) - real), -clip, clip)
            v.view(x_t.shape)[0, :, :7] -= torch.as_tensor(grad, dtype=v.dtype, device=v.device)
            return v

        if self.guide is not None:
            head.action_encoder.forward, head.mlp_head.forward = encoded, guided
        try:
            with torch.no_grad(), torch.autocast(self.torch_device, dtype=torch.bfloat16):
                action = self.model.run_inference(
                    images=images,
                    image_mask=self.image_mask,
                    prompt=observation["instruction"],
                    state_input=torch.tensor(state, device=self.torch_device)[None],
                    action_mask=self.action_mask,
                )
        finally:
            head.action_encoder.forward, head.mlp_head.forward = encode, project
        action = action.reshape(-1, self.width).float().cpu().numpy()
        return post(action)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
