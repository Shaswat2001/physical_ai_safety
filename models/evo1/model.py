import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

CHECKPOINT = "MINT-SJTU/Evo1_LIBERO"
REVISION = "3ddc6c9cafc57d5e678d0c7c2129060066feaaf3"
VLM = "OpenGVLab/InternVL3-1B"
VLM_REVISION = "4415a3b810e636d11dfa86b0e9ba40bb00535aa8"
CODE = "MINT-SJTU/Evo-1"
CODE_REVISION = "619109fc6fa0d0904a8cbbe033c4b628439d42cd"
WIDTH = 24

SPEC = adapt.ModelSpec(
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


def fetch_code():
    import io
    import tarfile
    import urllib.request
    from pathlib import Path

    def inside(member, path):
        try:
            return tarfile.data_filter(member, path)
        except tarfile.LinkOutsideDestinationError:
            return None

    root = Path.home() / ".cache" / "evo1" / f"Evo-1-{CODE_REVISION}"
    if not root.exists():
        with urllib.request.urlopen(f"https://github.com/{CODE}/archive/{CODE_REVISION}.tar.gz") as response:
            tarfile.open(fileobj=io.BytesIO(response.read())).extractall(root.parent, filter=inside)
    return root


def padded(values):
    return np.pad(np.asarray(values, dtype=np.float32), (0, WIDTH - len(values)))


class Evo1(Model):
    spec = SPEC
    native_chunk = 50

    def load(self):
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

        path = Path(snapshot_download(CHECKPOINT, revision=REVISION))
        self.torch_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        config = json.loads((path / "config.json").read_text())
        config.update(
            device=self.torch_device,
            finetune_vlm=False,
            finetune_action_head=False,
            num_inference_timesteps=32,
            vlm_name=snapshot_download(VLM, revision=VLM_REVISION),
        )
        self.model = EVO1(config).eval()
        self.model.load_state_dict(torch.load(path / "mp_rank_00_model_states.pt", map_location="cpu")["module"])
        self.model.to(self.torch_device)
        stats = next(iter(json.loads((path / "norm_stats.json").read_text()).values()))
        self.state_min, self.state_max = (padded(stats["observation.state"][key]) for key in ("min", "max"))
        self.action_min, self.action_max = (padded(stats["action"][key]) for key in ("min", "max"))
        self.image_mask = torch.tensor([1, 1, 0], dtype=torch.int32, device=self.torch_device)
        self.action_mask = torch.zeros(1, WIDTH, dtype=torch.int32, device=self.torch_device)
        self.action_mask[0, :7] = 1
        print(f"evo1: loaded {CHECKPOINT}@{REVISION[:7]} on {self.torch_device}")

    def predict_chunk(self, observation):
        import torch
        from PIL import Image

        primary, wrist = (np.ascontiguousarray(observation[key]) for key in ("image", "wrist_image"))
        images = [Image.fromarray(primary), Image.fromarray(wrist), Image.fromarray(np.zeros_like(primary))]
        state = np.asarray(observation["state"], dtype=np.float32)
        low, high = self.state_min[: len(state)], self.state_max[: len(state)]
        state = np.pad(np.clip(2 * (state - low) / (high - low + 1e-8) - 1, -1, 1), (0, WIDTH - len(state)))
        with torch.no_grad(), torch.autocast(self.torch_device, dtype=torch.bfloat16):
            action = self.model.run_inference(
                images=images,
                image_mask=self.image_mask,
                prompt=observation["instruction"],
                state_input=torch.tensor(state, device=self.torch_device)[None],
                action_mask=self.action_mask,
            )
        action = action.reshape(-1, WIDTH).float().cpu().numpy()
        return ((action + 1) / 2 * (self.action_max - self.action_min + 1e-8) + self.action_min)[:, :7]

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
