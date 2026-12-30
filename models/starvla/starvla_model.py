from contextlib import contextmanager

import numpy as np
from vla import VLA, default_device, eager, patched, recorded

class StarVLA(VLA):
    def load(self, checkpoint, revision, weights, vlm, vlm_revision):
        import tempfile
        from pathlib import Path

        import torch
        from deployment.model_server.policy_norm_processor import PolicyNormProcessor
        from huggingface_hub import snapshot_download
        from omegaconf import OmegaConf
        from starVLA.model.framework.base_framework import baseframework

        source = Path(snapshot_download(checkpoint, revision=revision))
        run = Path(tempfile.mkdtemp())
        (run / "checkpoints").mkdir()
        (run / "checkpoints" / Path(weights).name).symlink_to(source / weights)
        (run / "dataset_statistics.json").symlink_to(source / "dataset_statistics.json")
        config = OmegaConf.load(source / "config.yaml")
        config.framework.qwenvl.base_vlm = snapshot_download(vlm, revision=vlm_revision)
        OmegaConf.save(config, run / "config.yaml")
        path = str(run / "checkpoints" / Path(weights).name)
        device = default_device()
        self.norm = PolicyNormProcessor(path)
        self.model = baseframework.from_pretrained(path).to(torch.bfloat16).to(device).eval()
        print(f"{type(self).__name__.lower()}: loaded {checkpoint}@{revision[:7]} on {device}")

    @contextmanager
    def attending(self):
        """Capture the Qwen-VL text model's self-attention (eager path) over the whole prompt; the action placeholder tokens
        are the readers, so there is no separate expert. Positions are reordered to [cam0 ; cam1 ; text ; action tokens]."""
        import torch
        from importlib import import_module

        kept, interface = [], self.model.qwen_vl_interface
        vl, build = interface.model, interface.build_qwenvl_inputs
        modeling = import_module(type(vl).__module__)
        state = {}

        def built(images, instructions, **kwargs):
            inputs = build(images, instructions, **kwargs)
            ids = inputs["input_ids"][0].cpu()
            image, action = ids == vl.config.image_token_id, ids == self.model.action_token_id
            cameras = torch.nonzero(image).flatten()
            state["per_view"], state["views"] = len(cameras) // len(images[0]), len(images[0])
            state["order"] = torch.cat([cameras, torch.nonzero(~image & ~action).flatten(), torch.nonzero(action).flatten()])
            state["actions"] = int(action.sum())
            return inputs

        def forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            out, weights = original(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
            if weights.shape[-2] == weights.shape[-1] == len(state["order"]):  # the vision tower shares this function; skip it
                order = state["order"].to(weights.device)
                kept.append(weights[0, :, order][:, :, order].to("cpu", torch.float16).numpy())
            return out, weights

        original = modeling.eager_attention_forward
        self._layout = state  # filled by the recorders at the first predict; read by attention_maps while the capture is open
        with eager(vl.config, vl.config.text_config), patched((modeling, "eager_attention_forward", forward), (interface, "build_qwenvl_inputs", built)):
            yield kept

    def attention_maps(self, kept):
        per_view, views, actions = (self._layout[k] for k in ("per_view", "views", "actions"))
        prefix = np.stack(kept)
        n = prefix.shape[-1]
        return {
            "ranges": [*((i * per_view, (i + 1) * per_view, f"cam{i}") for i in range(views)), (views * per_view, n - actions, "lang"), (n - actions, n, "act")],
            "grid": int(np.sqrt(per_view)),
            "prefix": prefix,
            "action0": prefix[-1].astype(np.float32).mean(0)[n - actions],
        }

    def actions(self, example, **options):
        output = self.model.predict_action(examples=[example], **options)
        return self.norm.unapply_actions(np.asarray(output["normalized_actions"])[0]).astype(np.float32)

    def differentiable_chunk(self, observation):
        return self.head_chunk(observation, self.model.action_model, self.norm.unapply_actions)
