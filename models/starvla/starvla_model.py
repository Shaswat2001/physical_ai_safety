import numpy as np
from rlmesh.numpy import Model


class StarVLA(Model):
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
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.norm = PolicyNormProcessor(path)
        self.model = baseframework.from_pretrained(path).to(torch.bfloat16).to(device).eval()
        print(f"{type(self).__name__.lower()}: loaded {checkpoint}@{revision[:7]} on {device}")

    def actions(self, example, **options):
        output = self.model.predict_action(examples=[example], **options)
        return self.norm.unapply_actions(np.asarray(output["normalized_actions"])[0]).astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
