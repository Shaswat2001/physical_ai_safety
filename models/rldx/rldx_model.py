import numpy as np
from rlmesh.numpy import Model


class RLDX(Model):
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

    def on_episode_end(self):
        self.policy.policy.registry.drop("default")

    def predict_chunk(self, observation):
        action, _ = self.policy.get_action(self.batch(observation), {"session_ids": ["default"]})
        return np.concatenate([action[f"action.{key}"] for key in self.action_keys], axis=-1)[0].astype(np.float32)

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
