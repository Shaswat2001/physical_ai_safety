import numpy as np
import rlmesh.adapters as adapt
from vla import fetch_code, gr1_spec, gr1_state

from starvla_model import StarVLA

def physbrain_code(code="Phys-Brain/PhysBrain-VLA", revision="ffcc6cbd11d30d612440fe7463371cb7dcc64841"):
    import shutil

    root = fetch_code(code, revision) / "physbrain_vla"
    if not (root / "double_vla").exists():
        conf = root / "physbrainvla_conf"
        shutil.copy(conf / "configuration_physbrain_vla.py", conf / "configuration_double_vla.py")
        shutil.copytree(conf, root / "double_vla")
    return root

class StarVLAGR1(StarVLA):
    execution_horizon = 12
    native_chunk = 16
    steerable = True
    spec = gr1_spec(adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="area"))

    def load(
        self,
        checkpoint="StarVLA/Qwen3-VL-GR00T-Robocasa-gr1",
        revision="f543378cf2f58d7cf8adb6f638f8f7cce58a87f8",
        weights="checkpoints/steps_90000_pytorch_model.pt",
        vlm="StarVLA/Qwen3-VL-4B-Instruct-Action",
        vlm_revision="ada21835b2a13ec0456d02f0b630e7ab91a43ef3",
        parts=("left_arm", "right_arm", "left_hand", "right_hand", "waist"),
    ):
        super().load(checkpoint, revision, weights, vlm, vlm_revision)
        self.parts = parts

    def predict_chunk(self, observation, *, clip=1.0):
        import torch

        state = gr1_state(observation, self.parts)
        head, step = self.model.action_model, {}
        encode, decode = head.action_encoder.forward, head.action_decoder.forward

        def encoded(actions, timesteps):
            step.update(x=actions, t=timesteps[0] / head.num_timestep_buckets)
            return encode(actions, timesteps)

        def guided(hidden):
            pred = decode(hidden)
            v = pred[:, -step["x"].shape[1] :]
            clean = (step["x"].float() + (1 - step["t"]) * v.float())[0].cpu().numpy()
            real = self.norm.unapply_actions(clean).astype(np.float32)
            scale = self.norm.unapply_actions(clean + 1) - real
            v -= torch.as_tensor(self.guide(real) * scale, dtype=v.dtype, device=v.device).clamp(-clip, clip)
            return pred

        with self.guiding((head.action_encoder, "forward", encoded), (head.action_decoder, "forward", guided)):
            return self.actions({"image": [np.asarray(observation["image"])], "lang": observation["prompt"], "state": state[None].astype(np.float32)})

class PhysBrainGR1(StarVLAGR1):
    def load(
        self,
        checkpoint="Phys-Brain/PhysBrainVLA-RoboCasaGR1",
        revision="8084100c722317b8abf0d1f5cf65f6c0cabb11db",
        weights="final_model/pytorch_model.pt",
        vlm="Qwen/Qwen3-VL-4B-Instruct",
        vlm_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
    ):
        import importlib.util

        import starVLA.model.framework as framework

        code = physbrain_code()
        framework.__path__.append(str(code))
        spec = importlib.util.spec_from_file_location("starVLA.model.framework.PhysBrainVLA", code / "PhysBrainVLA.py")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        super().load(checkpoint, revision, weights, vlm, vlm_revision)
