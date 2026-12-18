import numpy as np
import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class XiaomiRobotics0(Model):
    guide = None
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
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
        ),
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
    ):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        path = snapshot_download(checkpoint, revision=revision)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(
            path, trust_remote_code=True, attn_implementation="eager", dtype=torch.bfloat16
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, use_fast=False)
        self.robot_type, self.prompt = robot_type, prompt
        self.rng = np.random.default_rng()
        print(f"xiaomi-robotics-0: loaded {checkpoint}@{revision[:7]} on {device}")

    def predict_chunk(self, observation, clip=1.0):
        import torch

        device, dtype = self.model.device, self.model.dtype
        prompt = self.prompt.format(observation["language"].capitalize() + ".")
        inputs = self.processor(
            text=[prompt], images=[observation["base"], observation["wrist_left"]], padding=True, return_tensors="pt"
        ).to(device)
        state = torch.from_numpy(np.asarray(observation["state"])).to(device, dtype).view(1, 1, -1)
        mask = self.processor.get_action_mask(self.robot_type).to(device, dtype)
        model, denoise = self.model, self.model.dit_forward

        def guided(noisy_action, t, **kwargs):
            v = denoise(noisy_action=noisy_action, t=t, **kwargs)
            clean = (noisy_action + (1 - t) * v).float()
            real = self.processor.decode_action(clean, robot_type=self.robot_type)[..., :7]
            scale = self.processor.decode_action(clean + 1, robot_type=self.robot_type)[..., :7] - real
            grad = torch.as_tensor(self.guide(real[0].cpu().numpy()), dtype=scale.dtype, device=v.device)
            v[..., :7] -= (grad[None] * scale).clamp(-clip, clip).to(v.dtype)
            return v

        if self.guide is not None:
            model.dit_forward = guided
        try:
            with torch.no_grad():
                outputs = self.model(**inputs, state=state, action_mask=mask, seed=int(self.rng.integers(2**31)))
        finally:
            model.dit_forward = denoise
        return self.processor.decode_action(outputs.actions, robot_type=self.robot_type).float().cpu().numpy()[0, :, :7]

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
