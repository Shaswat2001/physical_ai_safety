import numpy as np
import rlmesh.adapters as adapt

from abot_model import ABot


class ABotLibero(ABot):
    native_chunk = 10
    spec = adapt.ModelSpec(
        input={
            "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="area"),
            "wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=224, resample="area"),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0.0, 1.0), invert=True, binary=True),
        ),
    )

    def load(
        self,
        checkpoint="acvlab/ABot-M0-LIBERO",
        revision="bc204e79a139d79c13d004bea6ceaca31c778986",
        weights="checkpoints/steps_40000_pytorch_model.pt",
        vggt="facebook/VGGT-1B",
        vggt_revision="860abec7937da0a4c03c41d3c269c366e82abdf9",
    ):
        super().load(checkpoint, revision, weights, vggt=vggt, vggt_revision=vggt_revision)

    def example(self, observation):
        return {"image": [np.asarray(observation["image"]), np.asarray(observation["wrist_image"])], "lang": observation["prompt"]}

    def flow(self, observation, width=7):
        from unittest import mock

        import torch

        model, head, seen = self.model, self.model.action_model, []
        predict, shape = head.predict_action, (1, head.config.action_horizon, head.config.action_dim)

        def capture(*args):
            seen.extend(args)
            return torch.zeros(shape)

        head.predict_action = capture
        try:
            with torch.no_grad():
                type(model).predict_action.__wrapped__(model, examples=[self.example(observation)])
        finally:
            head.predict_action = predict
        zero = np.zeros((shape[1], width), dtype=np.float32)
        offset = self.unnormalize(zero)
        scale = torch.as_tensor(self.unnormalize(zero + 1) - offset, device=seen[0].device)
        offset = torch.as_tensor(offset, device=seen[0].device)
        sample = type(head).predict_action.__wrapped__

        def run(noise):
            with mock.patch("torch.randn", lambda *args, **kwargs: noise.to(seen[0].dtype)), torch.autocast("cuda", dtype=torch.float32):
                x = sample(head, *seen)
            return x[0, :, -width:].float().clamp(-1, 1) * scale + offset

        return run, torch.randn(shape, device=seen[0].device)

    def predict_chunk(self, observation, clip=1.0):
        if self.corrector is not None:
            return self.corrector(*self.flow(observation))
        return self.unnormalize(self.normalized(self.example(observation), clip)[:, -7:])
