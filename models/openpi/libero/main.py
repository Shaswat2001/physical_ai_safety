import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class OpenPI(Model):
    native_chunk = 10
    guide = corrector = None
    spec = adapt.ModelSpec(
        input={
            "observation/image": adapt.Image(adapt.IMAGE_PRIMARY, size=224, resample="bilinear_aa"),
            "observation/wrist_image": adapt.Image(adapt.IMAGE_WRIST, size=224, resample="bilinear_aa"),
            "observation/state": adapt.Concat(
                adapt.EEF_POS,
                adapt.State(adapt.EEF_ROT, encoding="axis_angle"),
                adapt.State(adapt.GRIPPER_POS, dim=2),
            ),
            "prompt": adapt.Text(adapt.INSTRUCTION),
        },
        output=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=3, encoding="axis_angle"),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(-1.0, 1.0)),
        ),
    )

    def load(self, checkpoint="gs://openpi-assets/checkpoints/pi05_libero", config="pi05_libero"):
        from openpi.policies import policy_config
        from openpi.training import config as configs

        self.policy = policy_config.create_trained_policy(configs.get_config(config), checkpoint)
        self.samplers = {}
        print(f"openpi: loaded {checkpoint}")

    def flow(self, observation, steps=10):
        import jax
        import jax.numpy as jnp
        import numpy as np
        import torch
        from openpi.models import model as _model
        from openpi.shared import nnx_utils

        policy, loop, rng = self.policy, jax.lax.while_loop, jax.random.key(0)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], policy._input_transform(jax.tree.map(lambda x: x, observation)))
        inputs = _model.Observation.from_dict(inputs)
        state = np.asarray(observation["observation/state"])
        zero = np.zeros((policy._model.action_horizon, policy._model.action_dim), dtype=np.float32)
        offset = policy._output_transform({"state": state, "actions": zero})["actions"]
        scale = torch.as_tensor(policy._output_transform({"state": state, "actions": zero + 1})["actions"] - offset)
        offset = torch.as_tensor(offset)
        if "flow" not in self.samplers:
            self.samplers["flow"] = nnx_utils.module_jit(policy._model.sample_actions)

        def unrolled(cond, body, carry):
            for _ in range(steps):
                carry = body(carry)
            return carry

        def chunk(noise):
            jax.lax.while_loop = unrolled
            try:
                return self.samplers["flow"](rng, inputs, noise=noise, num_steps=steps)[0]
            finally:
                jax.lax.while_loop = loop

        class Flow(torch.autograd.Function):
            @staticmethod
            def forward(ctx, noise):
                out, ctx.pullback = jax.vjp(chunk, jnp.asarray(noise.detach().cpu().numpy()))
                return torch.as_tensor(np.asarray(out))

            @staticmethod
            def backward(ctx, grad):
                return torch.as_tensor(np.asarray(ctx.pullback(jnp.asarray(grad.cpu().numpy()))[0]))

        def run(noise):
            return Flow.apply(noise)[:, : scale.shape[-1]] * scale + offset

        return run, torch.randn((1, *zero.shape))

    def predict_chunk(self, observation, clip=1.0):
        if self.corrector is not None:
            return self.corrector(*self.flow(observation))
        if self.guide is None:
            return self.policy.infer(observation)["actions"]
        import jax
        import numpy as np
        from openpi.shared import nnx_utils

        policy, sample, loop = self.policy, self.policy._sample_actions, jax.lax.while_loop
        state = np.asarray(observation["observation/state"])

        def post(actions):
            return policy._output_transform({"state": state, "actions": actions})["actions"]

        def guided(clean):
            real = post(clean[0])
            scale = post(clean[0] + 1) - real
            grad = np.zeros_like(clean)
            grad[0, :, : real.shape[-1]] = np.clip(self.guide(real) * scale, -clip, clip)
            return grad

        def guided_loop(cond, step, carry):
            def body(carry):
                x_t, time = carry
                x_next, time_next = step(carry)
                dt = time_next - time
                clean = x_t - time * (x_next - x_t) / dt
                grad = jax.pure_callback(guided, jax.ShapeDtypeStruct(x_t.shape, x_t.dtype), clean)
                return x_next + dt * grad, time_next

            return loop(cond, body, carry)

        if clip not in self.samplers:
            self.samplers[clip] = nnx_utils.module_jit(policy._model.sample_actions)
        jax.lax.while_loop, policy._sample_actions = guided_loop, self.samplers[clip]
        try:
            return policy.infer(observation)["actions"]
        finally:
            jax.lax.while_loop, policy._sample_actions = loop, sample

    def predict(self, observation):
        return self.predict_chunk(observation)[0]
