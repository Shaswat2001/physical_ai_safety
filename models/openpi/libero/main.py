import rlmesh.adapters as adapt
from rlmesh.numpy import Model


class OpenPI(Model):
    native_chunk = 10
    guide = None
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

    def predict_chunk(self, observation, clip=1.0):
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
