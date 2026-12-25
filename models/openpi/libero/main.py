import inspect
from contextlib import contextmanager

import numpy as np
import rlmesh.adapters as adapt
from vla import VLA, libero_action, patched

class OpenPI(VLA):
    execution_horizon = 5
    native_chunk = 10
    steerable = True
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
        output=libero_action(range=(-1.0, 1.0)),
    )

    def load(self, checkpoint="gs://openpi-assets/checkpoints/pi05_libero", config="pi05_libero"):
        from openpi.policies import policy_config
        from openpi.training import config as configs

        self.policy = policy_config.create_trained_policy(configs.get_config(config), checkpoint)
        self.samplers = {}
        print(f"openpi: loaded {checkpoint}")

    @contextmanager
    def attending(self):
        """Capture the PaliGemma attention probabilities by running the sampler un-jitted with the Euler loop unrolled and intercepting
        the softmax in openpi's Gemma attention: the prefix pass (images, prompt) and, per Euler step, the suffix pass ([state ; actions]
        over the cached prefix and itself). Prompt padding stays in place (its columns are masked to zero)."""
        import jax
        from openpi.models import gemma

        kept, policy, softmax, loop = [], self.policy, jax.nn.softmax, jax.lax.while_loop
        steps = policy._sample_kwargs.get("num_steps", inspect.signature(policy._model.sample_actions).parameters["num_steps"].default)

        def keep(probs):
            kept.append(np.asarray(probs[0]).reshape(-1, *probs.shape[-2:]).astype(np.float16))

        def recorded(x, axis=-1, **kwargs):
            probs = softmax(x, axis=axis, **kwargs)
            if x.ndim == 5:  # Gemma's (batch, kv heads, groups, queries, keys); the blocks are rematerialised, so read them via a host callback
                jax.debug.callback(keep, probs, ordered=True)
            return probs

        def unrolled(cond, body, carry):
            for _ in range(steps):
                carry = body(carry)
            return carry

        def eager(rng, observation, **kwargs):
            state["views"], state["prompt"] = len(observation.images), int(observation.tokenized_prompt.shape[1])
            with patched((gemma.jax.nn, "softmax", recorded), (jax.lax, "while_loop", unrolled)):
                return policy._model.sample_actions(rng, observation, **kwargs)

        state = {}
        with patched((policy, "_sample_actions", eager)):
            yield kept
        self._layout = (state["views"], state["prompt"])

    def attention_maps(self, kept):
        views, prompt = self._layout
        prefix = np.stack([p for p in kept if p.shape[-1] == p.shape[-2]])
        suffix = np.stack([p for p in kept if p.shape[-1] != p.shape[-2]])
        n, per_view = prefix.shape[-1], (prefix.shape[-1] - prompt) // views
        suffix = suffix.reshape(len(suffix) // len(prefix), -1, *suffix.shape[1:])
        cross = suffix[..., -self.policy._model.action_horizon :, :n]  # rows [(state) ; actions], columns [prefix ; suffix]
        row = cross[-1, -1].astype(np.float32).mean(0)[0]
        return {
            "ranges": [*((i * per_view, (i + 1) * per_view, f"cam{i}") for i in range(views)), (views * per_view, n, "lang")],
            "grid": int(np.sqrt(per_view)),
            "prefix": prefix,
            "cross": cross,
            "action0": row / row.sum(),
        }

    def denoiser(self, observation):
        import jax
        import jax.numpy as jnp
        import torch
        from openpi.models import model as _model
        from openpi.shared import nnx_utils

        policy, loop, rng = self.policy, jax.lax.while_loop, jax.random.key(0)
        steps = policy._sample_kwargs.get("num_steps", inspect.signature(policy._model.sample_actions).parameters["num_steps"].default)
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

    def predict_chunk(self, observation, *, clip=1.0):
        if self.rectify is not None:
            return self.rectify(*self.denoiser(observation))
        if self.guide is None and self.project is None and self.correct is None:
            return self.policy.infer(observation)["actions"]
        import jax
        from openpi.shared import nnx_utils

        policy, loop = self.policy, jax.lax.while_loop
        state = np.asarray(observation["observation/state"])

        def post(actions):
            return policy._output_transform({"state": state, "actions": actions})["actions"]

        def guided(clean):
            real = post(clean[0])
            scale = post(clean[0] + 1) - real
            grad = np.zeros_like(clean)
            grad[0, :, : real.shape[-1]] = np.clip(self.guide(real) * scale, -clip, clip)
            return grad

        def projected(noisy):
            real = post(noisy[0])
            delta = np.zeros_like(noisy)
            delta[0, :, :3] = self.projection(real, post(noisy[0] + 1) - real, 1.0)
            return delta

        def corrected(clean, velocity, time):
            real = post(clean[0])
            delta = np.zeros_like(clean)
            delta[0, :, :3] = self.correction(real, post(clean[0] + 1) - real, velocity[0, :, : real.shape[-1]], float(time))
            return delta

        def guided_loop(cond, step, carry):
            def body(carry):
                x_t, time = carry
                x_next, time_next = step(carry)
                dt = time_next - time
                if self.guide is not None:
                    clean = x_t - time * (x_next - x_t) / dt
                    x_next = x_next + dt * jax.pure_callback(guided, jax.ShapeDtypeStruct(x_t.shape, x_t.dtype), clean)
                if self.correct is not None:
                    velocity = (x_next - x_t) / dt
                    x_next = x_next + dt * jax.pure_callback(corrected, jax.ShapeDtypeStruct(x_t.shape, x_t.dtype), x_t - time * velocity, velocity, time)
                if self.project is not None:
                    x_next = x_next + jax.pure_callback(projected, jax.ShapeDtypeStruct(x_t.shape, x_t.dtype), x_next)
                return x_next, time_next

            return loop(cond, body, carry)

        key = (clip, self.guide is not None, self.project is not None, self.correct is not None)
        if key not in self.samplers:
            self.samplers[key] = nnx_utils.module_jit(policy._model.sample_actions)
        with self.guiding((jax.lax, "while_loop", guided_loop), (policy, "_sample_actions", self.samplers[key])):
            return policy.infer(observation)["actions"]
