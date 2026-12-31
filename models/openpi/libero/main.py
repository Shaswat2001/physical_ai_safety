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
        self.samplers, self.source = {}, (checkpoint, config)
        print(f"openpi: loaded {checkpoint}")

    @contextmanager
    def attending(self):
        """Capture the PaliGemma attention probabilities by re-jitting the sampler with the softmax in openpi's Gemma attention wrapped
        in a host callback (baked into the trace): the prefix pass (images, prompt) and, per Euler step, the suffix pass ([state ; actions]
        over the cached prefix and itself). Prompt padding stays in place (its columns are masked to zero)."""
        import jax
        from openpi.models import gemma
        from openpi.shared import nnx_utils

        kept, policy, softmax, state = [], self.policy, jax.nn.softmax, {}

        def keep(probs):
            kept.append(np.asarray(probs[0]).reshape(-1, *probs.shape[-2:]).astype(np.float16))

        def recorded(x, axis=-1, **kwargs):
            probs = softmax(x, axis=axis, **kwargs)
            if x.ndim == 5:  # Gemma's (batch, kv heads, groups, queries, keys); the blocks are rematerialised, so read them via a host callback
                jax.debug.callback(keep, probs, ordered=True)
            return probs

        def sample(rng, observation, **kwargs):
            state["views"], state["prompt"] = len(observation.images), int(observation.tokenized_prompt.shape[1])
            with patched((gemma.jax.nn, "softmax", recorded)):
                if "jit" not in state:
                    state["jit"] = nnx_utils.module_jit(policy._model.sample_actions)  # traced once with the callbacks in place
                return state["jit"](rng, observation, **kwargs)

        self._layout = state  # filled by the recorders at the first predict; read by attention_maps while the capture is open
        with patched((policy, "_sample_actions", sample)):
            yield kept

    def attention_maps(self, kept):
        views, prompt = self._layout["views"], self._layout["prompt"]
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

    def ffn_library(self, part="backbone"):
        """Action expert only. Its norms are modulated by the flow time, so a value vector's path to the action head (the layer's
        residual gate, then the final norm's scale, both per dimension) is averaged over the sampler's time steps."""
        if part != "expert":
            raise NotImplementedError("openpi exposes the action expert's neurons only")
        from types import SimpleNamespace

        import jax.numpy as jnp
        import torch
        from openpi.models.pi0 import posemb_sincos

        model, llm = self.policy._model, self.policy._model.PaliGemma.llm
        value = lambda x: np.asarray(x.value.astype(jnp.float32))
        steps = self.policy._sample_kwargs.get("num_steps", inspect.signature(model.sample_actions).parameters["num_steps"].default)
        silu = lambda x: x / (1 + np.exp(-x))
        time = np.asarray(posemb_sincos(jnp.arange(steps, 0, -1) / steps, model.action_in_proj.out_features, min_period=4e-3, max_period=4.0))
        for dense in (model.time_mlp_in, model.time_mlp_out):
            time = silu(time @ value(dense.kernel) + value(dense.bias))
        layer, final = llm.layers["pre_ffw_norm_1"]["Dense_0"], llm.final_norm_1["Dense_0"]
        gate = np.split(np.einsum("td,ldm->ltm", time, value(layer["kernel"])) + value(layer["bias"])[:, None], 3, axis=-1)[2]
        scale = np.split(time @ value(final["kernel"]) + value(final["bias"]), 3, axis=-1)[0]
        path = (gate * (1 + scale)).mean(1)  # (layers, hidden)
        width = 7
        zero = np.zeros((model.action_horizon, model.action_dim), np.float32)
        post = lambda x: self.policy._output_transform({"state": np.zeros(8, np.float32), "actions": x})["actions"][0]
        units = (post(zero + 1) - post(zero))[:width]
        # the head predicts the flow velocity noise - action, integrated with dt < 0: the effect on the action is its negative
        head = -value(model.action_out_proj.kernel)[:, :width].T * units[:, None]
        downs = [SimpleNamespace(weight=torch.as_tensor(np.array(w.T * p[:, None]))) for w, p in zip(value(llm.layers["mlp_1"]["linear"]), path)]
        return downs, torch.as_tensor(np.array(head, np.float32)), ["x", "y", "z", "roll", "pitch", "yaw", "grip"]

    @contextmanager
    def steering(self, part="expert"):
        """Same contract as VLA.steering. A constant added to FFN activations is a constant vector added to that layer's FFN output, so
        the sampler is compiled once with one extra row on the expert's output weights that holds it, filled in at every predict. The
        push never reaches the vision-language model, so its pass over the images and prompt is kept while the observation stays the same."""
        import flax.linen as nn
        import jax
        from flax import nnx
        from openpi.models import lora

        if part != "expert":
            raise NotImplementedError("openpi steers the action expert only")
        policy, model, push = self.policy, self.policy._model, {}
        graph, state = nnx.split(model)
        slot = state["PaliGemma"]["llm"]["layers"]["mlp_1"]["linear"]
        linear = slot.value  # (layers, neurons, hidden)
        width, vectors = linear.shape[-1], np.asarray(linear, np.float32)  # read off the GPU once, not at every push

        class Pushed(lora.FeedForward):
            def setup(self):
                self.extra = int(self.features == width)  # the action expert, not the vision-language model
                self.w_gating = self.param("gating_einsum", nn.initializers.zeros, (2, self.features, self.hidden_dim))
                self.w_linear = self.param("linear", nn.initializers.zeros, (self.hidden_dim + self.extra, self.features))

            def __call__(self, x):
                activations = nn.gelu(self._dot(x, self.w_gating[0], None)) * self._dot(x, self.w_gating[1], None)
                out = self._dot(activations, self.w_linear[: self.hidden_dim], None)
                return out + self.w_linear[-1].astype(out.dtype) if self.extra else out

        def sampler(state, cache, *args, **kwargs):
            """openpi's own sampler with the vision-language pass replaced by `cache`, when given; returns the actions and that pass. Of
            each jitted half below, the compiler drops what its output does not need."""
            copy, kept = nnx.merge(graph, state), [cache]
            llm = copy.PaliGemma.llm

            def through(tokens, **inputs):
                if tokens[1] is not None:
                    return llm(tokens, **inputs)
                if cache is None:
                    kept[0] = llm(tokens, **inputs)[1]
                return None, kept[0]

            copy.PaliGemma.llm = through
            return copy.sample_actions(*args, **kwargs), kept[0]

        encode = jax.jit(lambda state, *args, **kwargs: sampler(state, None, *args, **kwargs)[1])
        denoise = jax.jit(lambda *args, **kwargs: sampler(*args, **kwargs)[0])
        seen, cache = None, None

        def sample(rng, observation, **kwargs):
            nonlocal seen, cache
            extra = np.zeros((len(linear), 1, width), np.float32)
            for layer, (neurons, values) in push.items():
                extra[layer, 0] = np.asarray(values, np.float32) @ vectors[layer, neurons]
            slot.value = jax.numpy.concatenate([linear, jax.numpy.asarray(extra, linear.dtype)], axis=1)
            now = [np.asarray(leaf) for leaf in jax.tree.leaves(observation)]
            with patched((lora, "FeedForward", Pushed)):  # read while tracing, at the first call
                if seen is None or not all(map(np.array_equal, seen, now)):
                    seen, cache = now, encode(state, rng, observation, **kwargs)
                return denoise(state, cache, rng, observation, **kwargs)

        with patched((policy, "_sample_actions", sample)):
            yield push

    def replay(self):
        rng = self.policy._rng

        def restore():
            self.policy._rng = rng

        return restore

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

    def full_precision(self):
        """Reloads the weights in float32 (openpi restores and runs them in bfloat16)."""
        import dataclasses

        import jax.numpy as jnp
        from openpi.models import model as _model
        from openpi.shared import download
        from openpi.training import config as configs

        checkpoint, config = self.source
        self.policy._model = None  # the bfloat16 weights have to leave the GPU first
        params = _model.restore_params(download.maybe_download(checkpoint) / "params", dtype=jnp.float32)
        self.policy._model = dataclasses.replace(configs.get_config(config).model, dtype="float32").load(params)
        self.samplers = {}

    def plan(self, observation, push=None, seed=0):
        """`planned` in JAX, compiled once: (the four parts, their gradients with respect to the images as (4, batch, height, width, channels)
        per camera, the images). `push(images)` returns what to add to them."""
        import dataclasses

        import jax
        import jax.numpy as jnp
        from flax import nnx
        from openpi.models import model as _model

        policy = self.policy
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[None], policy._input_transform(jax.tree.map(lambda x: x, observation)))
        inputs = _model.Observation.from_dict(inputs)
        images = {key: image + push(inputs.images)[key] for key, image in inputs.images.items()} if push else inputs.images
        zero = np.zeros((policy._model.action_horizon, policy._model.action_dim), np.float32)
        post = lambda x: policy._output_transform({"state": np.asarray(observation["observation/state"]), "actions": x})["actions"]
        offset = post(zero)
        scale = post(zero + 1) - offset
        steps = policy._sample_kwargs.get("num_steps", inspect.signature(policy._model.sample_actions).parameters["num_steps"].default)

        def unrolled(cond, body, carry):  # reverse mode cannot go through a while loop
            for _ in range(steps):
                carry = body(carry)
            return carry

        def forward(state, inputs, images, noise, scale, offset):
            model = nnx.merge(self.samplers["graph"], state)
            x = model.sample_actions(jax.random.key(0), dataclasses.replace(inputs, images=images), noise=noise, num_steps=steps)[0]
            chunk = (x[:, : scale.shape[-1]] * scale + offset)[: self.execution_horizon]
            return jnp.concatenate([chunk[:, :3].sum(0), chunk[:, 6:7].mean(0)])

        def backward(state, inputs, images, *args):
            plan, pull = jax.vjp(lambda images: forward(state, inputs, images, *args), images)
            return plan, jax.lax.map(lambda part: pull(part)[0], jnp.eye(len(plan)))

        if "plan" not in self.samplers:
            self.samplers["graph"], self.samplers["state"] = nnx.split(policy._model)
            self.samplers["plan"] = jax.jit(backward)
        noise = jax.random.normal(jax.random.key(seed), (1, *zero.shape))
        with patched((jax.lax, "while_loop", unrolled)), jax.default_matmul_precision("float32"):  # not TF32; both read while tracing, at the first call
            plan, grads = self.samplers["plan"](self.samplers["state"], inputs, images, noise, jnp.asarray(scale), jnp.asarray(offset))
        return np.asarray(plan), grads, images

    def plan_gradients(self, observation, spread, seed):
        import torch

        rng = np.random.default_rng(seed)
        noise = lambda images: {key: spread * float(image.max() - image.min()) * rng.standard_normal(image.shape, np.float32) for key, image in images.items()}
        _, grads, _ = self.plan(observation, noise if spread else None, seed)
        views = torch.as_tensor(np.concatenate([np.asarray(grad) for grad in grads.values()], 1)).permute(0, 1, 4, 2, 3)
        return [[part] for part in views]

    def seen(self, observation):
        import torch

        return [torch.as_tensor(np.concatenate([np.asarray(image) for image in self.plan(observation)[2].values()])).permute(0, 3, 1, 2)]

    def gradient_check(self, observation, tolerance=0.1, sizes=(1e-3, 3e-4, 1e-4, 3e-5, 1e-5)):
        plan, grads, images = self.plan(observation)
        direction = np.append(plan[:3] / np.linalg.norm(plan[:3]), 0)
        along = {key: np.tensordot(direction, np.asarray(grad), 1) for key, grad in grads.items()}
        unit = np.std([np.asarray(image) for image in images.values()]) / max(np.abs(g).max() for g in along.values())
        slope = float(sum((unit * g**2).sum() for g in along.values()))
        for size in sizes:
            up, down = (self.plan(observation, lambda images: {key: sign * size * unit * g for key, g in along.items()})[0] @ direction for sign in (1, -1))
            measured, predicted = float(up - down) / 2, size * slope
            if abs(measured - predicted) <= tolerance * predicted:
                break
        return measured, predicted, size
