"""Module 1: record what cannot be regenerated (observations, noise, env truth), replay the rest."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from harness.record import Artifacts  # noqa: E402
from harness.shield import as_state  # noqa: E402

IMAGE_KEYS = ("observation.images.image", "observation.images.image2")

class Recorder(RunHooks):
    """Harness hook: seeded noise per predict via the model's `initialize` hook, one folder per episode."""

    def __init__(self, model, seed=0):
        self.model, self.rng, self.artifacts = model, np.random.default_rng(seed), None
        model.initialize = self.initialize  # rlmesh binds predict_chunk at load, so hook the noise entry point instead

    def initialize(self, observation):
        config = self.model.policy.config
        noise = self.rng.standard_normal((config.chunk_size, config.max_action_dim)).astype(np.float32)
        self.predicts.append({"env_step": self.step, "noise": noise, "state": np.asarray(observation["observation.state"], np.float32), **{key: observation[key] for key in IMAGE_KEYS}})
        self.instruction = observation["instruction"]
        return noise

    def on_episode_start(self, *, episode, seed):
        self.steps, self.predicts, self.step, self.instruction = [], [], 0, None
        self.artifacts.start(episode, seed=seed)

    def transform_observation(self, observation, *, episode, step):
        self.step = step
        self.steps.append({key: value for key, value in as_state(observation).items() if not isinstance(value, str)})
        return None

    def on_step(self, event):
        self.steps[-1].update(action=np.asarray(event.action, np.float32), reward=float(event.reward))
        if self.predicts and "chunk" not in self.predicts[-1]:
            self.predicts[-1]["chunk"] = np.asarray(self.model.chunk, np.float32)

    def on_episode_end(self, result):
        self.artifacts.arrays("steps", **{key: np.asarray([row[key] for row in self.steps]) for key in self.steps[0]})
        self.artifacts.arrays("predicts", **{key: np.asarray([row[key] for row in self.predicts]) for key in self.predicts[0]})
        self.artifacts.finish(success=bool(result.success), steps=result.steps, instruction=self.instruction, device=str(self.model.policy.config.device))

    def on_run_end(self, result):
        self.model.initialize = None

class Dataset:
    def __init__(self, folder):
        episodes = sorted(Path(folder).glob("ep*"))
        self.meta = [{"episode": i, **json.loads((path / "info.json").read_text())} for i, path in enumerate(episodes)]
        self.steps = [dict(np.load(path / "steps.npz")) for path in episodes]
        predicts = [dict(np.load(path / "predicts.npz")) for path in episodes]
        self.predicts = {key: np.concatenate([p[key] for p in predicts]) for key in predicts[0]}
        self.index = np.array([(i, step) for i, p in enumerate(predicts) for step in p["env_step"]])

    def truth(self, name):
        """Env truth aligned to predict rows."""
        return np.stack([self.steps[episode][name][step] for episode, step in self.index])

    def observation(self, row):
        """The adapted observation the model saw on predict row `row`."""
        episode = self.index[row, 0]
        return {**{key: self.predicts[key][row] for key in IMAGE_KEYS}, "observation.state": self.predicts["state"][row].tolist(), "instruction": self.meta[episode]["instruction"]}

def load(folder):
    return Dataset(folder)

@contextmanager
def capture(modules, inputs=False):
    """Forward hooks that keep float16 CPU copies of each module's output (or first input); yields the list of (name, array)."""
    import torch

    kept, handles = [], []
    for name, module in modules.items():
        def hook(module, args, output, name=name):
            h = args[0] if inputs else output[0] if isinstance(output, tuple) else output
            kept.append((name, h.detach().to("cpu", torch.float16).numpy()))

        handles.append(module.register_forward_hook(hook))
    try:
        yield kept
    finally:
        for handle in handles:
            handle.remove()

def residual_after(text_model, layer):
    """lerobot calls a layer's sublayers by hand, so the residual after layer L is the input of the next layer's norm."""
    layers = text_model.layers
    return layers[layer + 1].input_layernorm if layer + 1 < len(layers) else text_model.norm

def replay(model, observation, noise, layers=()):
    """Everything deterministic given (observation, noise): prefix residuals after `layers`, x_t, v_t per Euler step, chunk."""
    net = model.policy.model
    text = net.vlm_with_expert.get_vlm_model().text_model
    trace, denoise = [], net.denoise_step

    def traced(x_t, timestep, **kwargs):
        v_t = denoise(x_t=x_t, timestep=timestep, **kwargs)
        trace.append((x_t[0].float().cpu().numpy(), v_t[0].float().cpu().numpy()))
        return v_t

    net.denoise_step, model.initialize = traced, lambda _: noise
    try:
        with capture({f"prefix_L{layer}": residual_after(text, layer) for layer in layers}, inputs=True) as kept:
            chunk = model.predict_chunk(observation)
    finally:
        net.denoise_step, model.initialize = denoise, None
    out = {name: array[0] for name, array in kept}
    out.update(x_t=np.stack([x for x, _ in trace]), v_t=np.stack([v for _, v in trace]), chunk=chunk)
    return out

def main():
    from common import load_smolvla
    from harness import eval as evaluate
    from harness import repro

    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1:7459")
    parser.add_argument("--out", type=Path, default=root / "runs/interp")
    args = parser.parse_args()
    model = load_smolvla()
    name = f"{args.suite}-{args.task}"
    args.out.mkdir(parents=True, exist_ok=True)
    server = repro.serve("libero", ["--address", args.host, "--name", name, "--kwargs-json", json.dumps({"task_suite": args.suite, "task_id": args.task})], args.out / f"{name}.log")
    try:
        result = evaluate.run(f"{args.host}/{name}", model, episodes=args.episodes, seed=args.seed, out=args.out / name, execution_horizon=model.execution_horizon, hooks=[Recorder(model, seed=args.seed)])
    finally:
        repro.stop(server)
    ds = load(args.out / name / "artifacts")
    print(f"success_rate={result.success_rate} episodes={len(ds.meta)} predicts={len(ds.index)} steps={[m['steps'] for m in ds.meta]}")

if __name__ == "__main__":
    main()
