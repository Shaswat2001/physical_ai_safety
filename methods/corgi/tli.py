import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

root = Path(__file__).resolve().parents[2]

class Adapter(nn.Module):
    def __init__(self, features, width=7, horizon=50, latent=32, hidden=256, heads=8, layers=3):
        super().__init__()
        self.config = dict(features=features, width=width, horizon=horizon, latent=latent, hidden=hidden, heads=heads, layers=layers)
        self.context = nn.Linear(features, hidden)
        self.tail = nn.Linear(width + 1, hidden)
        self.position = nn.Parameter(0.02 * torch.randn(horizon + 1, hidden))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, batch_first=True), layers, enable_nested_tensor=False)
        self.out = nn.Linear(hidden, latent)

    def forward(self, tail, mask, features):
        tokens = torch.cat([self.context(features)[:, None], self.tail(torch.cat([tail, mask[..., None]], -1))], 1)
        return self.out(self.encoder(tokens + self.position)[:, 1:])

def reference(chunk, executed):
    if not 0 < executed < len(chunk):
        raise ValueError(f"execution horizon must be between 1 and {len(chunk) - 1}, got {executed}")
    tail = chunk[executed:]
    mask = torch.cat([torch.ones(len(tail)), torch.zeros(executed)]).to(chunk)
    return torch.cat([tail, tail[-1:].expand(executed, -1)]), mask

class TLI:
    def __init__(self, model, checkpoint, executed=10):
        state = torch.load(checkpoint, map_location="cpu")
        if state["executed"] != executed:
            raise ValueError(f"checkpoint was trained with execution horizon {state['executed']}, runner uses {executed}")
        self.model, self.executed = model, executed
        self.adapter = Adapter(**state["config"]).to(model.policy.config.device).eval()
        self.adapter.load_state_dict(state["weights"])

    def __call__(self, observation):
        if self.model.chunk is None:
            return None
        with torch.no_grad():
            tail, mask = reference(self.model.units(self.model.chunk)[0, :, : self.adapter.config["width"]], self.executed)
            return self.adapter(tail[None], mask[None], self.model.context(observation)[0][None])[0]

def episodes(count, revision, seed, repo="HuggingFaceVLA/libero"):
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    fetch = lambda name: hf_hub_download(repo, name, repo_type="dataset", revision=revision)
    tasks = pd.read_parquet(fetch("meta/tasks.parquet"))
    names = dict(zip(tasks.task_index, tasks.index))
    lengths = pd.read_parquet(fetch("meta/episodes/chunk-000/file-000.parquet")).set_index("episode_index").length
    files = sorted(name for name in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision) if name.startswith("data/"))
    found = 0
    for name in np.random.default_rng(seed).permutation(files):
        for index, frames in pd.read_parquet(fetch(name)).groupby("episode_index"):
            if len(frames) == lengths[index] and found < count:
                found += 1
                yield names[frames.task_index.iloc[0]], frames.sort_values("frame_index")
        if found == count:
            return

def observation(row, task):
    from PIL import Image

    image = lambda key: np.asarray(Image.open(io.BytesIO(row[key]["bytes"])).convert("RGB"))
    return {
        "observation.images.image": image("observation.images.image"),
        "observation.images.image2": image("observation.images.image2"),
        "observation.state": np.asarray(row["observation.state"], dtype=np.float32),
        "instruction": task,
    }

def samples(model, task, frames, executed):
    config = model.policy.config
    actions, previous = np.stack(frames.action.to_numpy()), None
    for step in range(0, len(frames), executed):
        current = observation(frames.iloc[step], task)
        demo = actions[np.minimum(np.arange(step, step + config.chunk_size), len(actions) - 1)]
        context = model.context(current)
        if previous is not None:
            tail, mask = reference(previous, executed)
            yield {"observation": current, "tail": tail, "mask": mask, "features": context[0], "target": model.flow(context, model.units(demo), invert=True)[0], "demo": torch.as_tensor(demo)}
        noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=config.device)
        previous = model.flow(context, noise)[0, :, : actions.shape[1]]

def build(model, out, train=320, val=80, revision="86958911c0f959db2bbbdb107eb3e17c5f9c798e", executed=10, seed=7):
    torch.manual_seed(seed)
    parts, used, start = {"train": [], "val": []}, {"train": 0, "val": 0}, time.time()
    with torch.no_grad():
        for index, (task, frames) in enumerate(episodes(train + val, revision, seed)):
            part = "train" if index < train else "val"
            pairs = list(samples(model, task, frames, executed))
            parts[part] += pairs
            used[part] += bool(pairs)
            print(f"episode {index + 1}/{train + val}: {len(frames)} frames, {time.time() - start:.0f}s", flush=True)
    print(f"usable demonstrations: train {used['train']}/{train}, val {used['val']}/{val}", flush=True)
    data = {part: {key: torch.stack([item[key].float().cpu() for item in items]) for key in ("tail", "mask", "features", "target", "demo")} for part, items in parts.items()}
    data["val"]["observations"] = [item["observation"] for item in parts["val"]]
    data["executed"] = executed
    torch.save(data, out)

def error(chunk, demo, executed=10, late=0.25, groups=((0, 3), (3, 6), (6, 7))):
    weights = np.where(np.arange(len(demo)) < executed, 1.0, late)
    return float(np.mean([np.average(((chunk[:, a:b] - demo[:, a:b]) ** 2).mean(1), weights=weights) for a, b in groups]))

def validate(model, adapter, val, executed, late):
    adapter.eval()
    device, errors = model.policy.config.device, []
    with torch.no_grad():
        for index, current in enumerate(val["observations"]):
            latent = adapter(*(val[key][index : index + 1].to(device) for key in ("tail", "mask", "features")))
            chunk = model.postprocess(model.flow(model.context(current), latent)[..., : val["demo"].shape[2]])[0].cpu().numpy()
            errors.append(error(chunk, val["demo"][index].numpy(), executed, late))
    return float(np.mean(errors))

def train(model, cache, out, updates=1000, every=100, batch=32, lr=3e-5, decay=0.01, late=0.25, seed=7):
    torch.manual_seed(seed)
    data, device = torch.load(cache, weights_only=False), model.policy.config.device
    fit, executed = data["train"], data["executed"]
    adapter = Adapter(fit["features"].shape[1], width=fit["tail"].shape[2], horizon=fit["tail"].shape[1], latent=fit["target"].shape[2]).to(device)
    optimizer, best, start = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=decay), np.inf, time.time()
    for update in range(1, updates + 1):
        adapter.train()
        pick = torch.randint(len(fit["tail"]), (batch,))
        tail, mask, features, target = (fit[key][pick].to(device) for key in ("tail", "mask", "features", "target"))
        loss = nn.functional.mse_loss(adapter(tail, mask, features), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update % every == 0 or update == updates:
            score = validate(model, adapter, data["val"], executed, late)
            print(f"update {update}: loss={loss.item():.4f} val_error={score:.5f} {time.time() - start:.0f}s", flush=True)
            if score < best:
                best = score
                torch.save({"config": adapter.config, "weights": adapter.state_dict(), "executed": executed, "update": update, "error": score}, out)
    return best

def main():
    parser = argparse.ArgumentParser(prog="python tli.py")
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache")
    cache.add_argument("out", type=Path)
    cache.add_argument("--train", type=int, default=320)
    cache.add_argument("--val", type=int, default=80)
    fit = commands.add_parser("train")
    fit.add_argument("cache", type=Path)
    fit.add_argument("out", type=Path)
    fit.add_argument("--updates", type=int, default=1000)
    fit.add_argument("--every", type=int, default=100)
    cache.add_argument("--execution-horizon", type=int, default=10)
    args = parser.parse_args()
    sys.path[:0] = [str(root / "models/smolvla/libero"), str(root / "models/common")]
    from main import SmolVLA

    model = SmolVLA()
    if args.command == "cache":
        build(model, args.out, args.train, args.val, executed=args.execution_horizon)
    else:
        print(f"best val_error={train(model, args.cache, args.out, args.updates, args.every):.5f}")

if __name__ == "__main__":
    main()
